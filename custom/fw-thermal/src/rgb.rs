use serde::{Deserialize, Serialize};

pub const NUM_LEDS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Rgb {
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

impl Rgb {
    pub const BLACK: Self = Self { r: 0, g: 0, b: 0 };

    pub const fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b }
    }

    pub fn parse_hex(s: &str) -> Option<Self> {
        let hex = s
            .trim()
            .strip_prefix("0x")
            .or_else(|| s.trim().strip_prefix("0X"))
            .or_else(|| s.trim().strip_prefix('#'))
            .unwrap_or(s.trim());
        if hex.len() != 6 {
            return None;
        }
        let v = u32::from_str_radix(hex, 16).ok()?;
        Some(Self {
            r: ((v >> 16) & 0xff) as u8,
            g: ((v >> 8) & 0xff) as u8,
            b: (v & 0xff) as u8,
        })
    }

    pub fn to_bytes(self) -> [u8; 3] {
        [self.r, self.g, self.b]
    }
}

fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    let t = t.clamp(0.0, 1.0);
    (a as f32 + (b as f32 - a as f32) * t)
        .round()
        .clamp(0.0, 255.0) as u8
}

fn lerp_rgb(a: Rgb, b: Rgb, t: f32) -> Rgb {
    Rgb {
        r: lerp_u8(a.r, b.r, t),
        g: lerp_u8(a.g, b.g, t),
        b: lerp_u8(a.b, b.b, t),
    }
}

fn scale_rgb(c: Rgb, factor: f32) -> Rgb {
    let f = factor.clamp(0.0, 1.0);
    Rgb {
        r: (c.r as f32 * f).round().clamp(0.0, 255.0) as u8,
        g: (c.g as f32 * f).round().clamp(0.0, 255.0) as u8,
        b: (c.b as f32 * f).round().clamp(0.0, 255.0) as u8,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RgbConfig {
    pub enabled: bool,
    /// Overall brightness scale (0.0..1.0) so the fan ring stays tasteful, not blinding.
    pub brightness: f32,
    /// Calm base color at idle (~25W, 0 errors).
    pub idle_color: Rgb,
    /// Active load color at high wattage (~145W, e.g. gufo/builds).
    pub load_color: Rgb,
    /// Error tint blended in as journalctl `-p err` count rises.
    pub error_color: Rgb,
    /// Exponential decay time constant (seconds) for accumulated error heat.
    pub error_decay_tau_s: f32,
    /// Error heat scale at which red blend reaches ~63% (1 - 1/e).
    pub error_scale: f32,
    /// Cap on accumulated error heat so recovery stays bounded (~3-4 minutes after a burst).
    pub error_heat_cap: f32,
}

impl Default for RgbConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            brightness: 0.45,
            idle_color: Rgb::new(40, 110, 150),  // calm soft ice-teal
            load_color: Rgb::new(135, 70, 210),  // soft Strix-Halo purple under load
            error_color: Rgb::new(255, 22, 18),  // vivid crimson red for journal errors
            error_decay_tau_s: 90.0,
            error_scale: 4.0,
            error_heat_cap: 20.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RgbFrame {
    pub leds: [Rgb; NUM_LEDS],
    pub changed: bool,
    pub error_heat: f32,
    pub red_blend: f32,
}

/// Pure sans-IO state machine mapping power draw + decaying journald error heat -> 8 ARGB LEDs.
#[derive(Debug, Clone)]
pub struct RgbController {
    cfg: RgbConfig,
    error_heat: f32,
    last_leds: Option<[Rgb; NUM_LEDS]>,
}

impl RgbController {
    pub fn new(cfg: RgbConfig) -> Self {
        Self {
            cfg,
            error_heat: 0.0,
            last_leds: None,
        }
    }

    /// Decay error heat across suspend and force unconditional EC LED re-apply on wake.
    pub fn on_resume(&mut self, sleep_secs: f32) {
        let decay = if self.cfg.error_decay_tau_s <= 0.0 {
            0.0
        } else {
            (-sleep_secs.max(0.0) / self.cfg.error_decay_tau_s).exp()
        };
        self.error_heat *= decay;
        if self.error_heat < 0.02 {
            self.error_heat = 0.0;
        }
        self.last_leds = None;
    }

    pub fn step(
        &mut self,
        new_errors: u32,
        power_ema_w: f32,
        power_idle_w: f32,
        power_full_w: f32,
        emergency: bool,
        dt_s: f32,
    ) -> RgbFrame {
        let dt = dt_s.clamp(0.05, 10.0);
        let decay = if self.cfg.error_decay_tau_s <= 0.0 {
            0.0
        } else {
            (-dt / self.cfg.error_decay_tau_s).exp()
        };
        self.error_heat = (self.error_heat * decay + new_errors as f32)
            .clamp(0.0, self.cfg.error_heat_cap);
        if self.error_heat < 0.02 {
            self.error_heat = 0.0;
        }

        if !self.cfg.enabled {
            let leds = [Rgb::BLACK; NUM_LEDS];
            let changed = self.last_leds != Some(leds);
            self.last_leds = Some(leds);
            return RgbFrame {
                leds,
                changed,
                error_heat: self.error_heat,
                red_blend: 0.0,
            };
        }

        let load_frac =
            ((power_ema_w - power_idle_w) / (power_full_w - power_idle_w).max(1.0)).clamp(0.0, 1.0);
        let base = lerp_rgb(self.cfg.idle_color, self.cfg.load_color, load_frac);

        // Smooth saturating error blend: 0 errs -> 0%, 2 errs -> ~39%, 4 errs -> ~63%, 10+ -> ~92%+
        let red_blend = if emergency {
            1.0
        } else {
            (1.0 - (-self.error_heat / self.cfg.error_scale.max(0.5)).exp()).clamp(0.0, 1.0)
        };

        // Boost brightness slightly when errors or heavy load are present so alerts read clearly.
        let eff_brightness = (self.cfg.brightness * (0.65 + 0.35 * load_frac.max(red_blend)))
            .clamp(0.05, 1.0);

        let mixed = lerp_rgb(base, self.cfg.error_color, red_blend);
        let final_color = scale_rgb(mixed, eff_brightness);
        let leds = [final_color; NUM_LEDS];

        let changed = self.last_leds != Some(leds);
        self.last_leds = Some(leds);

        RgbFrame {
            leds,
            changed,
            error_heat: self.error_heat,
            red_blend,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn journal_errors_blend_red_and_decay_cleanly() {
        let mut rgb = RgbController::new(RgbConfig::default());
        let calm = rgb.step(0, 24.0, 30.0, 145.0, false, 1.0);
        assert!(calm.changed);
        assert_eq!(calm.red_blend, 0.0);
        assert!(calm.leds[0].b > calm.leds[0].r, "calm idle should be cool-toned");

        // Burst of 8 journalctl errors -> strongly red
        let alert = rgb.step(8, 24.0, 30.0, 145.0, false, 1.0);
        assert!(alert.red_blend > 0.80);
        assert!(
            alert.leds[0].r > alert.leds[0].b * 3,
            "error burst should turn ring strongly red: {:?}",
            alert.leds[0]
        );

        // After 10 minutes with no new errors, decays cleanly back to cool calm
        let mut cooled = alert;
        for _ in 0..600 {
            cooled = rgb.step(0, 24.0, 30.0, 145.0, false, 1.0);
        }
        assert!(cooled.red_blend < 0.05);
        assert!(cooled.leds[0].b > cooled.leds[0].r);
    }

    #[test]
    fn resume_decays_errors_and_forces_led_resync() {
        let mut rgb = RgbController::new(RgbConfig::default());
        let first = rgb.step(5, 25.0, 30.0, 145.0, false, 0.2);
        assert!(first.changed);
        rgb.on_resume(3600.0);
        let after = rgb.step(0, 25.0, 30.0, 145.0, false, 0.2);
        assert!(after.changed, "must re-send LEDs to EC after suspend/resume");
        assert_eq!(after.error_heat, 0.0);
    }

    #[test]
    fn parses_hex_colors() {
        assert_eq!(Rgb::parse_hex("0xff8000"), Some(Rgb::new(255, 128, 0)));
        assert_eq!(Rgb::parse_hex("#00ff88"), Some(Rgb::new(0, 255, 136)));
        assert_eq!(Rgb::parse_hex("123456"), Some(Rgb::new(0x12, 0x34, 0x56)));
        assert_eq!(Rgb::parse_hex("nope"), None);
    }
}
