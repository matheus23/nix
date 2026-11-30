use std::f32::consts::TAU;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RgbMode {
    Off,
    Ice,
    Ember,
    Rainbow,
    Plasma,
}

impl RgbMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Ice => "ice",
            Self::Ember => "ember",
            Self::Rainbow => "rainbow",
            Self::Plasma => "plasma",
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct RgbF {
    r: f32,
    g: f32,
    b: f32,
}

impl RgbF {
    fn from_rgb(c: Rgb) -> Self {
        Self {
            r: c.r as f32 / 255.0,
            g: c.g as f32 / 255.0,
            b: c.b as f32 / 255.0,
        }
    }

    fn new(r: f32, g: f32, b: f32) -> Self {
        Self { r, g, b }
    }

    fn lerp(self, other: Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        Self {
            r: self.r + (other.r - self.r) * t,
            g: self.g + (other.g - self.g) * t,
            b: self.b + (other.b - self.b) * t,
        }
    }

    fn scale(self, factor: f32) -> Self {
        let f = factor.max(0.0);
        Self {
            r: self.r * f,
            g: self.g * f,
            b: self.b * f,
        }
    }

    /// Apply perceptual LED gamma (>1.0 deepens saturation on ARGB LEDs so oranges/rainbows
    /// read as jewel-toned rather than chalky pastel).
    fn gamma(self, g: f32) -> Self {
        Self {
            r: self.r.clamp(0.0, 1.0).powf(g),
            g: self.g.clamp(0.0, 1.0).powf(g),
            b: self.b.clamp(0.0, 1.0).powf(g),
        }
    }

    fn to_rgb(self) -> Rgb {
        Rgb {
            r: (self.r.clamp(0.0, 1.0) * 255.0).round() as u8,
            g: (self.g.clamp(0.0, 1.0) * 255.0).round() as u8,
            b: (self.b.clamp(0.0, 1.0) * 255.0).round() as u8,
        }
    }
}

/// Convert HSV (hue in degrees, s/v in 0..=1) to linear-ish RGB in 0..=1.
fn hsv_to_rgbf(hue_deg: f32, s: f32, v: f32) -> RgbF {
    let h = hue_deg.rem_euclid(360.0) / 60.0;
    let c = v * s;
    let x = c * (1.0 - (h % 2.0 - 1.0).abs());
    let m = v - c;
    let (r, g, b) = match h as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    RgbF::new(r + m, g + m, b + m)
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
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
    /// Baseline brightness scale at idle (0.45 * 0.65 -> tasteful #0c202c ice glow).
    pub brightness: f32,
    /// Brightness cap under full overdrive rainbow / ember load (0.0..1.0).
    pub max_brightness: f32,
    /// Calm base color at idle (glacier ice-teal).
    pub idle_color: Rgb,
    /// Extra watts above `power_idle_w` treated as calm idle deadband.
    pub power_deadband_w: f32,
    /// Die temp (°C) below which temperature adds zero visual heat.
    pub temp_idle_c: f32,
    /// Die temp (°C) corresponding to 100% thermal visual effort.
    pub temp_full_c: f32,
    /// Work fraction (0..1) where the active rainbow starts blending in.
    pub rainbow_start: f32,
    /// Work fraction (0..1) where the active rainbow reaches full saturation.
    pub rainbow_full: f32,
    /// Die temp (°C) where white-hot prismatic plasma begins smoothly blending into the rainbow.
    pub plasma_start_c: f32,
    /// Die temp (°C) where plasma overdrive reaches full intensity.
    pub plasma_full_c: f32,
    /// Brightness cap under extreme white-hot plasma overdrive (0.0..1.0).
    pub plasma_brightness: f32,
}

impl Default for RgbConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            brightness: 0.45,
            max_brightness: 0.72,
            idle_color: Rgb::new(40, 110, 150), // calm glacier ice-teal
            power_deadband_w: 4.0,
            temp_idle_c: 62.0,
            temp_full_c: 86.0,
            rainbow_start: 0.58,
            rainbow_full: 0.78,
            plasma_start_c: 92.0,
            plasma_full_c: 98.0,
            plasma_brightness: 0.95,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RgbFrame {
    pub leds: [Rgb; NUM_LEDS],
    pub changed: bool,
    /// True when the LED ring is actively animating (daemon runs at ~30 FPS);
    /// false at calm idle ice so the daemon sleeps at full thermal interval with 0 EC writes.
    pub animating: bool,
    pub mode: RgbMode,
    /// Smoothed visual workload/thermal effort in 0.0..=1.0.
    pub work: f32,
}

impl RgbFrame {
    /// Representative color for single-swatch UIs (picks the brightest LED on the ring).
    pub fn representative_color(&self) -> Rgb {
        self.leds
            .iter()
            .copied()
            .max_by_key(|c| c.r as u16 + c.g as u16 + c.b as u16)
            .unwrap_or(Rgb::BLACK)
    }
}

/// Pure sans-IO state machine mapping thermal/power effort -> 8-LED ARGB fan ring:
/// - Idle: serene glacier ice-teal (static, zero EC chatter)
/// - Light/medium work: warm amber/orange embers swirl into the ice and deepen into molten red
/// - Heavy/sustained work: vibrant liquid-neon spinning rainbow with counter-rotating aurora shimmer
/// - Extreme die temp (86°C..96°C+): seamlessly accelerates and morphs the rainbow into a
///   white-hot prismatic plasma arc racing around the ring
#[derive(Debug, Clone)]
pub struct RgbController {
    cfg: RgbConfig,
    work: f32,
    superheat: f32,
    ember_phase: f32,
    rainbow_phase_deg: f32,
    shimmer_phase: f32,
    plasma_phase: f32,
    last_leds: Option<[Rgb; NUM_LEDS]>,
}

impl RgbController {
    pub fn new(cfg: RgbConfig) -> Self {
        Self {
            cfg,
            work: 0.0,
            superheat: 0.0,
            ember_phase: 0.0,
            rainbow_phase_deg: 0.0,
            shimmer_phase: 0.0,
            plasma_phase: 0.0,
            last_leds: None,
        }
    }

    /// Force unconditional EC LED re-apply on wake from suspend.
    pub fn on_resume(&mut self, _sleep_secs: f32) {
        self.work = 0.0;
        self.superheat = 0.0;
        self.last_leds = None;
    }

    /// Compute direct thermal/power effort in 0.0..=1.0 from wattage EMA and die temperature.
    pub fn compute_raw_work(
        &self,
        power_ema_w: f32,
        power_idle_w: f32,
        power_full_w: f32,
        die_c: f32,
    ) -> f32 {
        let p_start = power_idle_w + self.cfg.power_deadband_w;
        let p_span = (power_full_w - p_start).max(1.0);
        let power_frac = ((power_ema_w - p_start) / p_span).clamp(0.0, 1.0);

        let t_span = (self.cfg.temp_full_c - self.cfg.temp_idle_c).max(1.0);
        let temp_frac = ((die_c - self.cfg.temp_idle_c) / t_span).clamp(0.0, 1.0);

        power_frac.max(temp_frac * 0.90)
    }

    pub fn step(
        &mut self,
        power_ema_w: f32,
        power_idle_w: f32,
        power_full_w: f32,
        die_c: f32,
        _emergency: bool,
        dt_s: f32,
    ) -> RgbFrame {
        let dt = dt_s.clamp(0.005, 10.0);
        // Direct interpolation from live power/temperature with no extra time-smoothing lag.
        self.work = self.compute_raw_work(power_ema_w, power_idle_w, power_full_w, die_c);
        self.superheat = smoothstep(self.cfg.plasma_start_c, self.cfg.plasma_full_c, die_c);

        self.render(self.work, self.superheat, dt)
    }

    /// Render directly from explicit `(work, superheat)` levels in `0.0..=1.0` (used by `rgb-demo` and tests).
    pub fn step_direct(&mut self, work: f32, superheat: f32, dt_s: f32) -> RgbFrame {
        let dt = dt_s.clamp(0.005, 10.0);
        self.work = work.clamp(0.0, 1.0);
        self.superheat = superheat.clamp(0.0, 1.0);
        self.render(self.work, self.superheat, dt)
    }

    fn render(&mut self, work: f32, superheat: f32, dt: f32) -> RgbFrame {
        if !self.cfg.enabled {
            let leds = [Rgb::BLACK; NUM_LEDS];
            let changed = self.last_leds != Some(leds);
            self.last_leds = Some(leds);
            return RgbFrame {
                leds,
                changed,
                animating: false,
                mode: RgbMode::Off,
                work,
            };
        }

        // 1) Pure cool ice at idle: exact calm #0c202c across all 8 LEDs, zero animation wakeups.
        if work <= 0.015 && superheat <= 0.006 {
            let ice_brightness = (self.cfg.brightness * 0.65).clamp(0.05, 1.0);
            let ice = scale_rgb(self.cfg.idle_color, ice_brightness);
            let leds = [ice; NUM_LEDS];
            let changed = self.last_leds != Some(leds);
            self.last_leds = Some(leds);
            return RgbFrame {
                leds,
                changed,
                animating: false,
                mode: RgbMode::Ice,
                work,
            };
        }

        // Advance spatial animation phases smoothly.
        let ember_rev_per_s = 0.22 + 0.40 * smoothstep(0.0, 0.70, work);
        self.ember_phase = (self.ember_phase + dt * TAU * ember_rev_per_s) % TAU;

        // If die temp enters the superheat band, seamlessly pull into the rainbow->plasma track.
        let rainbow_blend =
            smoothstep(self.cfg.rainbow_start, self.cfg.rainbow_full, work).max(superheat);
        let overdrive_t = ((work - self.cfg.rainbow_start)
            / (1.0 - self.cfg.rainbow_start).max(0.05))
        .clamp(0.0, 1.0);
        // Rainbow spins ~0.38..1.25 rev/s under load, then smoothly accelerates up to ~2.4 rev/s
        // as die temp pushes into white-hot plasma overdrive.
        let rainbow_deg_per_s = 360.0 * (0.38 + 0.87 * overdrive_t + 1.15 * superheat);
        self.rainbow_phase_deg = (self.rainbow_phase_deg + dt * rainbow_deg_per_s) % 360.0;
        // Counter-rotating subtle brightness ripple gives an iridescent aurora shimmer.
        self.shimmer_phase =
            (self.shimmer_phase + dt * TAU * (0.55 + 0.65 * overdrive_t + 0.60 * superheat)) % TAU;
        // High-energy white-hot plasma arc orbiting the ring faster than the base spectrum.
        self.plasma_phase = (self.plasma_phase + dt * TAU * (1.70 + 1.00 * superheat)) % TAU;

        let idle_brightness = (self.cfg.brightness * 0.65).clamp(0.05, 1.0);
        let peak_brightness = self.cfg.max_brightness.clamp(idle_brightness, 1.0);
        let plasma_cap = self.cfg.plasma_brightness.clamp(peak_brightness, 1.0);
        let load_brightness =
            idle_brightness + (peak_brightness - idle_brightness) * smoothstep(0.02, 0.90, work);
        let master_brightness =
            load_brightness + (plasma_cap - load_brightness) * superheat;

        let ice_f = RgbF::from_rgb(self.cfg.idle_color);
        let amber_f = RgbF::new(1.0, 0.56, 0.06); // warm glowing amber
        let orange_f = RgbF::new(1.0, 0.30, 0.02); // molten tangerine
        let crimson_f = RgbF::new(1.0, 0.06, 0.02); // deep fiery ember red

        // Stage 1a: embers swirl into the ice (work 0.015 -> 0.38)
        let ember_invasion = smoothstep(0.015, 0.38, work);
        // Stage 1b: amber/orange deepens into hot crimson-red forge (work 0.34 -> 0.64)
        let red_depth = smoothstep(0.34, 0.64, work);

        let mut leds = [Rgb::BLACK; NUM_LEDS];
        for (i, slot) in leds.iter_mut().enumerate() {
            let theta = TAU * (i as f32) / (NUM_LEDS as f32);

            // Smooth orbiting thermal wave around the 8-LED ring (0.0..1.0).
            let wave = 0.5 + 0.5 * (theta - self.ember_phase).cos();

            // Fire-and-ice swirl: a focused warm ember crest ignites quickly inside the ice ring
            // and expands smoothly around the circle so intermediate loads show crisp fire + ice
            // rather than muddy gray-brown.
            let crest = wave.powf(1.6);
            let local_fire = smoothstep(
                0.08,
                0.52,
                ember_invasion * 1.12 - (1.0 - crest) * 0.62,
            );

            // Inside the fire zone, shift from golden amber -> molten orange -> deep crimson,
            // keeping a brighter hot orange crest orbiting through the deep red embers.
            let ember_core = amber_f
                .lerp(orange_f, smoothstep(0.0, 0.55, red_depth))
                .lerp(crimson_f, smoothstep(0.35, 1.0, red_depth) * (1.0 - 0.38 * wave));
            let ember_luma = 0.78 + 0.22 * wave;
            let ember_gamma = ember_core.gamma(1.65).scale(ember_luma);

            // Preserve the exact ice color on the ice side; apply gamma on the warm ember side.
            let thermal_col = ice_f.lerp(ember_gamma, local_fire);

            // Stage 2 & 3: Active spinning liquid-neon rainbow that smoothly intensifies into a
            // white-hot prismatic plasma arc as die temperature climbs past 86°C -> 96°C+.
            let final_f = if rainbow_blend > 0.001 {
                let hue = self.rainbow_phase_deg + (i as f32) * (360.0 / NUM_LEDS as f32);
                let aurora_shimmer = 0.78 + 0.22 * (theta + self.shimmer_phase).cos();
                let plasma_arc = (0.5 + 0.5 * (theta - self.plasma_phase).cos()).powf(1.8);

                // Smoothly pull saturation toward incandescent white-hot on the racing plasma arc
                // while keeping vivid electric-prism tails trailing behind it.
                let sat = (1.0 - superheat * (0.28 + 0.67 * plasma_arc)).clamp(0.05, 1.0);
                let luma = aurora_shimmer
                    + ((0.52 + 0.48 * plasma_arc) - aurora_shimmer) * superheat;
                let gamma = 1.80 - 0.50 * superheat * plasma_arc;

                let rainbow_plasma = hsv_to_rgbf(hue, sat, 1.0).gamma(gamma).scale(luma);
                thermal_col.lerp(rainbow_plasma, rainbow_blend)
            } else {
                thermal_col
            };

            *slot = final_f.scale(master_brightness).to_rgb();
        }

        let mode = if superheat >= 0.30 {
            RgbMode::Plasma
        } else if rainbow_blend >= 0.35 {
            RgbMode::Rainbow
        } else {
            RgbMode::Ember
        };

        let changed = self.last_leds != Some(leds);
        self.last_leds = Some(leds);

        RgbFrame {
            leds,
            changed,
            animating: true,
            mode,
            work: work.max(superheat),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_keeps_exact_cool_ice_look_and_stops_animating() {
        let mut rgb = RgbController::new(RgbConfig::default());
        let first = rgb.step(22.0, 28.0, 145.0, 52.0, false, 0.2);
        assert!(first.changed);
        assert!(!first.animating, "idle ice should not wake at 30 FPS");
        assert_eq!(first.mode, RgbMode::Ice);
        assert_eq!(first.leds, [Rgb::new(12, 32, 44); NUM_LEDS]);

        let second = rgb.step(22.0, 28.0, 145.0, 52.0, false, 0.2);
        assert!(!second.changed, "steady idle should emit zero EC writes");
    }

    #[test]
    fn moderate_load_turns_orange_red_ember_before_rainbow() {
        let mut rgb = RgbController::new(RgbConfig::default());
        let mut frame = rgb.step(85.0, 28.0, 145.0, 74.0, false, 0.2);
        for _ in 0..40 {
            frame = rgb.step(85.0, 28.0, 145.0, 74.0, false, 0.1);
        }
        assert_eq!(frame.mode, RgbMode::Ember);
        assert!(frame.animating);
        let peak = frame.representative_color();
        assert!(
            peak.r > peak.b * 4 && peak.r > 60,
            "moderate load should glow warm orange/red: {peak:?}"
        );
    }

    #[test]
    fn high_load_activates_spinning_multi_hue_rainbow() {
        let mut rgb = RgbController::new(RgbConfig::default());
        let mut frame = rgb.step(140.0, 28.0, 145.0, 84.0, false, 0.2);
        for _ in 0..60 {
            frame = rgb.step(140.0, 28.0, 145.0, 84.0, false, 0.1);
        }
        assert_eq!(frame.mode, RgbMode::Rainbow);
        assert!(frame.animating);
        // Across the 8 LEDs of a full rainbow ring, red/green/blue must each dominate somewhere.
        assert!(frame.leds.iter().any(|c| c.r > 80 && c.b < 30));
        assert!(frame.leds.iter().any(|c| c.g > 80 && c.r < 40));
        assert!(frame.leds.iter().any(|c| c.b > 80 && c.g < 40));

        // Next 33ms animation frame rotates the ring smoothly.
        let next = rgb.step(140.0, 28.0, 145.0, 84.0, false, 0.033);
        assert!(next.changed, "active rainbow should animate smoothly frame-to-frame");
        assert_ne!(next.leds, frame.leds);
    }

    #[test]
    fn high_die_temp_smoothly_blends_rainbow_into_white_hot_plasma() {
        let mut rgb = RgbController::new(RgbConfig::default());
        // Direct temperature interpolation with zero time-smoothing lag:
        // 90°C -> still pure spinning rainbow (plasma only starts >92°C)
        let rainbow = rgb.step(140.0, 28.0, 145.0, 90.0, false, 0.033);
        assert_eq!(rainbow.mode, RgbMode::Rainbow);

        // 98°C -> immediately hits white-hot prismatic plasma on the very first tick
        let plasma = rgb.step(145.0, 28.0, 145.0, 98.0, false, 0.033);
        assert_eq!(plasma.mode, RgbMode::Plasma);
        assert!(plasma.animating);
        let peak = plasma.representative_color();
        assert!(
            peak.r > 180 && peak.g > 180 && peak.b > 180,
            "white-hot plasma crest should glow bright incandescent across RGB: {peak:?}"
        );
        // Trailing LEDs still retain chromatic rainbow edges rather than uniform flat white
        let has_chromatic_edge = plasma.leds.iter().any(|c| {
            let max = c.r.max(c.g).max(c.b);
            let min = c.r.min(c.g).min(c.b);
            max.saturating_sub(min) > 40
        });
        assert!(
            has_chromatic_edge,
            "plasma should keep prismatic colored edges around the white-hot arc: {:?}",
            plasma.leds
        );
        let next = rgb.step(145.0, 28.0, 145.0, 96.0, false, 0.033);
        assert_ne!(plasma.leds, next.leds, "plasma arc should orbit smoothly");
    }

    #[test]
    fn cools_back_down_to_static_ice_immediately_at_idle() {
        let mut rgb = RgbController::new(RgbConfig::default());
        rgb.step(140.0, 28.0, 145.0, 84.0, false, 0.033);
        let frame = rgb.step(22.0, 28.0, 145.0, 50.0, false, 0.033);
        assert_eq!(frame.mode, RgbMode::Ice);
        assert!(!frame.animating);
        assert_eq!(frame.leds, [Rgb::new(12, 32, 44); NUM_LEDS]);
    }

    #[test]
    fn resume_decays_work_and_forces_led_resync() {
        let mut rgb = RgbController::new(RgbConfig::default());
        let first = rgb.step(130.0, 28.0, 145.0, 80.0, false, 1.0);
        assert!(first.changed);
        rgb.on_resume(3600.0);
        let after = rgb.step(22.0, 28.0, 145.0, 45.0, false, 0.2);
        assert!(after.changed, "must re-send LEDs to EC after suspend/resume");
        assert_eq!(after.mode, RgbMode::Ice);
        assert_eq!(after.work, 0.0);
    }

    #[test]
    fn parses_hex_colors() {
        assert_eq!(Rgb::parse_hex("0xff8000"), Some(Rgb::new(255, 128, 0)));
        assert_eq!(Rgb::parse_hex("#00ff88"), Some(Rgb::new(0, 255, 136)));
        assert_eq!(Rgb::parse_hex("123456"), Some(Rgb::new(0x12, 0x34, 0x56)));
        assert_eq!(Rgb::parse_hex("nope"), None);
    }
}
