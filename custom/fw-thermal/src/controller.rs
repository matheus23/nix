use serde::{Deserialize, Serialize};

/// Pure sensor snapshot fed into the sans-IO controller on each tick.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Sensors {
    pub cpu_temp_c: f32,
    pub gpu_temp_c: f32,
    pub ambient_temp_c: f32,
    pub vrm_temp_c: f32,
    pub memory_temp_c: f32,
    pub power_watts: f32,
    pub fan_rpm: Option<u32>,
}

impl Sensors {
    pub fn die_max_c(&self) -> f32 {
        self.cpu_temp_c.max(self.gpu_temp_c)
    }

    pub fn chassis_max_c(&self) -> f32 {
        self.ambient_temp_c.max(self.vrm_temp_c)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FanAction {
    NoChange,
    SetDuty(u8),
    RestoreEcAuto,
}

#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub struct Decision {
    pub action: FanAction,
    pub target_duty: f32,
    pub applied_duty: u8,
    pub power_ema_w: f32,
    pub psu_est_c: f32,
    pub power_duty: f32,
    pub psu_floor_duty: f32,
    pub thermal_duty: f32,
    pub emergency: bool,
    pub reason: &'static str,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ControllerConfig {
    /// Baseline floor at idle (0% = fan completely stopped / 0 RPM).
    pub idle_duty_pct: f32,
    /// Minimum non-zero PWM duty once spinning (avoids low-PWM motor stall/ticking).
    pub min_spin_duty_pct: f32,
    /// Target duty required to wake the fan from 0 RPM.
    pub spin_up_duty_pct: f32,
    /// Target duty below which a spinning fan returns cleanly to 0 RPM.
    pub spin_down_duty_pct: f32,
    /// Duty reached at `power_full_w` from wattage alone.
    pub power_full_duty_pct: f32,
    pub max_duty_pct: f32,

    /// Fast continuous wattage-to-duty curve.
    pub power_idle_w: f32,
    pub power_full_w: f32,
    /// Power EMA time constant on rising load (0.0 = instant attack; power1_average is already ~1s avg).
    pub power_tau_up_s: f32,
    /// Power EMA time constant on falling load (seconds) — smooths release without chattering.
    pub power_tau_s: f32,
    /// Curve exponent (1.0 = linear with watts, <1.0 = stronger early lift, >1.0 = quieter low load).
    pub power_exponent: f32,

    /// Virtual PSU thermal observer (disabled when `psu_floor_max_duty_pct <= idle_duty_pct`).
    pub psu_loss_frac: f32,
    pub psu_base_w: f32,
    pub psu_c_thermal: f32,
    pub psu_g_passive: f32,
    pub psu_g_fan: f32,
    pub psu_floor_start_c: f32,
    pub psu_floor_full_c: f32,
    pub psu_floor_max_duty_pct: f32,

    /// Thermal backstop: stays completely out of the way during normal operation and only
    /// boosts duty if die or chassis gets genuinely hot.
    pub die_backstop_start_c: f32,
    pub die_backstop_full_c: f32,
    pub chassis_backstop_start_c: f32,
    pub chassis_backstop_full_c: f32,
    pub chassis_backstop_max_duty_pct: f32,

    /// Output quantization hysteresis (%) to avoid +/-1% EC write chatter.
    pub duty_hysteresis_pct: f32,

    /// Hard thermal latch: force and hold 100% fan duty + emergency alert until cooled.
    pub emergency_temp_c: f32,
    pub emergency_clear_c: f32,
}

impl Default for ControllerConfig {
    /// Calibrated for Framework Desktop (Strix Halo, Cooler Master 120mm) with 0-RPM idle:
    /// - idle (<= ~41W / <75°C die) -> 0% (fan completely stopped; wakes at >=18% / ~52W or ~75°C die)
    /// - 70 W                       -> 32% (~720 RPM)
    /// - 100 W                      -> 54% (~1320 RPM)
    /// - 145 W (gufo)               -> 88% (~2150 RPM)
    /// Instant attack on rising wattage/die temp, 1.0s smooth release on cooldown.
    /// Thermal backstop ramps smoothly 0% -> 100% across 72°C..88°C die;
    /// emergency latch holds 100% duty at >=95°C (clears <=88°C). EC auto is only
    /// restored on sensor fault or daemon exit.
    fn default() -> Self {
        Self {
            idle_duty_pct: 0.0,
            min_spin_duty_pct: 18.0,
            spin_up_duty_pct: 18.0,
            spin_down_duty_pct: 10.0,
            power_full_duty_pct: 88.0,
            max_duty_pct: 100.0,

            power_idle_w: 28.0,
            power_full_w: 145.0,
            power_tau_up_s: 0.0,
            power_tau_s: 1.0,
            power_exponent: 1.0,

            psu_loss_frac: 0.11,
            psu_base_w: 3.5,
            psu_c_thermal: 180.0,
            psu_g_passive: 0.45,
            psu_g_fan: 0.90,
            psu_floor_start_c: 55.0,
            psu_floor_full_c: 68.0,
            psu_floor_max_duty_pct: 0.0,

            die_backstop_start_c: 70.0,
            die_backstop_full_c: 86.0,
            chassis_backstop_start_c: 44.0,
            chassis_backstop_full_c: 56.0,
            chassis_backstop_max_duty_pct: 65.0,

            duty_hysteresis_pct: 1.8,

            emergency_temp_c: 95.0,
            emergency_clear_c: 88.0,
        }
    }
}

/// Pure sans-IO fast wattage-driven thermal controller with virtual PSU heat observer.
#[derive(Debug, Clone)]
pub struct ThermalController {
    cfg: ControllerConfig,
    initialized: bool,
    power_ema_w: f32,
    die_ema_c: f32,
    chassis_ema_c: f32,
    psu_est_c: f32,
    last_sent_duty: Option<u8>,
    emergency: bool,
}

impl ThermalController {
    pub fn new(cfg: ControllerConfig) -> Self {
        Self {
            cfg,
            initialized: false,
            power_ema_w: 0.0,
            die_ema_c: 0.0,
            chassis_ema_c: 0.0,
            psu_est_c: 45.0,
            last_sent_duty: None,
            emergency: false,
        }
    }

    pub fn config(&self) -> &ControllerConfig {
        &self.cfg
    }

    pub fn on_sensor_fault(&mut self) -> FanAction {
        if !self.emergency || self.last_sent_duty.is_some() {
            self.emergency = true;
            self.last_sent_duty = None;
            FanAction::RestoreEcAuto
        } else {
            FanAction::NoChange
        }
    }

    /// Called after waking from system suspend (`sleep_secs` elapsed while suspended).
    /// Decays modeled PSU heat across the sleep duration, re-seeds fast EMAs to live
    /// post-wake sensors, and clears `last_sent_duty` so the next `step()` unconditionally
    /// re-applies fan duty (the EC resets fan control to auto/0 RPM across suspend).
    pub fn on_resume(&mut self, sleep_secs: f32, sensors: &Sensors) {
        let sleep = sleep_secs.max(0.0);
        let chassis = sensors.chassis_max_c();
        if self.initialized {
            // While suspended, PSU draw is ~0W and cools passively toward case ambient.
            let tau_psu_sleep = (self.cfg.psu_c_thermal / self.cfg.psu_g_passive.max(0.05)).max(10.0);
            let decay = (-sleep / tau_psu_sleep).exp();
            self.psu_est_c = chassis + (self.psu_est_c - chassis).max(0.0) * decay;
        } else {
            self.psu_est_c = chassis;
        }
        self.initialized = true;
        self.power_ema_w = sensors.power_watts.max(0.0);
        self.die_ema_c = sensors.die_max_c();
        self.chassis_ema_c = chassis;
        self.emergency = false;
        self.last_sent_duty = None;
    }

    pub fn step(&mut self, sensors: &Sensors, dt_s: f32) -> Decision {
        let dt = dt_s.clamp(0.05, 10.0);
        let die_raw = sensors.die_max_c();
        let chassis_raw = sensors.chassis_max_c();
        let power_raw = sensors.power_watts.max(0.0);

        if !self.initialized {
            self.initialized = true;
            self.power_ema_w = power_raw;
            self.die_ema_c = die_raw;
            self.chassis_ema_c = chassis_raw;
            // Start virtual PSU near idle equilibrium above measured board ambient.
            let g0 = self.psu_conductance(self.cfg.idle_duty_pct);
            let p0 = self.cfg.psu_base_w + self.cfg.psu_loss_frac * self.cfg.power_idle_w;
            self.psu_est_c = chassis_raw + p0 / g0;
        } else {
            let p_tau = if power_raw > self.power_ema_w {
                self.cfg.power_tau_up_s
            } else {
                self.cfg.power_tau_s
            };
            self.power_ema_w += ema_alpha(dt, p_tau) * (power_raw - self.power_ema_w);

            let d_tau = if die_raw > self.die_ema_c { 0.0 } else { 1.0 };
            self.die_ema_c += ema_alpha(dt, d_tau) * (die_raw - self.die_ema_c);
            self.chassis_ema_c += ema_alpha(dt, 5.0) * (chassis_raw - self.chassis_ema_c);

            // Advance virtual PSU RC thermal observer using actual active fan duty.
            let active_duty = self
                .last_sent_duty
                .map(|d| d as f32)
                .unwrap_or(self.cfg.idle_duty_pct);
            let p_psu = self.cfg.psu_base_w + self.cfg.psu_loss_frac * power_raw;
            let g_psu = self.psu_conductance(active_duty);
            let d_psu = (p_psu - g_psu * (self.psu_est_c - self.chassis_ema_c))
                / self.cfg.psu_c_thermal.max(10.0);
            self.psu_est_c = (self.psu_est_c + d_psu * dt).clamp(self.chassis_ema_c, 110.0);
        }

        // Dynamic PSU-heat fan floor from accumulated thermal energy in the PSU observer
        let psu_span = (self.cfg.psu_floor_full_c - self.cfg.psu_floor_start_c).max(1.0);
        let psu_frac = ((self.psu_est_c - self.cfg.psu_floor_start_c) / psu_span).clamp(0.0, 1.0);
        let psu_floor_duty = self.cfg.idle_duty_pct
            + psu_frac * (self.cfg.psu_floor_max_duty_pct - self.cfg.idle_duty_pct).max(0.0);

        // 1) Hard emergency thermal latch: force and hold 100% duty (never hand back to the
        //    slower EC auto curve while sensors are healthy; EC auto is only for sensor faults/exit).
        if die_raw >= self.cfg.emergency_temp_c {
            self.emergency = true;
        } else if self.emergency && die_raw <= self.cfg.emergency_clear_c {
            self.emergency = false;
        }
        if self.emergency {
            let max_u8 = self.cfg.max_duty_pct.round().clamp(0.0, 100.0) as u8;
            let action = if self.last_sent_duty == Some(max_u8) {
                FanAction::NoChange
            } else {
                self.last_sent_duty = Some(max_u8);
                FanAction::SetDuty(max_u8)
            };
            return Decision {
                action,
                target_duty: self.cfg.max_duty_pct,
                applied_duty: max_u8,
                power_ema_w: self.power_ema_w,
                psu_est_c: self.psu_est_c,
                power_duty: self.cfg.max_duty_pct,
                psu_floor_duty,
                thermal_duty: self.cfg.max_duty_pct,
                emergency: true,
                reason: if die_raw >= self.cfg.emergency_temp_c {
                    "emergency-max"
                } else {
                    "emergency-hold"
                },
            };
        }

        // 2) Primary driver: fast continuous wattage curve above the floor
        let power_span = (self.cfg.power_full_w - self.cfg.power_idle_w).max(1.0);
        let power_ratio = ((self.power_ema_w - self.cfg.power_idle_w) / power_span).max(0.0);
        let shaped_ratio = if power_ratio <= 1.0 {
            power_ratio.powf(self.cfg.power_exponent)
        } else {
            power_ratio
        };
        let power_duty = (self.cfg.idle_duty_pct
            + shaped_ratio * (self.cfg.power_full_duty_pct - self.cfg.idle_duty_pct))
            .clamp(self.cfg.idle_duty_pct, self.cfg.max_duty_pct);

        // 4) Thermal safety backstops (smooth continuous ramps from idle floor)
        let die_span = (self.cfg.die_backstop_full_c - self.cfg.die_backstop_start_c).max(1.0);
        let die_frac = ((self.die_ema_c - self.cfg.die_backstop_start_c) / die_span).clamp(0.0, 1.0);
        let die_duty =
            self.cfg.idle_duty_pct + die_frac * (self.cfg.max_duty_pct - self.cfg.idle_duty_pct);

        let ch_span = (self.cfg.chassis_backstop_full_c - self.cfg.chassis_backstop_start_c).max(1.0);
        let ch_frac =
            ((self.chassis_ema_c - self.cfg.chassis_backstop_start_c) / ch_span).clamp(0.0, 1.0);
        let chassis_duty = self.cfg.idle_duty_pct
            + ch_frac * (self.cfg.chassis_backstop_max_duty_pct - self.cfg.idle_duty_pct).max(0.0);

        let thermal_duty = die_duty.max(chassis_duty);
        let raw_target_duty = power_duty.max(psu_floor_duty).max(thermal_duty);

        // 4) Zero-RPM hysteresis + minimum spin duty so a stopped fan doesn't stall/tick at 2..15%
        let target_duty = if self.cfg.idle_duty_pct <= 0.5 && self.cfg.min_spin_duty_pct > 0.0 {
            let currently_spinning = self.last_sent_duty.is_some_and(|d| d > 0);
            if currently_spinning {
                if raw_target_duty <= self.cfg.spin_down_duty_pct {
                    0.0
                } else {
                    raw_target_duty.max(self.cfg.min_spin_duty_pct)
                }
            } else if raw_target_duty >= self.cfg.spin_up_duty_pct {
                raw_target_duty.max(self.cfg.min_spin_duty_pct)
            } else {
                0.0
            }
        } else {
            raw_target_duty
        };

        let reason = if target_duty <= self.cfg.idle_duty_pct + 0.5 {
            if self.cfg.idle_duty_pct <= 0.5 {
                "idle-stop"
            } else {
                "idle-floor"
            }
        } else if die_duty >= raw_target_duty - 0.1 && die_duty > self.cfg.idle_duty_pct + 0.5 {
            "die-backstop"
        } else if chassis_duty >= raw_target_duty - 0.1
            && chassis_duty > self.cfg.idle_duty_pct + 0.5
        {
            "chassis-backstop"
        } else if power_duty >= psu_floor_duty && power_duty > self.cfg.idle_duty_pct + 0.5 {
            "wattage"
        } else if psu_floor_duty > self.cfg.idle_duty_pct + 0.5 {
            "psu-heat-floor"
        } else {
            "idle-floor"
        };

        // 5) Direct write with small deadband hysteresis (zero artificial slew drag!)
        let rounded = target_duty.round().clamp(0.0, 100.0) as u8;
        let action = match self.last_sent_duty {
            None => {
                self.last_sent_duty = Some(rounded);
                FanAction::SetDuty(rounded)
            }
            Some(prev) => {
                let diff = (target_duty - prev as f32).abs();
                let snapped_to_edge =
                    (rounded as f32 <= self.cfg.idle_duty_pct + 0.5 && prev != rounded)
                        || (rounded as f32 >= self.cfg.max_duty_pct - 0.5 && prev != rounded);
                if diff >= self.cfg.duty_hysteresis_pct || snapped_to_edge {
                    self.last_sent_duty = Some(rounded);
                    FanAction::SetDuty(rounded)
                } else {
                    FanAction::NoChange
                }
            }
        };

        let applied_duty = self.last_sent_duty.unwrap_or(rounded);
        Decision {
            action,
            target_duty,
            applied_duty,
            power_ema_w: self.power_ema_w,
            psu_est_c: self.psu_est_c,
            power_duty,
            psu_floor_duty,
            thermal_duty,
            emergency: false,
            reason,
        }
    }

    fn psu_conductance(&self, duty_pct: f32) -> f32 {
        let f = (duty_pct / 100.0).clamp(0.0, 1.0);
        (self.cfg.psu_g_passive + self.cfg.psu_g_fan * f.powf(0.85)).max(0.05)
    }
}

fn ema_alpha(dt: f32, tau_s: f32) -> f32 {
    if tau_s <= 0.0 {
        1.0
    } else {
        1.0 - (-dt / tau_s).exp()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_wattage_within_seconds_up_and_down() {
        let mut ctrl = ThermalController::new(ControllerConfig::default());
        let idle = Sensors {
            cpu_temp_c: 52.0,
            gpu_temp_c: 48.0,
            ambient_temp_c: 44.0,
            vrm_temp_c: 45.0,
            memory_temp_c: 46.0,
            power_watts: 22.0,
            fan_rpm: Some(0),
        };
        for _ in 0..5 {
            ctrl.step(&idle, 0.5);
        }
        assert_eq!(ctrl.step(&idle, 0.5).applied_duty, 0);

        // Jump to 145W gufo load -> instant attack reaches 88% on the very first 200ms tick!
        let load = Sensors {
            cpu_temp_c: 78.0,
            gpu_temp_c: 78.0,
            power_watts: 145.0,
            ..idle
        };
        let d_first = ctrl.step(&load, 0.2);
        assert!(
            d_first.applied_duty >= 85,
            "expected instant attack to >=85% on first tick at 145W, got {}%",
            d_first.applied_duty
        );

        // Drop back to 22W idle -> glides down smoothly and stops cleanly back to 0% within ~4 seconds!
        let mut d_back = ctrl.step(&idle, 0.5);
        for _ in 0..7 {
            d_back = ctrl.step(&idle, 0.5);
        }
        assert_eq!(
            d_back.applied_duty, 0,
            "expected clean return to 0% at idle, got {}%",
            d_back.applied_duty
        );
    }

    #[test]
    fn psu_observer_raises_floor_when_enabled() {
        let cfg = ControllerConfig {
            idle_duty_pct: 30.0,
            psu_floor_max_duty_pct: 52.0,
            ..ControllerConfig::default()
        };
        let mut ctrl = ThermalController::new(cfg);
        let idle = Sensors {
            cpu_temp_c: 50.0,
            gpu_temp_c: 46.0,
            ambient_temp_c: 43.0,
            vrm_temp_c: 44.0,
            memory_temp_c: 45.0,
            power_watts: 22.0,
            fan_rpm: Some(670),
        };
        let d0 = ctrl.step(&idle, 1.0);
        assert_eq!(d0.applied_duty, 30);

        // 2 minutes of 145W gufo load warms the virtual PSU and lifts the dynamic floor.
        let load = Sensors {
            cpu_temp_c: 80.0,
            gpu_temp_c: 80.0,
            ambient_temp_c: 50.0,
            vrm_temp_c: 52.0,
            memory_temp_c: 54.0,
            power_watts: 145.0,
            fan_rpm: Some(1800),
        };
        for _ in 0..120 {
            ctrl.step(&load, 1.0);
        }

        // Right after load stops (power drops to 22W), wattage drops fast but PSU floor stays elevated!
        let mut after_10s = ctrl.step(&idle, 1.0);
        for _ in 0..9 {
            after_10s = ctrl.step(&idle, 1.0);
        }
        assert!(
            after_10s.psu_floor_duty > 35.0 && after_10s.applied_duty >= 35,
            "expected elevated PSU cooling floor after 2m @ 145W, got floor={:.1}% applied={}% psu_est={:.1}C",
            after_10s.psu_floor_duty,
            after_10s.applied_duty,
            after_10s.psu_est_c
        );

        // After 6 minutes of idle cooling, PSU observer cools back down to the 30% idle floor.
        let mut cooled = after_10s;
        for _ in 0..360 {
            cooled = ctrl.step(&idle, 1.0);
        }
        assert_eq!(cooled.applied_duty, 30);
    }

    #[test]
    fn emergency_latches_full_duty_and_recovers_with_hysteresis() {
        let mut ctrl = ThermalController::new(ControllerConfig::default());
        let ok = Sensors {
            cpu_temp_c: 50.0,
            gpu_temp_c: 48.0,
            ambient_temp_c: 42.0,
            vrm_temp_c: 42.0,
            memory_temp_c: 44.0,
            power_watts: 25.0,
            fan_rpm: Some(450),
        };
        ctrl.step(&ok, 1.0);

        let hot = Sensors {
            cpu_temp_c: 95.5,
            ..ok
        };
        let d = ctrl.step(&hot, 1.0);
        assert_eq!(d.action, FanAction::SetDuty(100));
        assert_eq!(d.applied_duty, 100);
        assert!(d.emergency);

        // Subsequent ticks while hot hold 100% without redundant writes or EC-auto handback.
        let d2 = ctrl.step(&hot, 1.0);
        assert_eq!(d2.action, FanAction::NoChange);
        assert_eq!(d2.applied_duty, 100);
        assert!(d2.emergency);

        let warm = Sensors {
            cpu_temp_c: 90.0,
            ..ok
        };
        let d_warm = ctrl.step(&warm, 1.0);
        assert!(d_warm.emergency);
        assert_eq!(d_warm.applied_duty, 100);

        let cool = Sensors {
            cpu_temp_c: 78.0,
            ..ok
        };
        let recovered = ctrl.step(&cool, 1.0);
        assert!(!recovered.emergency);
        assert!(matches!(recovered.action, FanAction::SetDuty(_)));

        // Sensor fault still hands control back to EC auto.
        assert_eq!(ctrl.on_sensor_fault(), FanAction::RestoreEcAuto);
    }

    #[test]
    fn resume_decays_psu_and_forces_ec_resync() {
        let mut ctrl = ThermalController::new(ControllerConfig::default());
        let hot = Sensors {
            cpu_temp_c: 78.0,
            gpu_temp_c: 76.0,
            ambient_temp_c: 48.0,
            vrm_temp_c: 49.0,
            memory_temp_c: 50.0,
            power_watts: 140.0,
            fan_rpm: Some(1750),
        };
        for _ in 0..120 {
            ctrl.step(&hot, 1.0);
        }
        let idle_before = Sensors {
            cpu_temp_c: 48.0,
            gpu_temp_c: 44.0,
            ambient_temp_c: 40.0,
            vrm_temp_c: 40.0,
            memory_temp_c: 40.0,
            power_watts: 22.0,
            fan_rpm: Some(670),
        };
        for _ in 0..400 {
            ctrl.step(&idle_before, 1.0);
        }
        // Steady at 0% before suspend -> NoChange
        assert_eq!(ctrl.step(&idle_before, 0.2).action, FanAction::NoChange);

        // Wake after 8 hours asleep in a cool room -> must cool PSU estimate AND re-send SetDuty(0)!
        let cold_wake = Sensors {
            cpu_temp_c: 35.0,
            gpu_temp_c: 30.0,
            ambient_temp_c: 23.0,
            vrm_temp_c: 23.0,
            memory_temp_c: 23.0,
            power_watts: 22.0,
            fan_rpm: Some(0),
        };
        ctrl.on_resume(8.0 * 3600.0, &cold_wake);
        let d = ctrl.step(&cold_wake, 0.2);
        assert_eq!(d.action, FanAction::SetDuty(0));
        assert!(
            d.psu_est_c < 26.0,
            "expected PSU estimate to cool across 8h suspend, got {:.1}C",
            d.psu_est_c
        );
    }
}
