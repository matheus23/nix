use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::controller::{ControllerConfig, Sensors, ThermalController};

/// Two-node coupled RC thermal plant model for a compact SFF APU desktop:
/// - Node 1: APU silicon die (`t_die`) — small heat capacity, fast response to wattage.
/// - Node 2: Heatsink + 4.5L chassis/PSU air (`t_case`) — large thermal mass, cooled by
///   passive convection (`g_passive`) + fan-driven airflow (`g_fan * (duty/100)^1.2`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ThermalPlant {
    pub room_temp_c: f32,
    /// Die heat capacity (J/K)
    pub c_die: f32,
    /// Thermal conductance die -> heatsink/case (W/K)
    pub g_die_case: f32,
    /// Combined heatsink + internal air/board thermal capacity (J/K)
    pub c_case: f32,
    /// Passive convection conductance at 0% fan (W/K)
    pub g_passive: f32,
    /// Additional forced-airflow conductance at 100% fan (W/K)
    pub g_fan_max: f32,
    /// Fraction of APU power that adds PSU conversion heat into the case
    pub psu_loss_frac: f32,
    /// Baseline PSU standby heat (W)
    pub psu_base_w: f32,
}

impl Default for ThermalPlant {
    /// Initial physical estimates for a 4.5L Strix Halo Framework Desktop (tuned further by `fit`).
    fn default() -> Self {
        Self {
            room_temp_c: 23.0,
            c_die: 16.0,
            g_die_case: 2.3,
            c_case: 950.0,
            g_passive: 1.25,
            g_fan_max: 5.5,
            psu_loss_frac: 0.10,
            psu_base_w: 3.5,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PlantState {
    pub t_die: f32,
    pub t_case: f32,
}

impl ThermalPlant {
    pub fn equilibrium(&self, power_w: f32, duty_pct: f32) -> PlantState {
        let g_out = self.case_conductance(duty_pct);
        let p_total = power_w * (1.0 + self.psu_loss_frac) + self.psu_base_w;
        let t_case = self.room_temp_c + p_total / g_out;
        let t_die = t_case + power_w / self.g_die_case;
        PlantState { t_die, t_case }
    }

    pub fn case_conductance(&self, duty_pct: f32) -> f32 {
        let f = (duty_pct / 100.0).clamp(0.0, 1.0);
        // Low-RPM airflow breaks stagnant boundary layers quickly (sub-linear onset).
        self.g_passive + self.g_fan_max * f.powf(0.85)
    }

    pub fn step(&self, state: &mut PlantState, power_w: f32, duty_pct: f32, dt_s: f32) {
        // Sub-step at <= 0.25s for numerical stability even with small c_die.
        let substeps = ((dt_s / 0.25).ceil() as usize).max(1);
        let h = dt_s / substeps as f32;
        let g_out = self.case_conductance(duty_pct);
        let p_psu = power_w * self.psu_loss_frac + self.psu_base_w;

        for _ in 0..substeps {
            let q_die_to_case = self.g_die_case * (state.t_die - state.t_case);
            let q_case_to_room = g_out * (state.t_case - self.room_temp_c);

            let d_die = (power_w - q_die_to_case) / self.c_die;
            let d_case = (q_die_to_case + p_psu - q_case_to_room) / self.c_case;

            state.t_die += d_die * h;
            state.t_case += d_case * h;
        }
    }

    pub fn to_sensors(&self, state: PlantState, power_w: f32, duty_pct: f32) -> Sensors {
        Sensors {
            cpu_temp_c: state.t_die,
            gpu_temp_c: state.t_die - 3.5,
            ambient_temp_c: state.t_case,
            vrm_temp_c: state.t_case - 0.8 + (power_w - 25.0).max(0.0) * 0.04,
            memory_temp_c: state.t_case + 1.5,
            power_watts: power_w,
            fan_rpm: Some((duty_pct * 24.5).round() as u32),
        }
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct SimPoint {
    pub t_s: f32,
    pub power_w: f32,
    pub t_die: f32,
    pub t_case: f32,
    pub duty_pct: f32,
    pub reason: &'static str,
}

#[derive(Debug, Clone)]
pub struct SimSummary {
    pub name: String,
    pub points: Vec<SimPoint>,
    pub peak_die_c: f32,
    pub peak_case_c: f32,
    pub end_case_c: f32,
    pub peak_duty: f32,
    pub max_slew_pct_s: f32,
    pub ec_writes: usize,
}

pub fn run_closed_loop(
    name: &str,
    plant: ThermalPlant,
    cfg: ControllerConfig,
    duration_s: usize,
    init_state: PlantState,
    power_fn: impl Fn(usize) -> f32,
    stock_zero_rpm: bool,
) -> SimSummary {
    let mut state = init_state;
    let mut ctrl = ThermalController::new(cfg);
    let mut points = Vec::with_capacity(duration_s);
    let mut prev_duty = if stock_zero_rpm { 0.0 } else { ctrl.config().idle_duty_pct };
    let mut peak_die_c = state.t_die;
    let mut peak_case_c = state.t_case;
    let mut peak_duty = 0.0f32;
    let mut max_slew_pct_s = 0.0f32;
    let mut ec_writes = 0usize;

    for t in 0..duration_s {
        let p = power_fn(t);
        let sensors = plant.to_sensors(state, p, prev_duty);
        let (duty, reason) = if stock_zero_rpm {
            // Rough model of stock EC: 0% until die > 62C, then steep ramp.
            let d = if sensors.die_max_c() < 62.0 {
                0.0
            } else {
                ((sensors.die_max_c() - 62.0) / 23.0 * 100.0).clamp(0.0, 100.0)
            };
            (d, "stock-ec")
        } else {
            let dec = ctrl.step(&sensors, 1.0);
            if !matches!(dec.action, crate::controller::FanAction::NoChange) {
                ec_writes += 1;
            }
            (dec.applied_duty as f32, dec.reason)
        };

        if t > 0 {
            max_slew_pct_s = max_slew_pct_s.max((duty - prev_duty).abs());
        }
        prev_duty = duty;
        plant.step(&mut state, p, duty, 1.0);

        peak_die_c = peak_die_c.max(state.t_die);
        peak_case_c = peak_case_c.max(state.t_case);
        peak_duty = peak_duty.max(duty);

        points.push(SimPoint {
            t_s: t as f32,
            power_w: p,
            t_die: state.t_die,
            t_case: state.t_case,
            duty_pct: duty,
            reason,
        });
    }

    SimSummary {
        name: name.to_string(),
        end_case_c: state.t_case,
        points,
        peak_die_c,
        peak_case_c,
        peak_duty,
        max_slew_pct_s,
        ec_writes,
    }
}

pub fn render_ascii_plot(summary: &SimSummary, width: usize, height: usize) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "\n=== {} ===\nPeak Die: {:.1}°C | Peak Case/PSU: {:.1}°C (end {:.1}°C) | Peak Duty: {:.0}% | Max Slew: {:.1}%/s | EC cmds: {}\n",
        summary.name,
        summary.peak_die_c,
        summary.peak_case_c,
        summary.end_case_c,
        summary.peak_duty,
        summary.max_slew_pct_s,
        summary.ec_writes
    ));
    if summary.points.is_empty() {
        return out;
    }

    // Plot Die (D), Case (C), Duty (F), Power/1.5 (P) on 0..100 vertical scale.
    let mut grid = vec![vec![' '; width]; height];
    let n = summary.points.len();
    for x in 0..width {
        let idx = (x * (n - 1)) / (width - 1).max(1);
        let pt = &summary.points[idx];
        let mut put = |val: f32, ch: char| {
            let norm = (val / 100.0).clamp(0.0, 1.0);
            let row = ((1.0 - norm) * (height - 1) as f32).round() as usize;
            grid[row][x] = ch;
        };
        put(pt.power_w / 1.5, '.');
        put(pt.t_case, 'C');
        put(pt.t_die, 'D');
        put(pt.duty_pct, '#');
    }

    for (r, row) in grid.iter().enumerate() {
        let label = 100 - (r * 100) / (height - 1).max(1);
        let line: String = row.iter().collect();
        out.push_str(&format!("{label:3} |{line}|\n"));
    }
    out.push_str(&format!(
        "    +{}+\n",
        "-".repeat(width)
    ));
    out.push_str(&format!(
        "    0s{:>w$}s   Legend: #=Fan%  D=Die°C  C=Case/PSU°C  .=Power(W/1.5)\n",
        summary.points.len(),
        w = width.saturating_sub(3)
    ));
    out
}

#[derive(Debug, Clone, Copy)]
pub struct TraceSample {
    pub t_s: f32,
    pub power_w: f32,
    pub cpu_c: f32,
    pub gpu_c: f32,
    pub ambient_c: f32,
    pub vrm_c: f32,
    pub mem_c: f32,
    pub fan_rpm: u32,
}

pub fn load_trace_csv(path: &Path) -> Result<Vec<TraceSample>> {
    let f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let reader = BufReader::new(f);
    let mut samples = Vec::new();
    for (lineno, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("t_s") {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').collect();
        if cols.len() < 8 {
            bail!("line {}: expected 8 CSV columns, got {}", lineno + 1, cols.len());
        }
        samples.push(TraceSample {
            t_s: cols[0].parse()?,
            power_w: cols[1].parse()?,
            cpu_c: cols[2].parse()?,
            gpu_c: cols[3].parse()?,
            ambient_c: cols[4].parse()?,
            vrm_c: cols[5].parse()?,
            mem_c: cols[6].parse()?,
            fan_rpm: cols[7].parse().unwrap_or(0),
        });
    }
    if samples.len() < 5 {
        bail!("trace {} has too few samples ({})", path.display(), samples.len());
    }
    Ok(samples)
}

#[derive(Debug, Clone)]
pub struct FitResult {
    pub plant: ThermalPlant,
    pub rmse_die_c: f32,
    pub rmse_case_c: f32,
}

/// Fits the two-node physical RC thermal plant to a real hardware trace using coordinate descent.
pub fn fit_plant_to_trace(samples: &[TraceSample], room_temp_c: f32) -> FitResult {
    let mut best = ThermalPlant {
        room_temp_c,
        ..ThermalPlant::default()
    };

    let eval_loss = |p: ThermalPlant| -> (f32, f32, f32) {
        let mut st = PlantState {
            t_die: samples[0].cpu_c.max(samples[0].gpu_c),
            t_case: samples[0].ambient_c,
        };
        let mut sq_die = 0.0f32;
        let mut sq_case = 0.0f32;
        for i in 1..samples.len() {
            let dt = (samples[i].t_s - samples[i - 1].t_s).clamp(0.1, 10.0);
            // Approximate observed duty from fan1_rpm (~2450 RPM @ 100% on the 120mm fan).
            let duty_est = (samples[i - 1].fan_rpm as f32 / 24.5).clamp(0.0, 100.0);
            p.step(&mut st, samples[i - 1].power_w, duty_est, dt);
            let obs_die = samples[i].cpu_c.max(samples[i].gpu_c);
            let obs_case = samples[i].ambient_c;
            sq_die += (st.t_die - obs_die).powi(2);
            sq_case += (st.t_case - obs_case).powi(2);
        }
        let n = (samples.len() - 1) as f32;
        let rmse_die = (sq_die / n).sqrt();
        let rmse_case = (sq_case / n).sqrt();
        // Weight case/ambient fit strongly since preventing chassis/PSU soak is a primary goal.
        (rmse_die + 1.8 * rmse_case, rmse_die, rmse_case)
    };

    let (mut best_loss, mut best_die, mut best_case) = eval_loss(best);

        // Multi-scale coordinate descent across the 5 core physical constants.
    let scales = [0.35f32, 0.15, 0.06, 0.02];
    for &step_frac in &scales {
        for _ in 0..10 {
            let mut improved = false;
            for param_idx in 0..5 {
                for &dir in &[-1.0f32, 1.0] {
                    let mut cand = best;
                    let mult = 1.0 + dir * step_frac;
                    match param_idx {
                        0 => cand.c_die = (cand.c_die * mult).clamp(2.0, 120.0),
                        1 => cand.g_die_case = (cand.g_die_case * mult).clamp(0.5, 10.0),
                        2 => cand.c_case = (cand.c_case * mult).clamp(150.0, 5000.0),
                        3 => cand.g_passive = (cand.g_passive * mult).clamp(0.4, 4.0),
                        4 => cand.g_fan_max = (cand.g_fan_max * mult).clamp(1.5, 15.0),
                        _ => {}
                    }
                    let (loss, rd, rc) = eval_loss(cand);
                    if loss < best_loss - 1e-4 {
                        best = cand;
                        best_loss = loss;
                        best_die = rd;
                        best_case = rc;
                        improved = true;
                    }
                }
            }
            if !improved {
                break;
            }
        }
    }

    FitResult {
        plant: best,
        rmse_die_c: best_die,
        rmse_case_c: best_case,
    }
}

/// Replays the sans-IO controller over a real recorded CSV trace (open-loop inspection).
pub fn replay_trace(samples: &[TraceSample], cfg: ControllerConfig) -> SimSummary {
    let mut ctrl = ThermalController::new(cfg);
    let mut points = Vec::with_capacity(samples.len());
    let mut prev_duty = ctrl.config().idle_duty_pct;
    let mut peak_die_c = 0.0f32;
    let mut peak_case_c = 0.0f32;
    let mut peak_duty = 0.0f32;
    let mut max_slew_pct_s = 0.0f32;
    let mut ec_writes = 0usize;

    for (i, s) in samples.iter().enumerate() {
        let dt = if i == 0 {
            1.0
        } else {
            (s.t_s - samples[i - 1].t_s).clamp(0.1, 10.0)
        };
        let sensors = Sensors {
            cpu_temp_c: s.cpu_c,
            gpu_temp_c: s.gpu_c,
            ambient_temp_c: s.ambient_c,
            vrm_temp_c: s.vrm_c,
            memory_temp_c: s.mem_c,
            power_watts: s.power_w,
            fan_rpm: Some(s.fan_rpm),
        };
        let dec = ctrl.step(&sensors, dt);
        if !matches!(dec.action, crate::controller::FanAction::NoChange) {
            ec_writes += 1;
        }
        let duty = dec.applied_duty as f32;
        if i > 0 {
            max_slew_pct_s = max_slew_pct_s.max((duty - prev_duty).abs() / dt);
        }
        prev_duty = duty;
        let die = sensors.die_max_c();
        peak_die_c = peak_die_c.max(die);
        peak_case_c = peak_case_c.max(s.ambient_c);
        peak_duty = peak_duty.max(duty);

        points.push(SimPoint {
            t_s: s.t_s,
            power_w: s.power_w,
            t_die: die,
            t_case: s.ambient_c,
            duty_pct: duty,
            reason: dec.reason,
        });
    }

    SimSummary {
        name: "Trace Replay (Controller Response)".to_string(),
        end_case_c: samples.last().map(|s| s.ambient_c).unwrap_or(0.0),
        points,
        peak_die_c,
        peak_case_c,
        peak_duty,
        max_slew_pct_s,
        ec_writes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_floor_prevents_chassis_soak_when_enabled() {
        let plant = ThermalPlant::default();
        let start = PlantState {
            t_die: 46.0,
            t_case: 35.0,
        };
        let cfg = ControllerConfig {
            idle_duty_pct: 30.0,
            ..ControllerConfig::default()
        };
        let stock = run_closed_loop(
            "stock-idle",
            plant,
            cfg.clone(),
            900,
            start,
            |_| 26.0,
            true,
        );
        let ours = run_closed_loop(
            "fw-thermal-idle",
            plant,
            cfg,
            900,
            start,
            |_| 26.0,
            false,
        );
        assert!(
            ours.end_case_c + 5.0 < stock.end_case_c,
            "expected fw-thermal case temp ({:.1}C) to stay much cooler than stock 0-RPM ({:.1}C)",
            ours.end_case_c,
            stock.end_case_c
        );
        assert!(ours.peak_duty <= 32.0);
    }

    #[test]
    fn fitter_recovers_synthetic_plant() {
        let true_plant = ThermalPlant {
            room_temp_c: 22.0,
            c_die: 22.0,
            g_die_case: 2.8,
            c_case: 800.0,
            g_passive: 1.4,
            g_fan_max: 6.0,
            psu_loss_frac: 0.10,
            psu_base_w: 3.5,
        };
        let mut st = true_plant.equilibrium(25.0, 0.0);
        let mut trace = Vec::new();
        for t in 0..180 {
            let p = if (20..90).contains(&t) { 95.0 } else { 25.0 };
            let duty = if st.t_die > 65.0 { 35.0 } else { 0.0 };
            trace.push(TraceSample {
                t_s: t as f32,
                power_w: p,
                cpu_c: st.t_die,
                gpu_c: st.t_die - 3.0,
                ambient_c: st.t_case,
                vrm_c: st.t_case,
                mem_c: st.t_case,
                fan_rpm: (duty * 24.5) as u32,
            });
            true_plant.step(&mut st, p, duty, 1.0);
        }

        let fit = fit_plant_to_trace(&trace, 22.0);
        assert!(
            fit.rmse_die_c < 0.8 && fit.rmse_case_c < 0.4,
            "fit RMSE too high: die={:.2}C case={:.2}C",
            fit.rmse_die_c,
            fit.rmse_case_c
        );
    }
}
