mod acoustic;
mod controller;
mod hw;
mod rgb;
mod sim;

use std::{
    fs::{self, File},
    io::Write,
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant, SystemTime},
};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};

use crate::{
    controller::{ControllerConfig, FanAction, ThermalController},
    hw::{CrosEc, HwmonReader},
    rgb::{NUM_LEDS, Rgb, RgbConfig, RgbController},
    sim::{PlantState, ThermalPlant, fit_plant_to_trace, load_trace_csv, render_ascii_plot, replay_trace, run_closed_loop},
};

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_signal(_sig: libc::c_int) {
    STOP.store(true, Ordering::SeqCst);
}

#[derive(Parser)]
#[command(
    name = "fw-thermal",
    about = "Power-aware acoustic fan controller & thermal simulator for Framework Desktop"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run the live fan controller daemon (restores EC auto control on exit).
    Daemon {
        #[arg(short, long)]
        config: Option<PathBuf>,
        /// Poll interval in milliseconds.
        #[arg(long, default_value_t = 200)]
        interval_ms: u64,
        /// Target a specific fan index (default: all fans / v0 fallback).
        #[arg(long)]
        fan_idx: Option<u8>,
        /// Optional JSON state snapshot path updated at 1 Hz for Flock UI telemetry.
        #[arg(long, default_value = "/run/fw-thermal/state.json")]
        state_file: PathBuf,
        /// Compute decisions and log them without writing to /dev/cros_ec.
        #[arg(long)]
        dry_run: bool,
    },
    /// Print current live hwmon thermal/power/fan sensors.
    Status,
    /// Manually set fan duty percentage via /dev/cros_ec (requires root).
    SetDuty {
        percent: u8,
        #[arg(long)]
        fan_idx: Option<u8>,
    },
    /// Hand fan control back to the EC's built-in automatic curve (requires root).
    Auto {
        #[arg(long)]
        fan_idx: Option<u8>,
    },
    /// Manually set the 8 ARGB fan LEDs via /dev/cros_ec (e.g. `rgb 00aaff` or `rgb off`).
    Rgb {
        /// Either `off`, 1 hex color (applied to all 8 LEDs), or up to 8 hex colors.
        colors: Vec<String>,
    },
    /// Sweep the thermal LED choreography (ice -> amber/red ember -> active rainbow -> ice).
    RgbDemo {
        /// Total sweep duration in seconds.
        #[arg(short, long, default_value_t = 16.0)]
        duration_s: f32,
        /// Print an ANSI truecolor terminal preview instead of writing to /dev/cros_ec.
        #[arg(long)]
        dry_run: bool,
    },
    /// Run built-in closed-loop thermal simulations and print ASCII curves.
    Sim {
        #[arg(short, long)]
        config: Option<PathBuf>,
        /// Optional fitted plant TOML from `fw-thermal fit --save-plant`.
        #[arg(long)]
        plant: Option<PathBuf>,
    },
    /// Record real-world thermal & power telemetry to CSV (no root required).
    Record {
        #[arg(short, long, default_value_t = 120)]
        duration_s: u64,
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long, default_value_t = 1000)]
        interval_ms: u64,
    },
    /// Fit the two-node physical RC thermal plant model to a recorded CSV trace.
    Fit {
        trace: PathBuf,
        #[arg(long, default_value_t = 23.0)]
        room_temp_c: f32,
        /// Optional path to write the fitted plant TOML for `fw-thermal sim --plant`.
        #[arg(long)]
        save_plant: Option<PathBuf>,
    },
    /// Replay the sans-IO controller offline over a recorded CSV trace.
    Replay {
        trace: PathBuf,
        #[arg(short, long)]
        config: Option<PathBuf>,
    },
    /// Learn the 40mm PSU fan's acoustic tonal signature via PipeWire mic (calibration).
    PsuLearn {
        /// Output TOML path for the learned acoustic signature.
        #[arg(short, long, default_value = "psu-sig.toml")]
        out: PathBuf,
        /// Optional PipeWire source node name/id (default: system default mic).
        #[arg(long)]
        target: Option<String>,
        /// Capture duration per phase (seconds).
        #[arg(long, default_value_t = 8.0)]
        capture_s: f32,
        /// Minimum frequency to search for PSU fan tones (Hz, above 120mm fan BPF).
        #[arg(long, default_value_t = 320.0)]
        min_hz: f32,
        /// Maximum frequency to search (Hz).
        #[arg(long, default_value_t = 6500.0)]
        max_hz: f32,
        /// One-shot diagnostic: print current top stationary tonal peaks without saving.
        #[arg(long)]
        snapshot: bool,
    },
    /// Watch microphone for PSU fan spin-up/down and log correlated thermal telemetry CSV.
    PsuWatch {
        /// Learned PSU signature TOML from `fw-thermal psu-learn` (optional; generic fallback if omitted).
        #[arg(long)]
        sig: Option<PathBuf>,
        /// Output CSV path for 1 Hz acoustic + thermal calibration trace.
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Optional PipeWire source node name/id (default: system default mic).
        #[arg(long)]
        target: Option<String>,
        /// Optional auto-stop duration in seconds (default: run until Ctrl-C).
        #[arg(short, long)]
        duration_s: Option<u64>,
        /// Optional fw-thermal daemon state JSON to log live duty_pct & psu_est_c.
        #[arg(long, default_value = "/run/fw-thermal/state.json")]
        state_file: PathBuf,
        #[arg(long, default_value_t = 320.0)]
        min_hz: f32,
        #[arg(long, default_value_t = 6500.0)]
        max_hz: f32,
        /// Override detection ON threshold (dB).
        #[arg(long)]
        on_db: Option<f32>,
        /// Override detection OFF threshold (dB).
        #[arg(long)]
        off_db: Option<f32>,
    },
    /// Fit virtual PSU thermal observer parameters from a `fw-thermal psu-watch` CSV log.
    PsuFit {
        csv: PathBuf,
    },
    /// Continuously record a rolling spectrogram ring buffer (default: last 180s, no raw audio).
    PsuRing {
        /// Output path for the rolling binary spectrogram snapshot.
        #[arg(short, long, default_value = "/tmp/psu-ring.bin")]
        out: PathBuf,
        /// Rolling window duration to keep in seconds.
        #[arg(short, long, default_value_t = 180)]
        window_s: usize,
        /// Optional PipeWire source node name/id (default: system default mic).
        #[arg(long)]
        target: Option<String>,
    },
    /// Inspect & render a captured `psu-ring` spectrogram and extract a calibrated PSU signature.
    PsuAnalyze {
        ring: PathBuf,
        /// Start of BEFORE (quiet) window in seconds ago from end of ring.
        #[arg(long, default_value_t = 120)]
        before_start_ago: usize,
        /// End of BEFORE (quiet) window in seconds ago from end of ring.
        #[arg(long, default_value_t = 60)]
        before_end_ago: usize,
        /// Start of AFTER (PSU on) window in seconds ago from end of ring.
        #[arg(long, default_value_t = 25)]
        after_start_ago: usize,
        /// End of AFTER (PSU on) window in seconds ago from end of ring.
        #[arg(long, default_value_t = 0)]
        after_end_ago: usize,
        #[arg(long, default_value_t = 320.0)]
        min_hz: f32,
        #[arg(long, default_value_t = 6500.0)]
        max_hz: f32,
        /// Optional PPM image path to render the two-panel spectrogram.
        #[arg(long)]
        render_ppm: Option<PathBuf>,
        /// Optional TOML path to save the extracted PSU signature.
        #[arg(long)]
        save_sig: Option<PathBuf>,
    },
}

fn write_state_snapshot(
    path: &std::path::Path,
    ts_ms: u64,
    sensors: &controller::Sensors,
    dec: &controller::Decision,
    rgb: &rgb::RgbFrame,
    fan_rpm: u32,
    led: Rgb,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let tmp = path.with_extension("json.tmp");
    let json = format!(
        "{{\"timestamp_ms\":{ts_ms},\"duty_pct\":{},\"target_duty_pct\":{:.2},\"fan_rpm\":{fan_rpm},\"power_watts\":{:.2},\"power_ema_w\":{:.2},\"power_duty_pct\":{:.2},\"psu_est_c\":{:.2},\"psu_floor_duty_pct\":{:.2},\"thermal_duty_pct\":{:.2},\"ambient_c\":{:.2},\"vrm_c\":{:.2},\"die_c\":{:.2},\"reason\":\"{}\",\"emergency\":{},\"rgb_r\":{},\"rgb_g\":{},\"rgb_b\":{},\"rgb_mode\":\"{}\",\"rgb_work\":{:.3},\"error_heat\":0.00,\"red_blend\":0.000}}\n",
        dec.applied_duty,
        dec.target_duty,
        sensors.power_watts,
        dec.power_ema_w,
        dec.power_duty,
        dec.psu_est_c,
        dec.psu_floor_duty,
        dec.thermal_duty,
        sensors.ambient_temp_c,
        sensors.vrm_temp_c,
        sensors.die_max_c(),
        dec.reason,
        dec.emergency,
        led.r,
        led.g,
        led.b,
        rgb.mode.as_str(),
        rgb.work,
    );
    fs::write(&tmp, json)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

fn parse_rgb_args(args: &[String]) -> Result<[Rgb; NUM_LEDS]> {
    if args.is_empty() {
        bail!("provide `off`, 1 hex color (e.g. `286e96`), or up to {NUM_LEDS} hex colors");
    }
    if args.len() == 1 && args[0].eq_ignore_ascii_case("off") {
        return Ok([Rgb::BLACK; NUM_LEDS]);
    }
    if args.len() == 1 {
        let c = Rgb::parse_hex(&args[0])
            .with_context(|| format!("invalid hex color `{}`", args[0]))?;
        return Ok([c; NUM_LEDS]);
    }
    let mut leds = [Rgb::BLACK; NUM_LEDS];
    for (i, s) in args.iter().take(NUM_LEDS).enumerate() {
        leds[i] = Rgb::parse_hex(s).with_context(|| format!("invalid hex color `{s}`"))?;
    }
    Ok(leds)
}

fn load_config(path: Option<&PathBuf>) -> Result<ControllerConfig> {
    match path {
        Some(p) => {
            let raw = fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
            Ok(toml::from_str(&raw)?)
        }
        None => Ok(ControllerConfig::default()),
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Status => {
            let mut hw = HwmonReader::discover();
            let s = hw.read()?;
            println!(
                "CPU: {:.1}°C | GPU: {:.1}°C | Ambient: {:.1}°C | VRM: {:.1}°C | Mem: {:.1}°C | Power: {:.1} W | Fan1: {} RPM",
                s.cpu_temp_c,
                s.gpu_temp_c,
                s.ambient_temp_c,
                s.vrm_temp_c,
                s.memory_temp_c,
                s.power_watts,
                s.fan_rpm
                    .map(|r| r.to_string())
                    .unwrap_or_else(|| "n/a".to_string())
            );
            Ok(())
        }
        Command::SetDuty { percent, fan_idx } => {
            let ec = CrosEc::open(fan_idx)?;
            ec.set_fan_duty(percent)?;
            println!("Set fan duty to {}%", percent.min(100));
            Ok(())
        }
        Command::Auto { fan_idx } => {
            let ec = CrosEc::open(fan_idx)?;
            ec.restore_auto()?;
            println!("Restored EC automatic fan control");
            Ok(())
        }
        Command::Rgb { colors } => {
            let leds = parse_rgb_args(&colors)?;
            let ec = CrosEc::open(None)?;
            ec.set_rgb_leds(0, &leds)?;
            Ok(())
        }
        Command::RgbDemo {
            duration_s,
            dry_run,
        } => {
            unsafe {
                libc::signal(libc::SIGINT, handle_signal as *const () as libc::sighandler_t);
                libc::signal(libc::SIGTERM, handle_signal as *const () as libc::sighandler_t);
            }
            let ec = if dry_run {
                None
            } else {
                Some(CrosEc::open(None)?)
            };
            let mut rgb_ctrl = RgbController::new(RgbConfig::default());
            let total_s = duration_s.max(2.0);
            let frame_dt = 1.0 / 30.0_f32;
            let frame_dur = Duration::from_millis(33);
            let steps = (total_s / frame_dt).ceil() as usize;

            for step in 0..=steps {
                if STOP.load(Ordering::SeqCst) {
                    break;
                }
                let u = step as f32 / steps.max(1) as f32;
                // 0..45%: ice -> ember -> rainbow; 45..62%: pure rainbow;
                // 62..82%: rainbow -> white-hot plasma; 82..100%: glide back down to ice
                let (work, superheat) = if u < 0.45 {
                    (u / 0.45, 0.0)
                } else if u < 0.62 {
                    (1.0, 0.0)
                } else if u < 0.82 {
                    (1.0, ((u - 0.62) / 0.14).clamp(0.0, 1.0))
                } else {
                    let cool = ((1.0 - u) / 0.18).clamp(0.0, 1.0);
                    (cool, (cool * 2.0 - 1.0).clamp(0.0, 1.0))
                };
                let frame = rgb_ctrl.step_direct(work, superheat, frame_dt);
                if let Some(ec) = &ec {
                    if frame.changed {
                        ec.set_rgb_leds(0, &frame.leds)?;
                    }
                    thread::sleep(frame_dur);
                } else if step % 15 == 0 || step == steps {
                    let mut strip = String::new();
                    for c in frame.leds {
                        strip.push_str(&format!("\x1b[48;2;{};{};{}m  \x1b[0m", c.r, c.g, c.b));
                    }
                    let rep = frame.representative_color();
                    println!(
                        "t={:4.1}s work={:3.0}% mode={:<7} peak=#{:02x}{:02x}{:02x} [{strip}]",
                        step as f32 * frame_dt,
                        work * 100.0,
                        frame.mode.as_str(),
                        rep.r,
                        rep.g,
                        rep.b
                    );
                }
            }
            Ok(())
        }
        Command::Daemon {
            config,
            interval_ms,
            fan_idx,
            state_file,
            dry_run,
        } => {
            unsafe {
                libc::signal(libc::SIGINT, handle_signal as *const () as libc::sighandler_t);
                libc::signal(libc::SIGTERM, handle_signal as *const () as libc::sighandler_t);
                // Allow Linux to coalesce our wakeups within 10ms to avoid extra idle C-state exits.
                libc::prctl(libc::PR_SET_TIMERSLACK, 10_000_000 as libc::c_ulong, 0, 0, 0);
            }
            let cfg = load_config(config.as_ref())?;
            let mut hw = HwmonReader::discover();
            let ec = if dry_run {
                None
            } else {
                Some(CrosEc::open(fan_idx)?)
            };

            let mut ctrl = ThermalController::new(cfg);
            let mut rgb_ctrl = RgbController::new(RgbConfig::default());
            let thermal_interval = Duration::from_millis(interval_ms.max(50));
            let anim_interval = Duration::from_millis(33);
            let mut prev_frame_mono = Instant::now();
            let mut prev_thermal_mono = Instant::now() - thermal_interval;
            let mut prev_wall = SystemTime::now();
            let mut last_state_write = Instant::now() - Duration::from_secs(5);
            let mut last_rpm: u32 = 0;
            let mut last_emergency = false;
            let mut last_sensors: Option<controller::Sensors> = None;
            let mut last_dec: Option<controller::Decision> = None;
            let mut tick: u64 = 0;

            eprintln!(
                "fw-thermal started (interval={}ms, dry_run={dry_run}, {:.0}W->{:.0}% .. {:.0}W->{:.0}%, tau={:.1}s, rgb=thermal-ice-ember-rainbow-plasma)",
                thermal_interval.as_millis(),
                ctrl.config().power_idle_w,
                ctrl.config().idle_duty_pct,
                ctrl.config().power_full_w,
                ctrl.config().power_full_duty_pct,
                ctrl.config().power_tau_s
            );

            while !STOP.load(Ordering::SeqCst) {
                let now_mono = Instant::now();
                let now_wall = SystemTime::now();
                let frame_dt = now_mono.duration_since(prev_frame_mono).as_secs_f32();
                let wall_dt = now_wall
                    .duration_since(prev_wall)
                    .map(|d| d.as_secs_f32())
                    .unwrap_or(frame_dt);
                prev_frame_mono = now_mono;
                prev_wall = now_wall;

                // On Linux, Instant (CLOCK_MONOTONIC) pauses during suspend while SystemTime
                // advances, so a divergence > 5s reliably detects wake from suspend.
                let resumed_sleep_s = if (wall_dt - frame_dt) > 5.0 {
                    Some((wall_dt - frame_dt).max(0.0))
                } else {
                    None
                };

                let thermal_due = tick == 0
                    || resumed_sleep_s.is_some()
                    || now_mono.duration_since(prev_thermal_mono) >= thermal_interval;

                if thermal_due {
                    let thermal_dt = now_mono
                        .duration_since(prev_thermal_mono)
                        .as_secs_f32()
                        .max(0.05);
                    prev_thermal_mono = now_mono;

                    let reading = if tick == 0 || resumed_sleep_s.is_some() {
                        hw.read()
                    } else {
                        hw.read_fast(tick)
                    };
                    tick = tick.wrapping_add(1);

                    match reading {
                        Ok(sensors) => {
                            if let Some(sleep_s) = resumed_sleep_s {
                                ctrl.on_resume(sleep_s, &sensors);
                                rgb_ctrl.on_resume(sleep_s);
                                eprintln!(
                                    "wake from suspend detected (slept {:.0}s, amb={:.1}°C): resyncing EC fan & ARGB",
                                    sleep_s, sensors.ambient_temp_c
                                );
                            }

                            let dec = ctrl.step(&sensors, thermal_dt);
                            match dec.action {
                                FanAction::SetDuty(pct) => {
                                    if let Some(ec) = &ec {
                                        if let Err(err) = ec.set_fan_duty(pct) {
                                            eprintln!("error setting fan duty {pct}%: {err:#}");
                                        }
                                    }
                                    let rpm =
                                        sensors.fan_rpm.or_else(|| hw.read_fan_rpm()).unwrap_or(0);
                                    last_rpm = rpm;
                                    eprintln!(
                                        "duty={pct:3}% ({:<16}) die={:.1}°C amb={:.1}°C psu~{:.1}°C (flr={:.0}%) pwr={:.1}W (ema={:.1}W) rpm={rpm}",
                                        dec.reason,
                                        sensors.die_max_c(),
                                        sensors.ambient_temp_c,
                                        dec.psu_est_c,
                                        dec.psu_floor_duty,
                                        sensors.power_watts,
                                        dec.power_ema_w
                                    );
                                }
                                FanAction::RestoreEcAuto => {
                                    if let Some(ec) = &ec {
                                        let _ = ec.restore_auto();
                                    }
                                    eprintln!(
                                        "FAILSAFE: restored EC auto control (die={:.1}°C)",
                                        sensors.die_max_c()
                                    );
                                }
                                FanAction::NoChange => {
                                    if dec.emergency != last_emergency {
                                        eprintln!(
                                            "duty={:3}% ({:<16}) die={:.1}°C amb={:.1}°C psu~{:.1}°C (flr={:.0}%) pwr={:.1}W (ema={:.1}W) rpm={last_rpm}",
                                            dec.applied_duty,
                                            dec.reason,
                                            sensors.die_max_c(),
                                            sensors.ambient_temp_c,
                                            dec.psu_est_c,
                                            dec.psu_floor_duty,
                                            sensors.power_watts,
                                            dec.power_ema_w
                                        );
                                    }
                                }
                            }
                            last_emergency = dec.emergency;

                            last_sensors = Some(sensors);
                            last_dec = Some(dec);
                        }
                        Err(err) => {
                            eprintln!("sensor read fault: {err:#}");
                            if matches!(ctrl.on_sensor_fault(), FanAction::RestoreEcAuto) {
                                if let Some(ec) = &ec {
                                    let _ = ec.restore_auto();
                                }
                            }
                        }
                    }
                }

                let mut next_sleep = thermal_interval;
                if let (Some(sensors), Some(dec)) = (last_sensors, last_dec) {
                    let rgb_frame = rgb_ctrl.step(
                        dec.power_ema_w,
                        ctrl.config().power_idle_w,
                        ctrl.config().power_full_w,
                        sensors.die_max_c(),
                        dec.emergency,
                        frame_dt.max(0.005),
                    );
                    if rgb_frame.changed {
                        if let Some(ec) = &ec {
                            if let Err(err) = ec.set_rgb_leds(0, &rgb_frame.leds) {
                                eprintln!("error setting ARGB LEDs: {err:#}");
                            }
                        }
                    }
                    if rgb_frame.animating {
                        next_sleep = anim_interval;
                    }

                    if !dry_run && last_state_write.elapsed() >= Duration::from_secs(1) {
                        last_state_write = Instant::now();
                        if let Some(r) = sensors.fan_rpm.or_else(|| hw.read_fan_rpm()) {
                            last_rpm = r;
                        }
                        let ts_ms = now_wall
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_millis() as u64)
                            .unwrap_or(0);
                        let rep = rgb_frame.representative_color();
                        let _ = write_state_snapshot(
                            &state_file,
                            ts_ms,
                            &sensors,
                            &dec,
                            &rgb_frame,
                            last_rpm,
                            rep,
                        );
                    }
                }

                thread::sleep(next_sleep);
            }

            if let Some(ec) = &ec {
                let _ = ec.restore_auto();
                eprintln!("fw-thermal exiting: restored EC automatic fan control");
            }
            Ok(())
        }
        Command::Sim { config, plant } => {
            let cfg = load_config(config.as_ref())?;
            let plant_model = match plant {
                Some(p) => toml::from_str(&fs::read_to_string(&p)?)?,
                None => ThermalPlant::default(),
            };

            let idle_start = PlantState {
                t_die: 48.0,
                t_case: 36.0,
            };

            // 1) Idle thermal soak: Stock 0-RPM vs fw-thermal
            let s_stock = run_closed_loop(
                "1a) Idle Soak (15m @ 27W) — Stock 0-RPM EC",
                plant_model,
                cfg.clone(),
                900,
                idle_start,
                |_| 27.0,
                true,
            );
            let s_ours = run_closed_loop(
                "1b) Idle Soak (15m @ 27W) — fw-thermal",
                plant_model,
                cfg.clone(),
                900,
                idle_start,
                |_| 27.0,
                false,
            );

            // 2) Bursty desktop usage (2s spikes to 105W every 30s)
            let s_burst = run_closed_loop(
                "2) Bursty Desktop (2s 105W spikes every 30s) — fw-thermal",
                plant_model,
                cfg.clone(),
                240,
                plant_model.equilibrium(25.0, cfg.idle_duty_pct),
                |t| if t % 30 < 2 { 105.0 } else { 25.0 },
                false,
            );

            // 3) Sustained 115W build / LLM load (3m) + 3m cooldown flush
            let s_load = run_closed_loop(
                "3) Sustained Load (3m @ 115W + 3m cooldown) — fw-thermal",
                plant_model,
                cfg,
                360,
                plant_model.equilibrium(25.0, 18.0),
                |t| if (20..200).contains(&t) { 115.0 } else { 25.0 },
                false,
            );

            for s in [&s_stock, &s_ours, &s_burst, &s_load] {
                print!("{}", render_ascii_plot(s, 72, 12));
            }
            Ok(())
        }
        Command::Record {
            duration_s,
            out,
            interval_ms,
        } => {
            let mut hw = HwmonReader::discover();
            let mut f = File::create(&out).with_context(|| format!("creating {}", out.display()))?;
            writeln!(f, "t_s,power_w,cpu_c,gpu_c,ambient_c,vrm_c,mem_c,fan1_rpm")?;
            let start = Instant::now();
            let interval = Duration::from_millis(interval_ms.max(100));
            let total = Duration::from_secs(duration_s);

            while start.elapsed() <= total {
                let t = start.elapsed().as_secs_f32();
                let s = hw.read()?;
                writeln!(
                    f,
                    "{t:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{}",
                    s.power_watts,
                    s.cpu_temp_c,
                    s.gpu_temp_c,
                    s.ambient_temp_c,
                    s.vrm_temp_c,
                    s.memory_temp_c,
                    s.fan_rpm.unwrap_or(0)
                )?;
                f.flush()?;
                thread::sleep(interval);
            }
            println!("Recorded telemetry to {}", out.display());
            Ok(())
        }
        Command::Fit {
            trace,
            room_temp_c,
            save_plant,
        } => {
            let samples = load_trace_csv(&trace)?;
            let res = fit_plant_to_trace(&samples, room_temp_c);
            println!("Fitted two-node thermal plant to {} ({} samples):", trace.display(), samples.len());
            println!("  RMSE die:     {:.2} °C", res.rmse_die_c);
            println!("  RMSE ambient: {:.2} °C", res.rmse_case_c);
            println!("  c_die:        {:.1} J/K", res.plant.c_die);
            println!("  g_die_case:   {:.2} W/K", res.plant.g_die_case);
            println!("  c_case:       {:.1} J/K", res.plant.c_case);
            println!("  g_passive:    {:.2} W/K", res.plant.g_passive);
            println!("  g_fan_max:    {:.2} W/K", res.plant.g_fan_max);
            if let Some(p) = save_plant {
                fs::write(&p, toml::to_string_pretty(&res.plant)?)?;
                println!("Saved plant model to {}", p.display());
            }
            Ok(())
        }
        Command::Replay { trace, config } => {
            let cfg = load_config(config.as_ref())?;
            let samples = load_trace_csv(&trace)?;
            let summary = replay_trace(&samples, cfg);
            print!("{}", render_ascii_plot(&summary, 72, 12));
            Ok(())
        }
        Command::PsuLearn {
            out,
            target,
            capture_s,
            min_hz,
            max_hz,
            snapshot,
        } => {
            unsafe {
                libc::signal(libc::SIGINT, handle_signal as *const () as libc::sighandler_t);
                libc::signal(libc::SIGTERM, handle_signal as *const () as libc::sighandler_t);
            }
            acoustic::run_psu_learn(
                &out,
                target.as_deref(),
                capture_s,
                min_hz,
                max_hz,
                snapshot,
                &STOP,
            )
        }
        Command::PsuWatch {
            sig,
            out,
            target,
            duration_s,
            state_file,
            min_hz,
            max_hz,
            on_db,
            off_db,
        } => {
            unsafe {
                libc::signal(libc::SIGINT, handle_signal as *const () as libc::sighandler_t);
                libc::signal(libc::SIGTERM, handle_signal as *const () as libc::sighandler_t);
            }
            acoustic::run_psu_watch(
                sig.as_deref(),
                out.as_deref(),
                target.as_deref(),
                duration_s,
                &state_file,
                min_hz,
                max_hz,
                on_db,
                off_db,
                &STOP,
            )
        }
        Command::PsuFit { csv } => acoustic::run_psu_fit(&csv),
        Command::PsuRing {
            out,
            window_s,
            target,
        } => {
            unsafe {
                libc::signal(libc::SIGINT, handle_signal as *const () as libc::sighandler_t);
                libc::signal(libc::SIGTERM, handle_signal as *const () as libc::sighandler_t);
            }
            acoustic::run_psu_ring(&out, window_s, target.as_deref(), &STOP)
        }
        Command::PsuAnalyze {
            ring,
            before_start_ago,
            before_end_ago,
            after_start_ago,
            after_end_ago,
            min_hz,
            max_hz,
            render_ppm,
            save_sig,
        } => acoustic::run_psu_analyze(
            &ring,
            before_start_ago,
            before_end_ago,
            after_start_ago,
            after_end_ago,
            min_hz,
            max_hz,
            render_ppm.as_deref(),
            save_sig.as_deref(),
        ),
    }
}
