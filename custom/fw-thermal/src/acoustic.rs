use std::{
    collections::VecDeque,
    f32::consts::PI,
    fs::{self, File},
    io::{BufRead, BufReader, Read, Write},
    path::Path,
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::hw::HwmonReader;

pub const SAMPLE_RATE: u32 = 16_000;
pub const FFT_SIZE: usize = 4096;
pub const HOP_SIZE: usize = 2048; // 50% overlap = 128 ms per frame
pub const NUM_BINS: usize = FFT_SIZE / 2 + 1;
pub const BIN_HZ: f32 = SAMPLE_RATE as f32 / FFT_SIZE as f32; // 3.90625 Hz

/// Learned acoustic fingerprint of the 40mm FlexATX PSU fan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PsuSignature {
    pub sample_rate: u32,
    pub fft_size: usize,
    pub min_hz: f32,
    pub max_hz: f32,
    pub on_threshold_db: f32,
    pub off_threshold_db: f32,
    pub learned_score_db: f32,
    pub peaks: Vec<SignaturePeak>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignaturePeak {
    pub freq_hz: f32,
    pub tolerance_hz: f32,
    pub baseline_prom_db: f32,
    pub active_prom_db: f32,
    pub delta_db: f32,
    pub weight: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct AcousticReading {
    pub score_db: f32,
    pub peak_freq_hz: f32,
    pub rms_dbfs: f32,
    pub psu_on: bool,
    pub changed: bool,
}

/// Iterative radix-2 Cooley-Tukey FFT (in-place).
pub fn fft_in_place(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n.is_power_of_two());

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Butterfly stages
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = -2.0 * PI / len as f32;
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        let mut i = 0;
        while i < n {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
            i += len;
        }
        len <<= 1;
    }
}

pub fn hann_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / (n - 1) as f32).cos()))
        .collect()
}

/// Computes single-sided power spectrum in dB (length `FFT_SIZE / 2 + 1`).
pub fn frame_spectrum_db(samples: &[f32], window: &[f32]) -> (Vec<f32>, f32) {
    let n = window.len();
    debug_assert_eq!(samples.len(), n);
    let mut re = vec![0.0f32; n];
    let mut im = vec![0.0f32; n];
    let mut sum_sq = 0.0f32;
    for i in 0..n {
        let s = samples[i];
        sum_sq += s * s;
        re[i] = s * window[i];
    }
    let rms = (sum_sq / n as f32).sqrt();
    let rms_dbfs = 20.0 * (rms + 1e-9).log10();

    fft_in_place(&mut re, &mut im);

    let scale = 2.0 / (n as f32 * 0.5); // compensate FFT length + Hann coherent gain
    let mut out = Vec::with_capacity(n / 2 + 1);
    for k in 0..=n / 2 {
        let mag = (re[k] * re[k] + im[k] * im[k]).sqrt() * scale;
        out.push(20.0 * (mag + 1e-9).log10());
    }
    (out, rms_dbfs)
}

/// Computes tonal prominence (peak dB above local surrounding median floor) for every bin.
/// Broadband room noise and overall mic gain cancel out, leaving narrowband fan tones.
pub fn tonal_prominence_db(spec_db: &[f32]) -> Vec<f32> {
    let n = spec_db.len();
    let mut prom = vec![0.0f32; n];
    let mut nbrs = Vec::with_capacity(26);
    const GUARD: usize = 4; // +/- 15.6 Hz around peak excluded from floor
    const OUTER: usize = 16; // +/- 62.5 Hz local neighborhood

    for k in 0..n {
        nbrs.clear();
        let lo_start = k.saturating_sub(OUTER);
        let lo_end = k.saturating_sub(GUARD);
        for &v in &spec_db[lo_start..lo_end] {
            nbrs.push(v);
        }
        let hi_start = (k + GUARD + 1).min(n);
        let hi_end = (k + OUTER + 1).min(n);
        for &v in &spec_db[hi_start..hi_end] {
            nbrs.push(v);
        }
        if nbrs.is_empty() {
            continue;
        }
        let floor = quantile_inplace(&mut nbrs, 0.50);
        prom[k] = (spec_db[k] - floor).max(0.0);
    }
    prom
}

fn quantile_inplace(vals: &mut [f32], q: f32) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = ((vals.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    vals[idx]
}

/// Sliding-window stationary tonal prominence estimator.
/// Taking the 25th percentile over ~5s rejects transient speech, typing, and clicks
/// while preserving continuous fan harmonics.
pub struct StationaryDetector {
    window_frames: usize,
    frames: VecDeque<Vec<f32>>,
    signature: Option<PsuSignature>,
    min_bin: usize,
    max_bin: usize,
    on_threshold_db: f32,
    off_threshold_db: f32,
    sustain_on_frames: usize,
    sustain_off_frames: usize,
    psu_on: bool,
    pending_frames: usize,
}

impl StationaryDetector {
    pub fn new(
        signature: Option<PsuSignature>,
        window_s: f32,
        sustain_s: f32,
        min_hz: f32,
        max_hz: f32,
        on_override: Option<f32>,
        off_override: Option<f32>,
    ) -> Self {
        let frame_dt = HOP_SIZE as f32 / SAMPLE_RATE as f32;
        let window_frames = ((window_s / frame_dt).round() as usize).clamp(8, 120);
        let sustain_on_frames = ((sustain_s / frame_dt).round() as usize).max(3);
        let sustain_off_frames = (((sustain_s * 2.0) / frame_dt).round() as usize).max(6);
        let (on_thr, off_thr) = match &signature {
            Some(sig) => (
                on_override.unwrap_or(sig.on_threshold_db),
                off_override.unwrap_or(sig.off_threshold_db),
            ),
            None => (
                on_override.unwrap_or(7.5),
                off_override.unwrap_or(4.5),
            ),
        };
        let min_bin = ((min_hz / BIN_HZ).ceil() as usize).clamp(1, NUM_BINS - 1);
        let max_bin = ((max_hz / BIN_HZ).floor() as usize).clamp(min_bin, NUM_BINS - 1);
        Self {
            window_frames,
            frames: VecDeque::with_capacity(window_frames + 1),
            signature,
            min_bin,
            max_bin,
            on_threshold_db: on_thr,
            off_threshold_db: off_thr,
            sustain_on_frames,
            sustain_off_frames,
            psu_on: false,
            pending_frames: 0,
        }
    }

    pub fn push_prominence(&mut self, prom: Vec<f32>, rms_dbfs: f32) -> AcousticReading {
        if self.frames.len() >= self.window_frames {
            self.frames.pop_front();
        }
        self.frames.push_back(prom);

        // Asymmetric quantiles: q25 prevents transient false-ONs; q60 prevents brief speech
        // bursts from falsely dropping an active PSU-ON state.
        let (score_on, peak_on) = self.score_quantile(0.25);
        let (score_off, peak_off) = self.score_quantile(0.60);
        let (score_db, peak_freq_hz) = if self.psu_on {
            (score_off, peak_off)
        } else {
            (score_on, peak_on)
        };

        let (want_toggle, needed_frames) = if self.psu_on {
            (score_off <= self.off_threshold_db, self.sustain_off_frames)
        } else {
            (score_on >= self.on_threshold_db, self.sustain_on_frames)
        };

        let mut changed = false;
        if want_toggle {
            self.pending_frames += 1;
            if self.pending_frames >= needed_frames {
                self.psu_on = !self.psu_on;
                self.pending_frames = 0;
                changed = true;
            }
        } else {
            self.pending_frames = 0;
        }

        AcousticReading {
            score_db,
            peak_freq_hz,
            rms_dbfs,
            psu_on: self.psu_on,
            changed,
        }
    }

    fn bin_quantile(&self, bin: usize, q: f32) -> f32 {
        let mut buf: Vec<f32> = self.frames.iter().map(|f| f[bin]).collect();
        quantile_inplace(&mut buf, q)
    }

    fn score_quantile(&self, q: f32) -> (f32, f32) {
        if self.frames.is_empty() {
            return (0.0, 0.0);
        }

        if let Some(sig) = &self.signature
            && !sig.peaks.is_empty()
        {
            let mut weighted_sum = 0.0f32;
            let mut weight_total = 0.0f32;
            let mut best_freq = sig.peaks[0].freq_hz;
            let mut best_excess = -1.0f32;

            for pk in &sig.peaks {
                let center = (pk.freq_hz / BIN_HZ).round() as usize;
                let tol = (pk.tolerance_hz / BIN_HZ).ceil() as usize;
                let lo = center.saturating_sub(tol).max(1);
                let hi = (center + tol).min(NUM_BINS - 1);
                let mut peak_val = 0.0f32;
                let mut peak_bin = center.clamp(lo, hi);
                for b in lo..=hi {
                    let v = self.bin_quantile(b, q);
                    if v > peak_val {
                        peak_val = v;
                        peak_bin = b;
                    }
                }
                let excess = (peak_val - pk.baseline_prom_db).max(0.0);
                weighted_sum += excess * pk.weight;
                weight_total += pk.weight;
                if excess > best_excess {
                    best_excess = excess;
                    best_freq = peak_bin as f32 * BIN_HZ;
                }
            }
            let score = if weight_total > 0.0 {
                weighted_sum / weight_total
            } else {
                0.0
            };
            return (score, best_freq);
        }

        // Generic mode (no signature): find strongest stationary narrowband tone in [min_hz..max_hz].
        let mut best_val = 0.0f32;
        let mut best_bin = self.min_bin;
        for b in self.min_bin..=self.max_bin {
            let v = self.bin_quantile(b, q);
            if v > best_val {
                best_val = v;
                best_bin = b;
            }
        }
        (best_val, best_bin as f32 * BIN_HZ)
    }
}

/// Extracts stationary tonal signature peaks comparing PSU-ON vs PSU-OFF prominence spectra,
/// skipping bins whose +/-tolerance neighborhood already contains a static background tone.
pub fn build_signature(
    baseline_prom: &[f32],
    active_prom: &[f32],
    min_hz: f32,
    max_hz: f32,
) -> PsuSignature {
    let min_bin = ((min_hz / BIN_HZ).ceil() as usize).clamp(1, NUM_BINS - 1);
    let max_bin = ((max_hz / BIN_HZ).floor() as usize).clamp(min_bin, NUM_BINS - 1);
    let tol_hz = 16.0f32;
    let tol_bins = (tol_hz / BIN_HZ).ceil() as usize;

    let mut deltas: Vec<(usize, f32, f32)> = (min_bin..=max_bin)
        .filter_map(|b| {
            let lo = b.saturating_sub(tol_bins).max(1);
            let hi = (b + tol_bins).min(NUM_BINS - 1);
            let base_nbr_max = baseline_prom[lo..=hi]
                .iter()
                .copied()
                .fold(0.0f32, f32::max);
            // Ignore bins adjacent to permanent room/USB comb lines so +/-tolerance stays clean.
            if base_nbr_max > 4.5 {
                return None;
            }
            let d = (active_prom[b] - base_nbr_max).max(0.0);
            (d >= 3.0).then_some((b, d, base_nbr_max))
        })
        .collect();
    deltas.sort_by(|a, b| b.1.total_cmp(&a.1));

    // Greedy non-maximum suppression (minimum 35 Hz spacing between peaks, up to 6 peaks)
    let min_sep_bins = (35.0 / BIN_HZ).ceil() as usize;
    let mut chosen: Vec<(usize, f32, f32)> = Vec::new();
    for (bin, delta, base_max) in deltas {
        if chosen
            .iter()
            .all(|&(b, _, _)| b.abs_diff(bin) >= min_sep_bins)
        {
            chosen.push((bin, delta, base_max));
            if chosen.len() >= 6 {
                break;
            }
        }
    }

    let delta_sum: f32 = chosen.iter().map(|&(_, d, _)| d).sum::<f32>().max(1e-3);
    let peaks: Vec<SignaturePeak> = chosen
        .iter()
        .map(|&(bin, delta, base_max)| SignaturePeak {
            freq_hz: bin as f32 * BIN_HZ,
            tolerance_hz: tol_hz,
            baseline_prom_db: base_max,
            active_prom_db: active_prom[bin],
            delta_db: delta,
            weight: delta / delta_sum,
        })
        .collect();

    let learned_score_db: f32 = peaks.iter().map(|p| p.delta_db * p.weight).sum();
    let on_threshold_db = (learned_score_db * 0.50).clamp(3.0, 10.0);
    let off_threshold_db = (learned_score_db * 0.25)
        .clamp(1.5, 5.0)
        .min(on_threshold_db * 0.65);

    PsuSignature {
        sample_rate: SAMPLE_RATE,
        fft_size: FFT_SIZE,
        min_hz,
        max_hz,
        on_threshold_db,
        off_threshold_db,
        learned_score_db,
        peaks,
    }
}

/// PipeWire raw PCM microphone reader via `pw-record`.
pub struct MicStream {
    child: Child,
    stdout: std::process::ChildStdout,
    ring: Vec<f32>,
    filled: usize,
    window: Vec<f32>,
}

impl MicStream {
    pub fn open(target: Option<&str>) -> Result<Self> {
        let mut cmd = Command::new("pw-record");
        cmd.args([
            "--raw",
            "--rate",
            &SAMPLE_RATE.to_string(),
            "--channels",
            "1",
            "--format",
            "f32",
        ]);
        if let Some(t) = target {
            cmd.args(["--target", t]);
        }
        cmd.arg("-");
        cmd.stdout(Stdio::piped()).stderr(Stdio::inherit());

        let mut child = cmd
            .spawn()
            .context("spawning `pw-record` (is PipeWire running in this user session?)")?;
        let stdout = child
            .stdout
            .take()
            .context("pw-record stdout unavailable")?;

        Ok(Self {
            child,
            stdout,
            ring: vec![0.0f32; FFT_SIZE],
            filled: 0,
            window: hann_window(FFT_SIZE),
        })
    }

    /// Reads the next overlapping 4096-sample frame (2048 new samples = 128 ms) and returns
    /// `(tonal_prominence_db, spectrum_db, rms_dbfs)`.
    pub fn next_frame(&mut self) -> Result<(Vec<f32>, Vec<f32>, f32)> {
        let need = if self.filled < FFT_SIZE {
            FFT_SIZE - self.filled
        } else {
            self.ring.copy_within(HOP_SIZE..FFT_SIZE, 0);
            self.filled = FFT_SIZE - HOP_SIZE;
            HOP_SIZE
        };

        let mut byte_buf = vec![0u8; need * 4];
        self.stdout
            .read_exact(&mut byte_buf)
            .context("reading PCM from pw-record")?;
        for (i, chunk) in byte_buf.chunks_exact(4).enumerate() {
            self.ring[self.filled + i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        self.filled += need;

        let (spec_db, rms_dbfs) = frame_spectrum_db(&self.ring, &self.window);
        let prom = tonal_prominence_db(&spec_db);
        Ok((prom, spec_db, rms_dbfs))
    }
}

impl Drop for MicStream {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Captures `duration_s` seconds of audio and returns the per-bin 25th-percentile stationary
/// tonal prominence spectrum + average RMS level.
fn capture_stationary_prominence(
    target: Option<&str>,
    duration_s: f32,
    stop: &'static AtomicBool,
) -> Result<(Vec<f32>, f32)> {
    let mut mic = MicStream::open(target)?;
    let frame_dt = HOP_SIZE as f32 / SAMPLE_RATE as f32;
    let total_frames = ((duration_s / frame_dt).ceil() as usize).max(12);
    let mut all_proms: Vec<Vec<f32>> = Vec::with_capacity(total_frames);
    let mut rms_sum = 0.0f32;

    for i in 0..total_frames {
        if stop.load(Ordering::SeqCst) {
            break;
        }
        let (prom, _, rms) = mic.next_frame()?;
        rms_sum += rms;
        all_proms.push(prom);
        if (i + 1) % 8 == 0 || i + 1 == total_frames {
            let pct = ((i + 1) as f32 / total_frames as f32 * 100.0).min(100.0);
            eprint!("\r  capturing... {pct:3.0}% (rms={rms:5.1} dBFS)   ");
            let _ = std::io::stderr().flush();
        }
    }
    eprintln!();
    if all_proms.is_empty() {
        bail!("no audio frames captured");
    }

    let mut stationary = vec![0.0f32; NUM_BINS];
    let mut scratch = Vec::with_capacity(all_proms.len());
    for b in 0..NUM_BINS {
        scratch.clear();
        for f in &all_proms {
            scratch.push(f[b]);
        }
        stationary[b] = quantile_inplace(&mut scratch, 0.25);
    }
    Ok((stationary, rms_sum / all_proms.len() as f32))
}

fn wait_for_enter(prompt: &str) -> Result<()> {
    print!("{prompt}");
    std::io::stdout().flush()?;
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    Ok(())
}

/// Interactive two-phase acoustic calibration (`fw-thermal psu-learn`).
pub fn run_psu_learn(
    out_path: &Path,
    target: Option<&str>,
    capture_s: f32,
    min_hz: f32,
    max_hz: f32,
    snapshot_only: bool,
    stop: &'static AtomicBool,
) -> Result<()> {
    if snapshot_only {
        println!("Capturing {capture_s:.1}s stationary tonal spectrum ({min_hz:.0}..{max_hz:.0} Hz)...");
        let (prom, rms) = capture_stationary_prominence(target, capture_s, stop)?;
        let min_bin = ((min_hz / BIN_HZ).ceil() as usize).clamp(1, NUM_BINS - 1);
        let max_bin = ((max_hz / BIN_HZ).floor() as usize).clamp(min_bin, NUM_BINS - 1);
        let mut peaks: Vec<(usize, f32)> = (min_bin..=max_bin).map(|b| (b, prom[b])).collect();
        peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
        println!("Top stationary tonal peaks (avg RMS = {rms:.1} dBFS):");
        let mut shown: Vec<usize> = Vec::new();
        for (b, p) in peaks {
            if p < 2.0 {
                break;
            }
            if shown.iter().all(|&sb| sb.abs_diff(b) >= 6) {
                println!("  {:7.1} Hz : +{p:5.1} dB above local floor", b as f32 * BIN_HZ);
                shown.push(b);
                if shown.len() >= 12 {
                    break;
                }
            }
        }
        return Ok(());
    }

    println!("=== PSU Acoustic Signature Calibration ===");
    println!("This records two short mic samples via PipeWire (nothing is saved as audio,");
    println!("only the frequency peaks in TOML) to isolate the 40mm PSU fan harmonics.\n");

    wait_for_enter("Step 1/2: Make sure the PSU fan is OFF, then press Enter...")?;
    let (base_prom, base_rms) = capture_stationary_prominence(target, capture_s, stop)?;
    if stop.load(Ordering::SeqCst) {
        bail!("aborted");
    }
    println!("  Baseline captured (avg RMS {base_rms:.1} dBFS).\n");

    wait_for_enter("Step 2/2: When the PSU fan is ON (spinning), press Enter...")?;
    let (act_prom, act_rms) = capture_stationary_prominence(target, capture_s, stop)?;
    if stop.load(Ordering::SeqCst) {
        bail!("aborted");
    }
    println!("  Active sample captured (avg RMS {act_rms:.1} dBFS).\n");

    let sig = build_signature(&base_prom, &act_prom, min_hz, max_hz);
    if sig.peaks.is_empty() {
        println!("WARNING: No tonal peaks stood out >= +2.0 dB above baseline in {min_hz:.0}..{max_hz:.0} Hz.");
        println!("Tips: move the mic closer to the rear PSU exhaust, disable mic noise-suppression,");
        println!("or run `fw-thermal psu-learn --snapshot` while the PSU fan is on to inspect the spectrum.");
        return Ok(());
    }

    println!(
        "Learned {} PSU tonal peak(s) — composite SNR = +{:.1} dB (ON >= {:.1} dB, OFF <= {:.1} dB):",
        sig.peaks.len(),
        sig.learned_score_db,
        sig.on_threshold_db,
        sig.off_threshold_db,
    );
    for pk in &sig.peaks {
        println!(
            "  {:7.1} Hz (±{:.0} Hz) : base={:4.1} dB -> active={:4.1} dB (delta=+{:4.1} dB, w={:.2})",
            pk.freq_hz,
            pk.tolerance_hz,
            pk.baseline_prom_db,
            pk.active_prom_db,
            pk.delta_db,
            pk.weight
        );
    }

    fs::write(out_path, toml::to_string_pretty(&sig)?)
        .with_context(|| format!("writing {}", out_path.display()))?;
    println!("\nSaved PSU signature to {}", out_path.display());
    println!(
        "Next: run `fw-thermal psu-watch --sig {} --out psu-cal.csv`",
        out_path.display()
    );
    Ok(())
}

struct DaemonStateLite {
    duty_pct: u8,
    psu_est_c: f32,
}

fn extract_json_num(raw: &str, key: &str) -> Option<f32> {
    let needle = format!("\"{key}\":");
    let start = raw.find(&needle)? + needle.len();
    let rest = raw[start..].trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-')
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

fn read_daemon_state(path: &Path) -> Option<DaemonStateLite> {
    let raw = fs::read_to_string(path).ok()?;
    Some(DaemonStateLite {
        duty_pct: extract_json_num(&raw, "duty_pct")?.round().clamp(0.0, 100.0) as u8,
        psu_est_c: extract_json_num(&raw, "psu_est_c")?,
    })
}

/// Unattended PSU-fan detector + thermal logger (`fw-thermal psu-watch`).
#[allow(clippy::too_many_arguments)]
pub fn run_psu_watch(
    sig_path: Option<&Path>,
    out_csv: Option<&Path>,
    target: Option<&str>,
    duration_s: Option<u64>,
    state_file: &Path,
    min_hz: f32,
    max_hz: f32,
    on_db: Option<f32>,
    off_db: Option<f32>,
    stop: &'static AtomicBool,
) -> Result<()> {
    let sig = match sig_path {
        Some(p) => {
            let raw = fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
            let s: PsuSignature = toml::from_str(&raw)?;
            println!(
                "Loaded PSU signature from {} ({} peaks, ON>={:.1} dB, OFF<={:.1} dB)",
                p.display(),
                s.peaks.len(),
                on_db.unwrap_or(s.on_threshold_db),
                off_db.unwrap_or(s.off_threshold_db),
            );
            Some(s)
        }
        None => {
            println!(
                "No signature provided — running generic stationary high-freq detector ({min_hz:.0}..{max_hz:.0} Hz)"
            );
            None
        }
    };

    let mut detector = StationaryDetector::new(sig, 5.0, 3.0, min_hz, max_hz, on_db, off_db);
    let mut hw = HwmonReader::discover();
    let mut mic = MicStream::open(target)?;

    let mut csv = match out_csv {
        Some(p) => {
            let mut f = File::create(p).with_context(|| format!("creating {}", p.display()))?;
            writeln!(
                f,
                "t_s,psu_on,score_db,peak_hz,rms_dbfs,power_w,cpu_c,gpu_c,ambient_c,vrm_c,mem_c,fan1_rpm,duty_pct,psu_est_c"
            )?;
            println!("Logging 1 Hz telemetry + PSU acoustic state to {}", p.display());
            Some(f)
        }
        None => None,
    };

    println!("Listening via PipeWire (Ctrl-C to stop)...");
    let start = Instant::now();
    let mut last_log = Instant::now() - Duration::from_secs(2);
    let mut last_status = Instant::now();
    let mut on_events = 0u32;
    let mut off_events = 0u32;

    while !stop.load(Ordering::SeqCst) {
        if let Some(limit) = duration_s
            && start.elapsed().as_secs() >= limit
        {
            break;
        }

        let (prom, _, rms) = match mic.next_frame() {
            Ok(v) => v,
            Err(err) => {
                if stop.load(Ordering::SeqCst) {
                    break;
                }
                return Err(err);
            }
        };
        let reading = detector.push_prominence(prom, rms);

        let need_log = reading.changed || last_log.elapsed() >= Duration::from_secs(1);
        if !need_log {
            continue;
        }
        last_log = Instant::now();
        let t_s = start.elapsed().as_secs_f32();
        let s = hw.read()?;
        let daemon = read_daemon_state(state_file);
        let duty_pct = daemon.as_ref().map(|d| d.duty_pct).unwrap_or(0);
        let psu_est_c = daemon.as_ref().map(|d| d.psu_est_c).unwrap_or(0.0);

        if let Some(f) = csv.as_mut() {
            writeln!(
                f,
                "{t_s:.2},{},{:.2},{:.1},{:.1},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{},{},{:.2}",
                u8::from(reading.psu_on),
                reading.score_db,
                reading.peak_freq_hz,
                reading.rms_dbfs,
                s.power_watts,
                s.cpu_temp_c,
                s.gpu_temp_c,
                s.ambient_temp_c,
                s.vrm_temp_c,
                s.memory_temp_c,
                s.fan_rpm.unwrap_or(0),
                duty_pct,
                psu_est_c,
            )?;
            f.flush()?;
        }

        if reading.changed {
            if reading.psu_on {
                on_events += 1;
            } else {
                off_events += 1;
            }
            let tag = if reading.psu_on { "PSU FAN ON " } else { "PSU FAN OFF" };
            println!(
                "\r[{:6.0}s] {tag} (score={:+5.1} dB @ {:.0} Hz) | amb={:.1}°C vrm={:.1}°C pwr={:.1}W rpm={} duty={}% psu_est={:.1}°C",
                t_s,
                reading.score_db,
                reading.peak_freq_hz,
                s.ambient_temp_c,
                s.vrm_temp_c,
                s.power_watts,
                s.fan_rpm.unwrap_or(0),
                duty_pct,
                psu_est_c,
            );
        } else if last_status.elapsed() >= Duration::from_secs(2) {
            last_status = Instant::now();
            let state = if reading.psu_on { "ON " } else { "off" };
            eprint!(
                "\r  t={:5.0}s | psu={state} score={:+5.1} dB ({:4.0} Hz) | amb={:.1}°C pwr={:5.1}W rpm={:4} psu_est={:.1}°C   ",
                t_s,
                reading.score_db,
                reading.peak_freq_hz,
                s.ambient_temp_c,
                s.power_watts,
                s.fan_rpm.unwrap_or(0),
                psu_est_c,
            );
            let _ = std::io::stderr().flush();
        }
    }

    eprintln!();
    println!(
        "Stopped after {:.0}s ({on_events} ON, {off_events} OFF transitions).",
        start.elapsed().as_secs_f32()
    );
    if let Some(p) = out_csv {
        println!("Fit the virtual PSU observer with: `fw-thermal psu-fit {}`", p.display());
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct PsuCalRow {
    pub t_s: f32,
    pub psu_on: bool,
    pub score_db: f32,
    pub power_w: f32,
    pub ambient_c: f32,
    pub vrm_c: f32,
    pub fan1_rpm: u32,
    pub duty_pct: f32,
}

pub fn load_psu_cal_csv(path: &Path) -> Result<Vec<PsuCalRow>> {
    let f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut rows = Vec::new();
    for (idx, line) in BufReader::new(f).lines().enumerate() {
        let line = line?;
        if idx == 0 || line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() < 13 {
            continue;
        }
        let rpm: u32 = cols[11].parse().unwrap_or(0);
        let duty_raw: f32 = cols[12].parse().unwrap_or(0.0);
        // Fallback duty estimate from RPM (~24.5 RPM/%) if daemon state wasn't available.
        let duty_pct = if duty_raw > 0.0 {
            duty_raw
        } else {
            (rpm as f32 / 24.5).clamp(0.0, 100.0)
        };
        rows.push(PsuCalRow {
            t_s: cols[0].parse()?,
            psu_on: cols[1].trim() == "1",
            score_db: cols[2].parse().unwrap_or(0.0),
            power_w: cols[5].parse()?,
            ambient_c: cols[8].parse()?,
            vrm_c: cols[9].parse()?,
            fan1_rpm: rpm,
            duty_pct,
        });
    }
    if rows.len() < 10 {
        bail!("CSV {} has too few rows ({})", path.display(), rows.len());
    }
    Ok(rows)
}

#[derive(Debug, Clone, Copy)]
pub struct FittedPsuObserver {
    pub c_thermal: f32,
    pub g_passive: f32,
    pub g_fan: f32,
    pub trip_c: f32,
    pub accuracy: f32,
    pub mean_on_c: f32,
    pub mean_off_c: f32,
}

fn simulate_psu_curve(rows: &[PsuCalRow], c_thermal: f32, g_passive: f32, g_fan: f32) -> Vec<f32> {
    const LOSS_FRAC: f32 = 0.11;
    const BASE_W: f32 = 3.5;
    let g_at = |duty: f32| {
        let f = (duty / 100.0).clamp(0.0, 1.0);
        (g_passive + g_fan * f.powf(0.85)).max(0.05)
    };
    let mut temps = Vec::with_capacity(rows.len());
    let first_ch = rows[0].ambient_c.max(rows[0].vrm_c);
    let mut t_psu = first_ch + (BASE_W + LOSS_FRAC * rows[0].power_w) / g_at(rows[0].duty_pct);
    temps.push(t_psu);

    for i in 1..rows.len() {
        let dt = (rows[i].t_s - rows[i - 1].t_s).clamp(0.1, 10.0);
        let ch = rows[i].ambient_c.max(rows[i].vrm_c);
        let p = BASE_W + LOSS_FRAC * rows[i].power_w.max(0.0);
        let g = g_at(rows[i].duty_pct);
        let d = (p - g * (t_psu - ch)) / c_thermal.max(20.0);
        t_psu = (t_psu + d * dt).clamp(ch, 110.0);
        temps.push(t_psu);
    }
    temps
}

/// Evaluates how cleanly a candidate `(c_thermal, g_passive, g_fan)` separates `psu_on` vs `psu_off`.
fn eval_psu_params(rows: &[PsuCalRow], c: f32, gp: f32, gf: f32) -> (f32, f32, f32, f32, f32) {
    let temps = simulate_psu_curve(rows, c, gp, gf);
    let mut on_vals: Vec<f32> = Vec::new();
    let mut off_vals: Vec<f32> = Vec::new();
    for (r, &t) in rows.iter().zip(temps.iter()) {
        if r.psu_on {
            on_vals.push(t);
        } else {
            off_vals.push(t);
        }
    }
    if on_vals.is_empty() || off_vals.is_empty() {
        return (f32::INFINITY, 55.0, 0.0, 0.0, 0.0);
    }
    let mean_on = on_vals.iter().sum::<f32>() / on_vals.len() as f32;
    let mean_off = off_vals.iter().sum::<f32>() / off_vals.len() as f32;

    // Best threshold maximizing accuracy (and logistic loss for smooth coordinate descent)
    let mut best_trip = 0.5 * (mean_on + mean_off);
    let mut best_loss = f32::INFINITY;
    let mut best_acc = 0.0f32;
    let lo = mean_off.min(mean_on) - 5.0;
    let hi = mean_off.max(mean_on) + 5.0;
    for step in 0..=40 {
        let thr = lo + (hi - lo) * (step as f32 / 40.0);
        let mut loss = 0.0f32;
        let mut correct = 0usize;
        for (r, &t) in rows.iter().zip(temps.iter()) {
            let pred = t >= thr;
            if pred == r.psu_on {
                correct += 1;
            }
            let y = if r.psu_on { 1.0 } else { -1.0 };
            let margin = y * (t - thr) * 1.5;
            loss += (1.0 + (-margin).exp()).ln();
        }
        loss /= rows.len() as f32;
        if loss < best_loss {
            best_loss = loss;
            best_trip = thr;
            best_acc = correct as f32 / rows.len() as f32;
        }
    }
    (best_loss, best_trip, best_acc, mean_on, mean_off)
}

/// Fits `(psu_c_thermal, psu_g_passive, psu_g_fan, trip_c)` to ground-truth `psu_on` labels.
pub fn fit_psu_observer(rows: &[PsuCalRow]) -> Result<FittedPsuObserver> {
    let n_on = rows.iter().filter(|r| r.psu_on).count();
    let n_off = rows.len() - n_on;
    if n_on == 0 || n_off == 0 {
        bail!("need both PSU-ON ({n_on} rows) and PSU-OFF ({n_off} rows) intervals to fit");
    }

    let mut c = 180.0f32;
    let mut gp = 0.45f32;
    let mut gf = 0.90f32;
    let (mut best_loss, mut trip, mut acc, mut mean_on, mut mean_off) =
        eval_psu_params(rows, c, gp, gf);

    let mut sc = 80.0f32;
    let mut sgp = 0.20f32;
    let mut sgf = 0.35f32;

    for _ in 0..7 {
        for _ in 0..3 {
            for delta in [-sc, sc] {
                let nc = (c + delta).clamp(40.0, 900.0);
                let (l, tr, ac, mon, moff) = eval_psu_params(rows, nc, gp, gf);
                if l < best_loss {
                    c = nc;
                    best_loss = l;
                    trip = tr;
                    acc = ac;
                    mean_on = mon;
                    mean_off = moff;
                }
            }
            for delta in [-sgp, sgp] {
                let ngp = (gp + delta).clamp(0.15, 2.0);
                let (l, tr, ac, mon, moff) = eval_psu_params(rows, c, ngp, gf);
                if l < best_loss {
                    gp = ngp;
                    best_loss = l;
                    trip = tr;
                    acc = ac;
                    mean_on = mon;
                    mean_off = moff;
                }
            }
            for delta in [-sgf, sgf] {
                let ngf = (gf + delta).clamp(0.15, 3.0);
                let (l, tr, ac, mon, moff) = eval_psu_params(rows, c, gp, ngf);
                if l < best_loss {
                    gf = ngf;
                    best_loss = l;
                    trip = tr;
                    acc = ac;
                    mean_on = mon;
                    mean_off = moff;
                }
            }
        }
        sc *= 0.5;
        sgp *= 0.5;
        sgf *= 0.5;
    }

    Ok(FittedPsuObserver {
        c_thermal: c,
        g_passive: gp,
        g_fan: gf,
        trip_c: trip,
        accuracy: acc,
        mean_on_c: mean_on,
        mean_off_c: mean_off,
    })
}

pub fn run_psu_fit(csv_path: &Path) -> Result<()> {
    let rows = load_psu_cal_csv(csv_path)?;
    let n_on = rows.iter().filter(|r| r.psu_on).count();
    let n_off = rows.len() - n_on;
    println!(
        "Loaded {} ({} rows: {} PSU-ON, {} PSU-OFF)",
        csv_path.display(),
        rows.len(),
        n_on,
        n_off
    );

    println!("\nObserved transitions:");
    let mut prev = rows[0].psu_on;
    let mut transitions = 0usize;
    for r in &rows[1..] {
        if r.psu_on != prev {
            transitions += 1;
            let tag = if r.psu_on { "ON " } else { "OFF" };
            println!(
                "  t={:6.0}s -> {tag} (score={:+5.1} dB) | amb={:.1}°C vrm={:.1}°C pwr={:5.1}W rpm={:4} duty={:.0}%",
                r.t_s, r.score_db, r.ambient_c, r.vrm_c, r.power_w, r.fan1_rpm, r.duty_pct
            );
            prev = r.psu_on;
        }
    }
    if transitions == 0 {
        println!("  (none)");
    }

    let fit = fit_psu_observer(&rows)?;
    println!("\nFitted virtual PSU RC observer:");
    println!("  classification accuracy : {:.1}%", fit.accuracy * 100.0);
    println!("  mean modeled PSU (OFF)  : {:.1} °C", fit.mean_off_c);
    println!("  mean modeled PSU (ON)   : {:.1} °C", fit.mean_on_c);
    println!("  estimated PSU trip temp : {:.1} °C", fit.trip_c);
    println!("\nSuggested ControllerConfig values:");
    println!("  psu_c_thermal     = {:.1}", fit.c_thermal);
    println!("  psu_g_passive     = {:.2}", fit.g_passive);
    println!("  psu_g_fan         = {:.2}", fit.g_fan);
    println!("  psu_floor_start_c = {:.1}", (fit.trip_c - 3.0).max(40.0));
    println!("  psu_floor_full_c  = {:.1}", fit.trip_c + 8.0);
    Ok(())
}

/// Rolling spectrogram ring-buffer slice (1 second average, zero raw audio retained).
#[derive(Debug, Clone)]
pub struct RingSlice {
    pub epoch_s: u64,
    pub rms_dbfs: f32,
    pub power_w: f32,
    pub die_c: f32,
    pub ambient_c: f32,
    pub vrm_c: f32,
    pub fan1_rpm: u32,
    pub spec_db: Vec<f32>,
    pub prom_db: Vec<f32>,
}

const RING_MAGIC: &[u8; 8] = b"FWPSUR01";

fn write_ring_bin(path: &Path, slices: &VecDeque<RingSlice>) -> Result<()> {
    let tmp = path.with_extension("bin.tmp");
    let mut f = File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
    f.write_all(RING_MAGIC)?;
    f.write_all(&(SAMPLE_RATE).to_le_bytes())?;
    f.write_all(&(FFT_SIZE as u32).to_le_bytes())?;
    f.write_all(&(NUM_BINS as u32).to_le_bytes())?;
    f.write_all(&(slices.len() as u32).to_le_bytes())?;
    for s in slices {
        f.write_all(&s.epoch_s.to_le_bytes())?;
        f.write_all(&s.rms_dbfs.to_le_bytes())?;
        f.write_all(&s.power_w.to_le_bytes())?;
        f.write_all(&s.die_c.to_le_bytes())?;
        f.write_all(&s.ambient_c.to_le_bytes())?;
        f.write_all(&s.vrm_c.to_le_bytes())?;
        f.write_all(&s.fan1_rpm.to_le_bytes())?;
        for &v in &s.spec_db {
            f.write_all(&v.to_le_bytes())?;
        }
        for &v in &s.prom_db {
            f.write_all(&v.to_le_bytes())?;
        }
    }
    f.flush()?;
    drop(f);
    fs::rename(&tmp, path)?;
    Ok(())
}

pub fn load_ring_bin(path: &Path) -> Result<Vec<RingSlice>> {
    let mut raw = Vec::new();
    File::open(path)
        .with_context(|| format!("opening {}", path.display()))?
        .read_to_end(&mut raw)?;
    if raw.len() < 24 || &raw[0..8] != RING_MAGIC {
        bail!("invalid ring file header in {}", path.display());
    }
    let read_u32 = |off: usize| u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
    let read_u64 = |off: usize| u64::from_le_bytes(raw[off..off + 8].try_into().unwrap());
    let read_f32 = |off: usize| f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());

    let n_bins = read_u32(16) as usize;
    let count = read_u32(20) as usize;
    let slice_bytes = 8 + 4 * 6 + n_bins * 4 * 2;
    let mut off = 24usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        if off + slice_bytes > raw.len() {
            break;
        }
        let epoch_s = read_u64(off);
        let rms_dbfs = read_f32(off + 8);
        let power_w = read_f32(off + 12);
        let die_c = read_f32(off + 16);
        let ambient_c = read_f32(off + 20);
        let vrm_c = read_f32(off + 24);
        let fan1_rpm = read_u32(off + 28);
        off += 32;
        let mut spec_db = Vec::with_capacity(n_bins);
        for _ in 0..n_bins {
            spec_db.push(read_f32(off));
            off += 4;
        }
        let mut prom_db = Vec::with_capacity(n_bins);
        for _ in 0..n_bins {
            prom_db.push(read_f32(off));
            off += 4;
        }
        out.push(RingSlice {
            epoch_s,
            rms_dbfs,
            power_w,
            die_c,
            ambient_c,
            vrm_c,
            fan1_rpm,
            spec_db,
            prom_db,
        });
    }
    Ok(out)
}

/// Continuously captures 1-second spectrogram slices into a rolling ring buffer on disk
/// (default: last 180 seconds, zero raw audio kept).
pub fn run_psu_ring(
    out_path: &Path,
    window_s: usize,
    target: Option<&str>,
    stop: &'static AtomicBool,
) -> Result<()> {
    let mut mic = MicStream::open(target)?;
    let mut hw = HwmonReader::discover();
    let cap = window_s.clamp(15, 1800);
    let mut ring: VecDeque<RingSlice> = VecDeque::with_capacity(cap + 1);

    // 8 overlapping frames (~1.024s) averaged per 1-second spectrogram column.
    const FRAMES_PER_SLICE: usize = 8;
    let mut spec_acc = vec![0.0f32; NUM_BINS];
    let mut prom_buf: Vec<Vec<f32>> = Vec::with_capacity(FRAMES_PER_SLICE);
    let mut rms_acc = 0.0f32;
    let mut frames_in_slice = 0usize;
    let mut slice_count = 0usize;

    eprintln!(
        "psu-ring started: keeping last {cap}s of 1 Hz spectra in {} (Ctrl-C to stop)",
        out_path.display()
    );

    while !stop.load(Ordering::SeqCst) {
        let (prom, spec, rms) = match mic.next_frame() {
            Ok(v) => v,
            Err(err) => {
                if stop.load(Ordering::SeqCst) {
                    break;
                }
                return Err(err);
            }
        };
        for (a, &v) in spec_acc.iter_mut().zip(spec.iter()) {
            *a += v;
        }
        prom_buf.push(prom);
        rms_acc += rms;
        frames_in_slice += 1;

        if frames_in_slice < FRAMES_PER_SLICE {
            continue;
        }

        let inv = 1.0 / frames_in_slice as f32;
        let spec_avg: Vec<f32> = spec_acc.iter().map(|&v| v * inv).collect();
        // Take 25th-percentile prominence within the 1s slice to suppress brief clicks/speech.
        let mut prom_q25 = vec![0.0f32; NUM_BINS];
        let mut scratch = Vec::with_capacity(prom_buf.len());
        for b in 0..NUM_BINS {
            scratch.clear();
            for f in &prom_buf {
                scratch.push(f[b]);
            }
            prom_q25[b] = quantile_inplace(&mut scratch, 0.25);
        }

        let sensors = hw.read().unwrap_or_default();
        let epoch_s = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        if ring.len() >= cap {
            ring.pop_front();
        }
        ring.push_back(RingSlice {
            epoch_s,
            rms_dbfs: rms_acc * inv,
            power_w: sensors.power_watts,
            die_c: sensors.die_max_c(),
            ambient_c: sensors.ambient_temp_c,
            vrm_c: sensors.vrm_temp_c,
            fan1_rpm: sensors.fan_rpm.unwrap_or(0),
            spec_db: spec_avg,
            prom_db: prom_q25,
        });

        spec_acc.fill(0.0);
        prom_buf.clear();
        rms_acc = 0.0;
        frames_in_slice = 0;
        slice_count += 1;

        if slice_count % 2 == 0 || ring.len() <= 3 {
            let _ = write_ring_bin(out_path, &ring);
        }
    }

    if !ring.is_empty() {
        let _ = write_ring_bin(out_path, &ring);
    }
    eprintln!("psu-ring stopped ({} slices saved to {}).", ring.len(), out_path.display());
    Ok(())
}

fn inferno_color(t: f32) -> [u8; 3] {
    let x = t.clamp(0.0, 1.0);
    // Crisp dark-to-amber-to-white palette for spectrograms
    let stops: [(f32, [f32; 3]); 5] = [
        (0.00, [10.0, 12.0, 24.0]),
        (0.25, [58.0, 24.0, 110.0]),
        (0.55, [188.0, 55.0, 84.0]),
        (0.80, [246.0, 148.0, 32.0]),
        (1.00, [252.0, 250.0, 180.0]),
    ];
    for w in stops.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if x <= t1 {
            let f = ((x - t0) / (t1 - t0)).clamp(0.0, 1.0);
            return [
                (c0[0] + f * (c1[0] - c0[0])) as u8,
                (c0[1] + f * (c1[1] - c0[1])) as u8,
                (c0[2] + f * (c1[2] - c0[2])) as u8,
            ];
        }
    }
    [252, 250, 180]
}

/// Renders a two-panel PPM spectrogram (top: raw power dB, bottom: tonal prominence dB)
/// covering `0..max_hz` Hz horizontally stretched across `slices`.
fn render_ring_ppm(path: &Path, slices: &[RingSlice], max_hz: f32) -> Result<()> {
    let n_t = slices.len();
    if n_t == 0 {
        bail!("empty ring buffer");
    }
    let max_bin = ((max_hz / BIN_HZ).floor() as usize).clamp(32, NUM_BINS - 1);
    let panel_h = 320usize;
    let gap_h = 16usize;
    let scale_x = (900 / n_t).clamp(2, 6);
    let w = n_t * scale_x;
    let h = panel_h * 2 + gap_h;
    let mut img = vec![24u8; w * h * 3];

    // Auto-scale raw dB panel using 10th..99th percentile of slices
    let mut sample_db = Vec::new();
    for s in slices.iter().step_by((n_t / 30).max(1)) {
        for &v in s.spec_db[8..=max_bin].iter().step_by(4) {
            sample_db.push(v);
        }
    }
    let db_lo = quantile_inplace(&mut sample_db, 0.10);
    let db_hi = (quantile_inplace(&mut sample_db, 0.995)).max(db_lo + 20.0);

    let set_px = |buf: &mut [u8], x: usize, y: usize, rgb: [u8; 3]| {
        let idx = (y * w + x) * 3;
        buf[idx] = rgb[0];
        buf[idx + 1] = rgb[1];
        buf[idx + 2] = rgb[2];
    };

    for (ti, s) in slices.iter().enumerate() {
        for py in 0..panel_h {
            // Top of panel = max_hz, bottom = 0 Hz
            let f0 = (panel_h - 1 - py) as f32 / panel_h as f32;
            let f1 = (panel_h - py) as f32 / panel_h as f32;
            let b0 = ((f0 * max_bin as f32) as usize).min(max_bin);
            let b1 = (((f1 * max_bin as f32).ceil() as usize).max(b0 + 1)).min(max_bin + 1);

            let mut max_raw = f32::NEG_INFINITY;
            let mut max_prom = 0.0f32;
            for b in b0..b1 {
                if s.spec_db[b] > max_raw {
                    max_raw = s.spec_db[b];
                }
                if s.prom_db[b] > max_prom {
                    max_prom = s.prom_db[b];
                }
            }

            let c_raw = inferno_color((max_raw - db_lo) / (db_hi - db_lo));
            let c_prom = inferno_color(max_prom / 18.0);
            for dx in 0..scale_x {
                set_px(&mut img, ti * scale_x + dx, py, c_raw);
                set_px(&mut img, ti * scale_x + dx, panel_h + gap_h + py, c_prom);
            }
        }
    }

    // Draw subtle horizontal 1 kHz gridlines + vertical 30s ticks
    let mut hz = 1000.0f32;
    while hz < max_hz {
        let py = ((1.0 - hz / max_hz) * (panel_h - 1) as f32).round() as usize;
        for x in (0..w).step_by(4) {
            set_px(&mut img, x, py, [120, 130, 150]);
            set_px(&mut img, x, panel_h + gap_h + py, [120, 130, 150]);
        }
        hz += 1000.0;
    }
    for ti in (0..n_t).step_by(30) {
        let x = ti * scale_x;
        for y in (0..panel_h).step_by(6) {
            set_px(&mut img, x, y, [110, 120, 140]);
            set_px(&mut img, x, panel_h + gap_h + y, [110, 120, 140]);
        }
    }

    let mut f = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    write!(f, "P6\n{w} {h}\n255\n")?;
    f.write_all(&img)?;
    Ok(())
}

/// Analyzes a saved ring buffer (`psu-ring.bin`), optionally comparing `before_ago` vs `after_ago`
/// windows (in seconds from the end of the recording), rendering a PPM spectrogram, and saving a
/// calibrated `PsuSignature` TOML.
#[allow(clippy::too_many_arguments)]
pub fn run_psu_analyze(
    ring_path: &Path,
    before_start_ago: usize,
    before_end_ago: usize,
    after_start_ago: usize,
    after_end_ago: usize,
    min_hz: f32,
    max_hz: f32,
    render_ppm: Option<&Path>,
    save_sig: Option<&Path>,
) -> Result<()> {
    let slices = load_ring_bin(ring_path)?;
    let n = slices.len();
    if n < 5 {
        bail!("ring file only has {n} slices (need at least 5s)");
    }

    let first = &slices[0];
    let last = &slices[n - 1];
    println!(
        "Ring buffer: {n}s captured (epoch {}..{})",
        first.epoch_s, last.epoch_s
    );
    println!(
        "  start: amb={:.1}°C vrm={:.1}°C pwr={:.1}W rpm={} rms={:.1} dBFS",
        first.ambient_c, first.vrm_c, first.power_w, first.fan1_rpm, first.rms_dbfs
    );
    println!(
        "  end  : amb={:.1}°C vrm={:.1}°C pwr={:.1}W rpm={} rms={:.1} dBFS",
        last.ambient_c, last.vrm_c, last.power_w, last.fan1_rpm, last.rms_dbfs
    );

    if let Some(ppm) = render_ppm {
        render_ring_ppm(ppm, &slices, max_hz)?;
        println!("Rendered spectrogram to {} (top=raw dB, bottom=tonal prominence, 0..{max_hz:.0} Hz, 1kHz grid)", ppm.display());
    }

    let range_from_ago = |start_ago: usize, end_ago: usize| -> std::ops::Range<usize> {
        let s_idx = n.saturating_sub(start_ago);
        let e_idx = n.saturating_sub(end_ago).max(s_idx + 1).min(n);
        s_idx..e_idx
    };

    let b_rng = range_from_ago(before_start_ago, before_end_ago);
    let a_rng = range_from_ago(after_start_ago, after_end_ago);
    println!(
        "\nComparing BEFORE [-{}s..-{}s] ({} slices) vs AFTER [-{}s..-{}s] ({} slices):",
        n - b_rng.start,
        n - b_rng.end,
        b_rng.len(),
        n - a_rng.start,
        n - a_rng.end,
        a_rng.len(),
    );

    let aggregate_q25 = |rng: std::ops::Range<usize>| -> (Vec<f32>, Vec<f32>) {
        let mut prom = vec![0.0f32; NUM_BINS];
        let mut raw = vec![0.0f32; NUM_BINS];
        let mut sp = Vec::with_capacity(rng.len());
        let mut sr = Vec::with_capacity(rng.len());
        for b in 0..NUM_BINS {
            sp.clear();
            sr.clear();
            for s in &slices[rng.clone()] {
                sp.push(s.prom_db[b]);
                sr.push(s.spec_db[b]);
            }
            prom[b] = quantile_inplace(&mut sp, 0.25);
            raw[b] = quantile_inplace(&mut sr, 0.25);
        }
        (prom, raw)
    };

    let (b_prom, b_raw) = aggregate_q25(b_rng.clone());
    let (a_prom, a_raw) = aggregate_q25(a_rng.clone());

    let sig = build_signature(&b_prom, &a_prom, min_hz, max_hz);
    println!(
        "Differential tonal peaks ({min_hz:.0}..{max_hz:.0} Hz) — composite SNR = +{:.1} dB:",
        sig.learned_score_db
    );
    if sig.peaks.is_empty() {
        println!("  (no tonal peaks >= +2.0 dB found; checking raw dB deltas)");
        let min_b = ((min_hz / BIN_HZ).ceil() as usize).clamp(1, NUM_BINS - 1);
        let max_b = ((max_hz / BIN_HZ).floor() as usize).clamp(min_b, NUM_BINS - 1);
        let mut raw_deltas: Vec<(usize, f32)> = (min_b..=max_b)
            .map(|b| (b, a_raw[b] - b_raw[b]))
            .collect();
        raw_deltas.sort_by(|a, b| b.1.total_cmp(&a.1));
        for &(b, d) in raw_deltas.iter().take(10) {
            println!(
                "  {:7.1} Hz : raw {:+5.1} dB (prom {:.1} -> {:.1} dB)",
                b as f32 * BIN_HZ,
                d,
                b_prom[b],
                a_prom[b]
            );
        }
    } else {
        for pk in &sig.peaks {
            let b = (pk.freq_hz / BIN_HZ).round() as usize;
            println!(
                "  {:7.1} Hz : prom {:4.1} -> {:4.1} dB (delta=+{:4.1} dB, raw_delta={:+5.1} dB, w={:.2})",
                pk.freq_hz,
                pk.baseline_prom_db,
                pk.active_prom_db,
                pk.delta_db,
                a_raw[b] - b_raw[b],
                pk.weight
            );
        }

        // Print a 5-second timeline of composite score across the ring buffer to pinpoint exact onset!
        println!("\nScore timeline across ring buffer (every 5s):");
        for i in (0..n).step_by(5) {
            let s = &slices[i];
            let mut score = 0.0f32;
            for pk in &sig.peaks {
                let c = (pk.freq_hz / BIN_HZ).round() as usize;
                let tol = (pk.tolerance_hz / BIN_HZ).ceil() as usize;
                let lo = c.saturating_sub(tol).max(1);
                let hi = (c + tol).min(NUM_BINS - 1);
                let pv = s.prom_db[lo..=hi]
                    .iter()
                    .copied()
                    .fold(0.0f32, f32::max);
                score += (pv - pk.baseline_prom_db).max(0.0) * pk.weight;
            }
            let ago = n - 1 - i;
            let bar_len = (score.clamp(0.0, 20.0) * 1.5).round() as usize;
            let bar: String = "#".repeat(bar_len);
            println!(
                "  -{ago:3}s | score={score:4.1} dB | amb={:4.1}°C vrm={:4.1}°C pwr={:5.1}W rpm={:4} | {bar}",
                s.ambient_c, s.vrm_c, s.power_w, s.fan1_rpm
            );
        }

        if let Some(out) = save_sig {
            fs::write(out, toml::to_string_pretty(&sig)?)
                .with_context(|| format!("writing {}", out.display()))?;
            println!("\nSaved calibrated signature to {}", out.display());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_frame(freq_hz: Option<f32>, amp: f32, noise_amp: f32, seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut next_noise = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0;
            u * noise_amp
        };
        (0..FFT_SIZE)
            .map(|i| {
                let tone = match freq_hz {
                    Some(f) => amp * (2.0 * PI * f * i as f32 / SAMPLE_RATE as f32).sin(),
                    None => 0.0,
                };
                tone + next_noise()
            })
            .collect()
    }

    #[test]
    fn fft_detects_stationary_psu_tone_and_rejects_transient_bursts() {
        let win = hann_window(FFT_SIZE);

        // Learn stationary q25 baseline (8 noisy frames) vs active (noise + 720 Hz & 1440 Hz PSU whine)
        let mut base_frames = Vec::new();
        let mut act_frames = Vec::new();
        for k in 0..8u64 {
            let (bs, _) = frame_spectrum_db(&synth_frame(None, 0.0, 0.02, 1 + k), &win);
            base_frames.push(tonal_prominence_db(&bs));

            let mut active_samples = synth_frame(Some(720.0), 0.015, 0.02, 20 + k);
            let h2 = synth_frame(Some(1440.0), 0.010, 0.0, 40 + k);
            for (a, b) in active_samples.iter_mut().zip(h2.iter()) {
                *a += *b;
            }
            let (aspec, _) = frame_spectrum_db(&active_samples, &win);
            act_frames.push(tonal_prominence_db(&aspec));
        }
        let mut base_prom = vec![0.0f32; NUM_BINS];
        let mut act_prom = vec![0.0f32; NUM_BINS];
        for b in 0..NUM_BINS {
            let mut bv: Vec<f32> = base_frames.iter().map(|f| f[b]).collect();
            let mut av: Vec<f32> = act_frames.iter().map(|f| f[b]).collect();
            base_prom[b] = quantile_inplace(&mut bv, 0.25);
            act_prom[b] = quantile_inplace(&mut av, 0.25);
        }

        let sig = build_signature(&base_prom, &act_prom, 320.0, 6500.0);
        assert!(
            sig.peaks.len() >= 2,
            "expected >=2 peaks (720 Hz & 1440 Hz), got {:?}",
            sig.peaks
        );
        assert!(
            sig.peaks.iter().any(|p| (p.freq_hz - 720.0).abs() < 10.0),
            "missing 720 Hz peak: {:?}",
            sig.peaks
        );
        assert!(sig.learned_score_db > 10.0);

        // Feed detector: 20 quiet frames + 4 brief transient frames (speech/click) -> MUST stay OFF
        let mut det = StationaryDetector::new(Some(sig), 2.0, 1.0, 320.0, 6500.0, None, None);
        for k in 0..20 {
            let (sp, rms) = frame_spectrum_db(&synth_frame(None, 0.0, 0.02, 10 + k), &win);
            let r = det.push_prominence(tonal_prominence_db(&sp), rms);
            assert!(!r.psu_on);
        }
        for k in 0..4 {
            let (sp, rms) = frame_spectrum_db(&synth_frame(Some(720.0), 0.05, 0.02, 50 + k), &win);
            let r = det.push_prominence(tonal_prominence_db(&sp), rms);
            assert!(!r.psu_on, "brief transient should be rejected by quantile + sustain");
        }

        // Now feed continuous PSU tone -> must flip ON cleanly!
        let mut turned_on = false;
        for k in 0..35 {
            let mut s = synth_frame(Some(720.0), 0.015, 0.02, 100 + k);
            let h = synth_frame(Some(1440.0), 0.010, 0.0, 200 + k);
            for (a, b) in s.iter_mut().zip(h.iter()) {
                *a += *b;
            }
            let (sp, rms) = frame_spectrum_db(&s, &win);
            let r = det.push_prominence(tonal_prominence_db(&sp), rms);
            if r.psu_on {
                turned_on = true;
            }
        }
        assert!(turned_on, "expected sustained PSU whine to trigger psu_on");
    }

    #[test]
    fn psu_observer_fitter_separates_synthetic_on_off_cycles() {
        // Generate a synthetic 600s cycle where true PSU trips at 58°C.
        let true_c = 220.0;
        let true_gp = 0.40;
        let true_gf = 1.00;
        let mut rows = Vec::new();
        let mut t_psu = 50.0f32;
        for t in 0..600 {
            let power_w = if (100..320).contains(&t) { 140.0 } else { 25.0 };
            let duty = if (100..320).contains(&t) { 75.0 } else { 30.0 };
            let amb = if (100..320).contains(&t) { 48.0 } else { 40.0 };
            let g = true_gp + true_gf * (duty / 100.0f32).powf(0.85);
            let p = 3.5 + 0.11 * power_w;
            t_psu += (p - g * (t_psu - amb)) / true_c;
            rows.push(PsuCalRow {
                t_s: t as f32,
                psu_on: t_psu >= 58.0,
                score_db: if t_psu >= 58.0 { 10.0 } else { 0.5 },
                power_w,
                ambient_c: amb,
                vrm_c: amb,
                fan1_rpm: (duty * 24.5) as u32,
                duty_pct: duty,
            });
        }
        let fit = fit_psu_observer(&rows).unwrap();
        assert!(
            fit.accuracy >= 0.95,
            "expected >=95% separation on synthetic PSU cycle, got {:.1}%",
            fit.accuracy * 100.0
        );
    }
}
