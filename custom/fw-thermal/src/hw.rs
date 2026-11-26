use std::{
    fs::{self, OpenOptions},
    io::{BufRead, BufReader},
    os::fd::AsRawFd,
    path::PathBuf,
    process::{Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    thread,
    time::Duration,
};

use anyhow::{Context, Result, bail};

use crate::{
    controller::Sensors,
    rgb::{NUM_LEDS, Rgb},
};

const CROS_EC_DEV_PATH: &str = "/dev/cros_ec";

// _IOWR(0xEC, 0, struct cros_ec_command_v2) where sizeof(cros_ec_command_v2) == 20
const CROS_EC_DEV_IOCXCMD_V2: libc::c_ulong = 0xC014_EC00;
const EC_CMD_PWM_SET_FAN_DUTY: u32 = 0x0024;
const EC_CMD_THERMAL_AUTO_FAN_CTRL: u32 = 0x0052;
const EC_CMD_RGBKBD_SET_COLOR: u32 = 0x013A;
const EC_RES_SUCCESS: u32 = 0;

#[repr(C)]
struct CrosEcCommandV2 {
    version: u32,
    command: u32,
    outsize: u32,
    insize: u32,
    result: u32,
}

#[repr(C, packed)]
struct SetFanDutyV1Req {
    hdr: CrosEcCommandV2,
    percent: u32,
    fan_idx: u8,
}

#[repr(C, packed)]
struct SetFanDutyV0Req {
    hdr: CrosEcCommandV2,
    percent: u32,
}

#[repr(C, packed)]
struct AutoFanCtrlV1Req {
    hdr: CrosEcCommandV2,
    fan_idx: u8,
}

#[repr(C)]
struct AutoFanCtrlV0Req {
    hdr: CrosEcCommandV2,
}

#[repr(C, packed)]
struct SetRgbKbdReq {
    hdr: CrosEcCommandV2,
    start_key: u8,
    length: u8,
    colors: [[u8; 3]; NUM_LEDS],
}

pub struct CrosEc {
    file: fs::File,
    fan_idx: Option<u8>,
}

impl CrosEc {
    pub fn open(fan_idx: Option<u8>) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(CROS_EC_DEV_PATH)
            .with_context(|| format!("opening {CROS_EC_DEV_PATH} (run as root)"))?;
        Ok(Self { file, fan_idx })
    }

    pub fn set_fan_duty(&self, percent: u8) -> Result<()> {
        let pct = percent.min(100) as u32;
        if let Some(idx) = self.fan_idx {
            let mut req = SetFanDutyV1Req {
                hdr: CrosEcCommandV2 {
                    version: 1,
                    command: EC_CMD_PWM_SET_FAN_DUTY,
                    outsize: 5,
                    insize: 0,
                    result: 0,
                },
                percent: pct,
                fan_idx: idx,
            };
            let rc = unsafe { libc::ioctl(self.file.as_raw_fd(), CROS_EC_DEV_IOCXCMD_V2, &mut req) };
            let ec_res = { req.hdr.result };
            if rc >= 0 && ec_res == EC_RES_SUCCESS {
                return Ok(());
            }
        }

        // Fallback to v0 (applies to all fans) if v1 isn't supported or fan_idx is None.
        let mut req = SetFanDutyV0Req {
            hdr: CrosEcCommandV2 {
                version: 0,
                command: EC_CMD_PWM_SET_FAN_DUTY,
                outsize: 4,
                insize: 0,
                result: 0,
            },
            percent: pct,
        };
        let rc = unsafe { libc::ioctl(self.file.as_raw_fd(), CROS_EC_DEV_IOCXCMD_V2, &mut req) };
        if rc < 0 {
            bail!(
                "cros_ec set_fan_duty ioctl failed: {}",
                std::io::Error::last_os_error()
            );
        }
        let ec_res = { req.hdr.result };
        if ec_res != EC_RES_SUCCESS {
            bail!("cros_ec set_fan_duty returned EC error {ec_res}");
        }
        Ok(())
    }

    pub fn restore_auto(&self) -> Result<()> {
        if let Some(idx) = self.fan_idx {
            let mut req = AutoFanCtrlV1Req {
                hdr: CrosEcCommandV2 {
                    version: 1,
                    command: EC_CMD_THERMAL_AUTO_FAN_CTRL,
                    outsize: 1,
                    insize: 0,
                    result: 0,
                },
                fan_idx: idx,
            };
            let rc = unsafe { libc::ioctl(self.file.as_raw_fd(), CROS_EC_DEV_IOCXCMD_V2, &mut req) };
            let ec_res = { req.hdr.result };
            if rc >= 0 && ec_res == EC_RES_SUCCESS {
                return Ok(());
            }
        }

        let mut req = AutoFanCtrlV0Req {
            hdr: CrosEcCommandV2 {
                version: 0,
                command: EC_CMD_THERMAL_AUTO_FAN_CTRL,
                outsize: 0,
                insize: 0,
                result: 0,
            },
        };
        let rc = unsafe { libc::ioctl(self.file.as_raw_fd(), CROS_EC_DEV_IOCXCMD_V2, &mut req) };
        if rc < 0 {
            bail!(
                "cros_ec auto_fan_ctrl ioctl failed: {}",
                std::io::Error::last_os_error()
            );
        }
        let ec_res = { req.hdr.result };
        if ec_res != EC_RES_SUCCESS {
            bail!("cros_ec auto_fan_ctrl returned EC error {ec_res}");
        }
        Ok(())
    }

    pub fn set_rgb_leds(&self, start_key: u8, leds: &[Rgb; NUM_LEDS]) -> Result<()> {
        let mut colors = [[0u8; 3]; NUM_LEDS];
        for (dst, src) in colors.iter_mut().zip(leds.iter()) {
            *dst = src.to_bytes();
        }
        let mut req = SetRgbKbdReq {
            hdr: CrosEcCommandV2 {
                version: 0,
                command: EC_CMD_RGBKBD_SET_COLOR,
                outsize: (2 + NUM_LEDS * 3) as u32,
                insize: 0,
                result: 0,
            },
            start_key,
            length: NUM_LEDS as u8,
            colors,
        };
        let rc = unsafe { libc::ioctl(self.file.as_raw_fd(), CROS_EC_DEV_IOCXCMD_V2, &mut req) };
        if rc < 0 {
            bail!(
                "cros_ec rgbkbd_set_color ioctl failed: {}",
                std::io::Error::last_os_error()
            );
        }
        let ec_res = { req.hdr.result };
        if ec_res != EC_RES_SUCCESS {
            bail!("cros_ec rgbkbd_set_color returned EC error {ec_res}");
        }
        Ok(())
    }
}

/// Follows `journalctl -f -n 0 -p err -o json --output-fields=_PID` in a background thread,
/// counting each priority<=3 (err/crit/alert/emerg) journal entry atomically (1 compact line
/// per entry even for multi-line stack traces).
pub fn spawn_journal_error_counter(stop: &'static AtomicBool) -> Arc<AtomicU32> {
    let counter = Arc::new(AtomicU32::new(0));
    let counter_bg = counter.clone();

    thread::spawn(move || {
        while !stop.load(Ordering::SeqCst) {
            let child = Command::new("journalctl")
                .args([
                    "-f",
                    "-n",
                    "0",
                    "-p",
                    "err",
                    "-o",
                    "json",
                    "--output-fields=_PID",
                    "--no-pager",
                ])
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn();

            match child {
                Ok(mut proc) => {
                    if let Some(stdout) = proc.stdout.take() {
                        let reader = BufReader::new(stdout);
                        for line in reader.lines() {
                            if stop.load(Ordering::SeqCst) {
                                break;
                            }
                            if let Ok(l) = line
                                && !l.trim().is_empty()
                            {
                                counter_bg.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                    let _ = proc.kill();
                    let _ = proc.wait();
                }
                Err(err) => {
                    eprintln!("journalctl monitor unavailable: {err}");
                    thread::sleep(Duration::from_secs(10));
                }
            }
            if !stop.load(Ordering::SeqCst) {
                thread::sleep(Duration::from_secs(2));
            }
        }
    });

    counter
}

struct OpenSysfs {
    path: PathBuf,
    file: Option<fs::File>,
}

impl OpenSysfs {
    fn new(path: PathBuf) -> Self {
        let file = fs::File::open(&path).ok();
        Self { path, file }
    }

    /// Zero-allocation `pread(..., offset = 0)` on a kept-open sysfs fd (Linux kernfs
    /// regenerates hwmon attribute contents whenever offset == 0).
    fn read_i64(&mut self) -> Option<i64> {
        if self.file.is_none() {
            self.file = fs::File::open(&self.path).ok();
        }
        let f = self.file.as_ref()?;
        let mut buf = [0u8; 32];
        let n = unsafe {
            libc::pread(
                f.as_raw_fd(),
                buf.as_mut_ptr() as *mut libc::c_void,
                buf.len(),
                0,
            )
        };
        if n <= 0 {
            self.file = None;
            return None;
        }
        parse_ascii_i64(&buf[..n as usize])
    }

    fn read_millideg(&mut self) -> Option<f32> {
        Some(self.read_i64()? as f32 / 1000.0)
    }

    fn read_u64(&mut self) -> Option<u64> {
        u64::try_from(self.read_i64()?).ok()
    }
}

fn parse_ascii_i64(bytes: &[u8]) -> Option<i64> {
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= bytes.len() {
        return None;
    }
    let neg = if bytes[i] == b'-' {
        i += 1;
        true
    } else {
        false
    };
    let mut val: i64 = 0;
    let mut any = false;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        val = val.checked_mul(10)?.checked_add((bytes[i] - b'0') as i64)?;
        any = true;
        i += 1;
    }
    if !any {
        None
    } else if neg {
        Some(-val)
    } else {
        Some(val)
    }
}

pub struct HwmonReader {
    cpu_temp: Option<OpenSysfs>,
    gpu_temp: Option<OpenSysfs>,
    gpu_power: Option<OpenSysfs>,
    ambient_temp: Option<OpenSysfs>,
    vrm_temp: Option<OpenSysfs>,
    memory_temp: Option<OpenSysfs>,
    fan_rpm: Option<OpenSysfs>,
    cached_gpu_c: f32,
    cached_ambient_c: f32,
    cached_vrm_c: f32,
}

impl HwmonReader {
    pub fn discover() -> Self {
        let mut cpu_temp = None;
        let mut gpu_temp = None;
        let mut gpu_power = None;
        let mut ambient_temp = None;
        let mut vrm_temp = None;
        let mut memory_temp = None;
        let mut fan_rpm = None;

        if let Ok(entries) = fs::read_dir("/sys/class/hwmon") {
            for entry in entries.flatten() {
                let dir = entry.path();
                let name = fs::read_to_string(dir.join("name"))
                    .unwrap_or_default()
                    .trim()
                    .to_string();
                match name.as_str() {
                    "k10temp" | "coretemp" | "zenpower" => {
                        let p = dir.join("temp1_input");
                        if p.exists() {
                            cpu_temp = Some(OpenSysfs::new(p));
                        }
                    }
                    "amdgpu" => {
                        let t = dir.join("temp1_input");
                        if t.exists() {
                            gpu_temp = Some(OpenSysfs::new(t));
                        }
                        let pw = dir.join("power1_average");
                        let pw_alt = dir.join("power1_input");
                        if pw.exists() {
                            gpu_power = Some(OpenSysfs::new(pw));
                        } else if pw_alt.exists() {
                            gpu_power = Some(OpenSysfs::new(pw_alt));
                        }
                    }
                    "cros_ec" => {
                        for idx in 1..=8 {
                            let lbl_path = dir.join(format!("temp{idx}_label"));
                            let inp_path = dir.join(format!("temp{idx}_input"));
                            if !inp_path.exists() {
                                continue;
                            }
                            let lbl = fs::read_to_string(lbl_path)
                                .unwrap_or_default()
                                .trim()
                                .to_lowercase();
                            if lbl.contains("ambient") {
                                ambient_temp = Some(OpenSysfs::new(inp_path));
                            } else if lbl.contains("power") {
                                vrm_temp = Some(OpenSysfs::new(inp_path));
                            } else if lbl.contains("memory") {
                                memory_temp = Some(OpenSysfs::new(inp_path));
                            } else if lbl.starts_with("cpu") && cpu_temp.is_none() {
                                cpu_temp = Some(OpenSysfs::new(inp_path));
                            }
                        }
                        let f1 = dir.join("fan1_input");
                        if f1.exists() {
                            fan_rpm = Some(OpenSysfs::new(f1));
                        }
                    }
                    _ => {}
                }
            }
        }

        Self {
            cpu_temp,
            gpu_temp,
            gpu_power,
            ambient_temp,
            vrm_temp,
            memory_temp,
            fan_rpm,
            cached_gpu_c: 40.0,
            cached_ambient_c: 35.0,
            cached_vrm_c: 35.0,
        }
    }

    /// Full sensor read (used on startup, resume, `status`, and `record`).
    pub fn read(&mut self) -> Result<Sensors> {
        let cpu_temp_c = self
            .cpu_temp
            .as_mut()
            .and_then(OpenSysfs::read_millideg)
            .context("reading CPU temperature from hwmon")?;
        let gpu_temp_c = self
            .gpu_temp
            .as_mut()
            .and_then(OpenSysfs::read_millideg)
            .unwrap_or(cpu_temp_c);
        let ambient_temp_c = self
            .ambient_temp
            .as_mut()
            .and_then(OpenSysfs::read_millideg)
            .unwrap_or(35.0);
        let vrm_temp_c = self
            .vrm_temp
            .as_mut()
            .and_then(OpenSysfs::read_millideg)
            .unwrap_or(ambient_temp_c);
        let memory_temp_c = self
            .memory_temp
            .as_mut()
            .and_then(OpenSysfs::read_millideg)
            .unwrap_or(ambient_temp_c);
        let power_watts = self
            .gpu_power
            .as_mut()
            .and_then(OpenSysfs::read_u64)
            .map(|uw| uw as f32 / 1_000_000.0)
            .unwrap_or(0.0);
        let fan_rpm = self
            .fan_rpm
            .as_mut()
            .and_then(OpenSysfs::read_u64)
            .map(|v| v as u32);

        self.cached_gpu_c = gpu_temp_c;
        self.cached_ambient_c = ambient_temp_c;
        self.cached_vrm_c = vrm_temp_c;

        Ok(Sensors {
            cpu_temp_c,
            gpu_temp_c,
            ambient_temp_c,
            vrm_temp_c,
            memory_temp_c,
            power_watts,
            fan_rpm,
        })
    }

    /// Low-power multi-rate hot-loop read:
    /// - Every tick (e.g. 200ms): reads only fast `power_watts` + `cpu_temp_c` (2 preads, 0 allocs).
    /// - Every 5th tick (~1s): refreshes `gpu_temp_c`.
    /// - Every 10th tick (~2s): refreshes slow EC `ambient_temp_c` + `vrm_temp_c`.
    /// - `fan_rpm` is skipped here and read on-demand only when logging a duty change.
    pub fn read_fast(&mut self, tick: u64) -> Result<Sensors> {
        let cpu_temp_c = self
            .cpu_temp
            .as_mut()
            .and_then(OpenSysfs::read_millideg)
            .context("reading CPU temperature from hwmon")?;
        let power_watts = self
            .gpu_power
            .as_mut()
            .and_then(OpenSysfs::read_u64)
            .map(|uw| uw as f32 / 1_000_000.0)
            .unwrap_or(0.0);

        if tick % 5 == 0 {
            if let Some(g) = self.gpu_temp.as_mut().and_then(OpenSysfs::read_millideg) {
                self.cached_gpu_c = g;
            }
        }
        if tick % 10 == 0 {
            if let Some(a) = self.ambient_temp.as_mut().and_then(OpenSysfs::read_millideg) {
                self.cached_ambient_c = a;
            }
            if let Some(v) = self.vrm_temp.as_mut().and_then(OpenSysfs::read_millideg) {
                self.cached_vrm_c = v;
            }
        }

        Ok(Sensors {
            cpu_temp_c,
            gpu_temp_c: self.cached_gpu_c,
            ambient_temp_c: self.cached_ambient_c,
            vrm_temp_c: self.cached_vrm_c,
            memory_temp_c: self.cached_ambient_c,
            power_watts,
            fan_rpm: None,
        })
    }

    pub fn read_fan_rpm(&mut self) -> Option<u32> {
        self.fan_rpm
            .as_mut()
            .and_then(OpenSysfs::read_u64)
            .map(|v| v as u32)
    }
}
