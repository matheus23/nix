use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    io::{Read, Write},
    os::unix::net::UnixStream,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

pub const DEFAULT_IPC_SOCKET: &str = "/run/flock/ipc.sock";
const MAX_FRAME: usize = 4 * 1024 * 1024;
const MAX_RING: usize = 900;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HttpProbeInfo {
    pub status: u16,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub is_html: bool,
    #[serde(default)]
    pub content_type: Option<String>,
    #[serde(default)]
    pub server: Option<String>,
    #[serde(default)]
    pub favicon_hash: Option<String>,
    #[serde(default)]
    pub favicon_mime: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FaviconAsset {
    pub mime: String,
    pub data_b64: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListeningPort {
    pub port: u16,
    pub bind_addr: String,
    #[serde(default)]
    pub bind_addrs: Vec<String>,
    pub pid: u32,
    pub comm: String,
    #[serde(default)]
    pub cmdline: String,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub systemd_unit: Option<String>,
    #[serde(default)]
    pub is_system: bool,
    #[serde(default)]
    pub http: Option<HttpProbeInfo>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveTunnel {
    pub port: u16,
    pub peer_name: String,
    pub peer_id: String,
    pub local_addr: String,
    #[serde(default)]
    pub active_conns: usize,
    #[serde(default)]
    pub total_conns: u64,
    #[serde(default)]
    pub bytes_tx: u64,
    #[serde(default)]
    pub bytes_rx: u64,
    #[serde(default)]
    pub started_at_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum IpcRequest {
    SubscribeTelemetry,
    StartTunnel { peer: String, port: u16 },
    StopTunnel { port: u16 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum IpcResponse {
    Ok,
    Error(String),
    Status(serde_json::Value),
    RemoteClipboard(serde_json::Value),
    Telemetry(TelemetryMessage),
    Tunnels(Vec<ActiveTunnel>),
    TunnelStarted(ActiveTunnel),
    Ports(serde_json::Value),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TelemetryMessage {
    History(HostHistory),
    Tick(HostFrame),
    PeerOffline { name: String, endpoint_id: String },
    Tunnels(Vec<ActiveTunnel>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostHistory {
    pub host_name: String,
    pub endpoint_id: String,
    pub is_local: bool,
    pub mdns_lan: bool,
    pub samples: Vec<TelemetrySample>,
    pub processes: Vec<ProcessSample>,
    #[serde(default)]
    pub ports: Vec<ListeningPort>,
    #[serde(default)]
    pub favicons: HashMap<String, FaviconAsset>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostFrame {
    pub host_name: String,
    pub endpoint_id: String,
    pub is_local: bool,
    pub mdns_lan: bool,
    pub sample: TelemetrySample,
    pub processes: Vec<ProcessSample>,
    #[serde(default)]
    pub ports: Vec<ListeningPort>,
    #[serde(default)]
    pub new_favicons: HashMap<String, FaviconAsset>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct ThermalState {
    pub timestamp_ms: u64,
    pub duty_pct: u8,
    pub target_duty_pct: f32,
    pub fan_rpm: u32,
    pub power_watts: f32,
    pub power_ema_w: f32,
    pub power_duty_pct: f32,
    pub psu_est_c: f32,
    pub psu_floor_duty_pct: f32,
    pub thermal_duty_pct: f32,
    pub ambient_c: f32,
    pub vrm_c: f32,
    pub die_c: f32,
    pub reason: String,
    pub emergency: bool,
    pub rgb_r: u8,
    pub rgb_g: u8,
    pub rgb_b: u8,
    #[serde(default)]
    pub rgb_mode: String,
    #[serde(default)]
    pub rgb_work: f32,
    #[serde(default)]
    pub error_heat: f32,
    #[serde(default)]
    pub red_blend: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TelemetrySample {
    pub timestamp_ms: u64,
    pub cpu_percent: f32,
    pub per_core_percent: Vec<f32>,
    pub cpu_temp_c: Option<f32>,
    pub mem_total_bytes: u64,
    pub mem_available_bytes: u64,
    pub mem_app_bytes: u64,
    pub mem_cache_bytes: u64,
    pub swap_total_bytes: u64,
    pub swap_used_bytes: u64,
    pub mem_pressure_some_avg10: f32,
    pub mem_pressure_full_avg10: f32,
    pub gtt_used_bytes: u64,
    pub gtt_total_bytes: u64,
    pub vram_used_bytes: u64,
    pub vram_total_bytes: u64,
    pub gpu_busy_percent: Option<f32>,
    pub gpu_power_watts: Option<f32>,
    pub gpu_temp_c: Option<f32>,
    pub disk_read_bps: u64,
    pub disk_write_bps: u64,
    pub net_rx_bps: u64,
    pub net_tx_bps: u64,
    pub root_free_bytes: u64,
    pub root_total_bytes: u64,
    pub battery_percent: Option<f32>,
    pub battery_watts: Option<f32>,
    pub battery_charging: Option<bool>,
    pub active_llm_service: Option<String>,
    pub cache_hits: u64,
    pub cache_bytes_served: u64,
    #[serde(default)]
    pub thermal: Option<ThermalState>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessSample {
    pub pid: u32,
    pub name: String,
    #[serde(default)]
    pub cmdline: String,
    pub cpu_percent: f32,
    pub gpu_percent: f32,
    pub rss_bytes: u64,
    pub gtt_bytes: u64,
    pub vram_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct HostState {
    pub host_name: String,
    pub endpoint_id: String,
    pub is_local: bool,
    pub mdns_lan: bool,
    pub online: bool,
    pub samples: VecDeque<TelemetrySample>,
    pub processes: Vec<ProcessSample>,
    pub ports: Vec<ListeningPort>,
}

impl HostState {
    pub fn latest(&self) -> Option<&TelemetrySample> {
        self.samples.back()
    }
}

#[derive(Debug, Default)]
pub struct FleetState {
    pub connected: bool,
    pub last_error: Option<String>,
    pub hosts: BTreeMap<String, HostState>,
    pub tunnels: Vec<ActiveTunnel>,
    pub favicons: HashMap<String, FaviconAsset>,
    pub revision: u64,
}

impl FleetState {
    pub fn apply(&mut self, msg: TelemetryMessage) {
        self.connected = true;
        self.last_error = None;
        self.revision = self.revision.wrapping_add(1);

        match msg {
            TelemetryMessage::History(h) => {
                for (hash, asset) in h.favicons {
                    self.favicons.insert(hash, asset);
                }
                let mut ring = VecDeque::with_capacity(MAX_RING);
                for s in h.samples {
                    if ring.len() >= MAX_RING {
                        ring.pop_front();
                    }
                    ring.push_back(s);
                }
                self.hosts.insert(
                    h.endpoint_id.clone(),
                    HostState {
                        host_name: h.host_name,
                        endpoint_id: h.endpoint_id,
                        is_local: h.is_local,
                        mdns_lan: h.mdns_lan,
                        online: true,
                        samples: ring,
                        processes: h.processes,
                        ports: h.ports,
                    },
                );
            }
            TelemetryMessage::Tick(f) => {
                for (hash, asset) in f.new_favicons {
                    self.favicons.insert(hash, asset);
                }
                let entry = self
                    .hosts
                    .entry(f.endpoint_id.clone())
                    .or_insert_with(|| HostState {
                        host_name: f.host_name.clone(),
                        endpoint_id: f.endpoint_id.clone(),
                        is_local: f.is_local,
                        mdns_lan: f.mdns_lan,
                        online: true,
                        samples: VecDeque::with_capacity(MAX_RING),
                        processes: Vec::new(),
                        ports: Vec::new(),
                    });
                entry.host_name = f.host_name;
                entry.is_local = f.is_local;
                entry.mdns_lan = f.mdns_lan;
                entry.online = true;
                if entry.samples.len() >= MAX_RING {
                    entry.samples.pop_front();
                }
                entry.samples.push_back(f.sample);
                entry.processes = f.processes;
                entry.ports = f.ports;
            }
            TelemetryMessage::PeerOffline { name, endpoint_id } => {
                let entry = self
                    .hosts
                    .entry(endpoint_id.clone())
                    .or_insert_with(|| HostState {
                        host_name: name.clone(),
                        endpoint_id,
                        is_local: false,
                        mdns_lan: false,
                        online: false,
                        samples: VecDeque::new(),
                        processes: Vec::new(),
                        ports: Vec::new(),
                    });
                entry.online = false;
                entry.mdns_lan = false;
                entry.ports.clear();
            }
            TelemetryMessage::Tunnels(list) => {
                self.tunnels = list;
            }
        }
    }
}

pub fn spawn_ipc_reader(socket_path: PathBuf, state: Arc<Mutex<FleetState>>) {
    std::thread::spawn(move || loop {
        match read_loop(&socket_path, &state) {
            Ok(()) => {}
            Err(err) => {
                if let Ok(mut s) = state.lock() {
                    s.connected = false;
                    s.last_error = Some(err.to_string());
                    s.revision = s.revision.wrapping_add(1);
                }
            }
        }
        std::thread::sleep(Duration::from_secs(2));
    });
}

fn read_loop(socket_path: &PathBuf, state: &Arc<Mutex<FleetState>>) -> Result<()> {
    let mut stream = UnixStream::connect(socket_path)?;
    write_json_sync(&mut stream, &IpcRequest::SubscribeTelemetry)?;
    loop {
        let resp: IpcResponse = read_json_sync(&mut stream)?;
        if let IpcResponse::Telemetry(msg) = resp {
            if let Ok(mut s) = state.lock() {
                s.apply(msg);
            }
        }
    }
}

pub fn ipc_start_tunnel(socket_path: &Path, peer: String, port: u16) -> Result<ActiveTunnel> {
    let mut stream = UnixStream::connect(socket_path)?;
    stream.set_read_timeout(Some(Duration::from_secs(8)))?;
    stream.set_write_timeout(Some(Duration::from_secs(3)))?;
    write_json_sync(&mut stream, &IpcRequest::StartTunnel { peer, port })?;
    match read_json_sync::<_, IpcResponse>(&mut stream)? {
        IpcResponse::TunnelStarted(t) => Ok(t),
        IpcResponse::Error(msg) => bail!("{msg}"),
        other => bail!("unexpected IPC response: {other:?}"),
    }
}

pub fn ipc_stop_tunnel(socket_path: &Path, port: u16) -> Result<()> {
    let mut stream = UnixStream::connect(socket_path)?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.set_write_timeout(Some(Duration::from_secs(3)))?;
    write_json_sync(&mut stream, &IpcRequest::StopTunnel { port })?;
    match read_json_sync::<_, IpcResponse>(&mut stream)? {
        IpcResponse::Ok => Ok(()),
        IpcResponse::Error(msg) => bail!("{msg}"),
        other => bail!("unexpected IPC response: {other:?}"),
    }
}

fn write_json_sync<W: Write, T: Serialize>(w: &mut W, value: &T) -> Result<()> {
    let payload = serde_json::to_vec(value)?;
    let len: u32 = payload.len().try_into()?;
    w.write_all(&len.to_be_bytes())?;
    w.write_all(&payload)?;
    w.flush()?;
    Ok(())
}

fn read_json_sync<R: Read, T: for<'de> Deserialize<'de>>(r: &mut R) -> Result<T> {
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf)?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if len > MAX_FRAME {
        bail!("IPC frame {len} exceeds limit");
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(serde_json::from_slice(&buf)?)
}

pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    let b = bytes as f64;
    if bytes == 0 {
        "0 B".to_string()
    } else if b >= GIB {
        format!("{:.1} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.0} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.0} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

pub fn format_rate(bps: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bps as f64;
    if b >= GB {
        format!("{:.2} GiB/s", b / GB)
    } else if b >= MB {
        format!("{:.1} MiB/s", b / MB)
    } else if b >= KB {
        format!("{:.0} KiB/s", b / KB)
    } else {
        format!("{bps} B/s")
    }
}
