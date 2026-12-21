use std::collections::HashMap;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

pub const NIX_CACHE_ALPN: &[u8] = b"/flock/nix-cache/1";
pub const CLIPBOARD_ALPN: &[u8] = b"/flock/clipboard/1";
pub const TELEMETRY_ALPN: &[u8] = b"/flock/telemetry/1";
pub const PORT_FORWARD_ALPN: &[u8] = b"/flock/port-forward/1";

pub const MAX_CONTROL_FRAME: usize = 64 * 1024;
pub const MAX_TELEMETRY_FRAME: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheRequest {
    pub method: String,
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheResponseHead {
    pub status: u16,
    pub content_type: Option<String>,
    pub content_encoding: Option<String>,
    pub content_length: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClipboardMeta {
    pub origin: String,
    pub sha256: String,
    pub mime: String,
    pub size: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PortForwardRequest {
    pub port: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum PortForwardResponse {
    Ok,
    Error(String),
}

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
pub struct HostPortsSnapshot {
    pub host_name: String,
    pub endpoint_id: String,
    pub is_local: bool,
    pub online: bool,
    pub ports: Vec<ListeningPort>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum IpcRequest {
    Status,
    SubscribeClipboard,
    PublishClipboard(ClipboardMeta),
    SubscribeTelemetry,
    ListTunnels,
    StartTunnel { peer: String, port: u16 },
    StopTunnel { port: u16 },
    ListPorts,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum IpcResponse {
    Ok,
    Error(String),
    Status(DaemonStatus),
    RemoteClipboard(ClipboardMeta),
    Telemetry(TelemetryMessage),
    Tunnels(Vec<ActiveTunnel>),
    TunnelStarted(ActiveTunnel),
    Ports(Vec<HostPortsSnapshot>),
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
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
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
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub new_favicons: HashMap<String, FaviconAsset>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonStatus {
    pub endpoint_id: String,
    pub cache_listen_addr: String,
    pub peers: Vec<PeerStatus>,
    pub cache: CacheStatsSnapshot,
    pub clipboard_subscribers: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerStatus {
    pub name: String,
    pub id: String,
    pub mdns_lan: bool,
    pub connected_cache: bool,
    pub in_backoff: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CacheStatsSnapshot {
    pub requests: u64,
    pub hits: u64,
    pub misses: u64,
    pub peer_errors: u64,
    pub bytes_served: u64,
}

pub async fn write_frame<W: AsyncWrite + Unpin>(writer: &mut W, payload: &[u8]) -> Result<()> {
    let len: u32 = payload
        .len()
        .try_into()
        .map_err(|_| anyhow::anyhow!("frame too large: {} bytes", payload.len()))?;
    writer.write_all(&len.to_be_bytes()).await?;
    writer.write_all(payload).await?;
    Ok(())
}

pub async fn read_frame<R: AsyncRead + Unpin>(reader: &mut R, max_len: usize) -> Result<Vec<u8>> {
    let mut len_buf = [0u8; 4];
    reader.read_exact(&mut len_buf).await?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if len > max_len {
        bail!("frame size {len} exceeds limit {max_len}");
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).await?;
    Ok(buf)
}

pub async fn write_json<W: AsyncWrite + Unpin, T: Serialize>(
    writer: &mut W,
    value: &T,
) -> Result<()> {
    let bytes = serde_json::to_vec(value)?;
    write_frame(writer, &bytes).await
}

pub async fn read_json<R: AsyncRead + Unpin, T: for<'de> Deserialize<'de>>(
    reader: &mut R,
) -> Result<T> {
    read_json_max(reader, MAX_CONTROL_FRAME).await
}

pub async fn read_json_max<R: AsyncRead + Unpin, T: for<'de> Deserialize<'de>>(
    reader: &mut R,
    max_len: usize,
) -> Result<T> {
    let bytes = read_frame(reader, max_len).await?;
    Ok(serde_json::from_slice(&bytes)?)
}

/// Only allow Nix binary cache paths so a peer can never probe arbitrary Harmonia endpoints.
/// Harmonia 3 serves NARs at `/nar/<narhash>.nar?hash=<32-char-store-hash>`, so that exact
/// query parameter is permitted on `/nar/` paths only.
pub fn is_allowed_cache_path(path: &str) -> bool {
    if path.is_empty()
        || !path.starts_with('/')
        || path.contains("..")
        || path.contains('#')
        || path.contains('\\')
        || path.bytes().any(|b| b.is_ascii_control())
    {
        return false;
    }

    let (path_only, query) = match path.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (path, None),
    };

    if path_only == "/nix-cache-info" {
        return query.is_none();
    }
    if let Some(rest) = path_only.strip_prefix('/')
        && let Some(hash) = rest.strip_suffix(".narinfo")
    {
        return query.is_none() && hash.len() == 32 && hash.bytes().all(is_nixbase32);
    }
    if let Some(rest) = path_only.strip_prefix("/nar/") {
        let valid_name = !rest.is_empty()
            && !rest.contains('/')
            && rest
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'));
        let valid_query = match query {
            None => true,
            Some(q) => q
                .strip_prefix("hash=")
                .is_some_and(|h| h.len() == 32 && h.bytes().all(is_nixbase32)),
        };
        return valid_name && valid_query;
    }
    if let Some(rest) = path_only.strip_prefix("/realisations/") {
        return query.is_none()
            && !rest.is_empty()
            && !rest.contains('/')
            && rest.ends_with(".doi")
            && rest
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b'!' | b':'));
    }

    false
}

fn is_nixbase32(b: u8) -> bool {
    matches!(
        b,
        b'0'..=b'9' | b'a'..=b'd' | b'f'..=b'n' | b'p'..=b's' | b'v'..=b'z'
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_path_validation() {
        assert!(is_allowed_cache_path("/nix-cache-info"));
        assert!(is_allowed_cache_path(
            "/0123456789abcdfghijklmnpqrsvwxyz.narinfo"
        ));
        assert!(is_allowed_cache_path("/nar/0123abcd.nar.zst"));
        assert!(is_allowed_cache_path(
            "/nar/0123abcd.nar?hash=0123456789abcdfghijklmnpqrsvwxyz"
        ));
        assert!(is_allowed_cache_path("/realisations/sha256:abcd!out.doi"));

        assert!(!is_allowed_cache_path("/"));
        assert!(!is_allowed_cache_path("/etc/passwd"));
        assert!(!is_allowed_cache_path("/nar/../etc/passwd"));
        assert!(!is_allowed_cache_path("/nar/sub/file.nar"));
        assert!(!is_allowed_cache_path("/nar/0123abcd.nar?foo=bar"));
        assert!(!is_allowed_cache_path("/nar/0123abcd.nar?hash=short"));
        assert!(!is_allowed_cache_path(
            "/nar/0123abcd.nar?hash=0123456789abcdfghijklmnpqrsvwxyz&extra=1"
        ));
        assert!(!is_allowed_cache_path("/short.narinfo"));
        assert!(!is_allowed_cache_path("/nix-cache-info?foo=bar"));
        // 'e', 'o', 't', 'u' are excluded from nixbase32
        assert!(!is_allowed_cache_path(
            "/eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee.narinfo"
        ));
    }
}
