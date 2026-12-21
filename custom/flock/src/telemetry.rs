use std::{
    collections::{HashMap, HashSet, VecDeque},
    fs,
    path::Path,
    sync::{Arc, RwLock},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use anyhow::Result;
use iroh::{
    endpoint::Connection,
    protocol::{AcceptError, ProtocolHandler},
};
use tokio::sync::{broadcast, mpsc};
use tracing::{debug, warn};

use crate::{
    nix_cache::CacheStats,
    peers::PeerManager,
    ports::PortRegistry,
    protocol::{
        HostFrame, HostHistory, HostPortsSnapshot, MAX_TELEMETRY_FRAME, ProcessSample,
        TELEMETRY_ALPN, TelemetryMessage, TelemetrySample, ThermalState, read_json_max, write_json,
    },
    tunnels::TunnelManager,
};

const RING_CAPACITY: usize = 900; // 15 minutes at 1 Hz
const MAX_PROCESSES: usize = 80;

pub struct TelemetryHub {
    host_name: String,
    peers: Arc<PeerManager>,
    cache_stats: Arc<CacheStats>,
    ports: Arc<PortRegistry>,
    tunnels: Arc<TunnelManager>,
    ring: RwLock<VecDeque<TelemetrySample>>,
    latest_processes: RwLock<Vec<ProcessSample>>,
    tx: broadcast::Sender<HostFrame>,
}

impl TelemetryHub {
    pub fn new(
        peers: Arc<PeerManager>,
        cache_stats: Arc<CacheStats>,
        ports: Arc<PortRegistry>,
        tunnels: Arc<TunnelManager>,
    ) -> Self {
        let host_name = fs::read_to_string("/etc/hostname")
            .or_else(|_| fs::read_to_string("/proc/sys/kernel/hostname"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "unknown".to_string());
        let (tx, _) = broadcast::channel(32);
        Self {
            host_name,
            peers,
            cache_stats,
            ports,
            tunnels,
            ring: RwLock::new(VecDeque::with_capacity(RING_CAPACITY)),
            latest_processes: RwLock::new(Vec::new()),
            tx,
        }
    }

    pub fn spawn_collector(self: &Arc<Self>) {
        let hub = self.clone();
        tokio::spawn(async move {
            let mut collector = LocalCollector::new();
            let mut ticker = tokio::time::interval(Duration::from_secs(1));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            let mut tick_idx: u64 = 0;
            loop {
                ticker.tick().await;
                let cache_snap = hub.cache_stats.snapshot();
                let (sample, processes) = tokio::task::block_in_place(|| {
                    collector.sample(cache_snap.hits, cache_snap.bytes_served)
                });
                let (ports, new_favicons) = if tick_idx % 2 == 0 {
                    let excluded = hub.tunnels.active_ports();
                    tokio::task::block_in_place(|| hub.ports.scan_and_refresh(&excluded))
                } else {
                    (hub.ports.latest_ports(), HashMap::new())
                };
                tick_idx = tick_idx.wrapping_add(1);
                {
                    let mut ring = hub.ring.write().unwrap();
                    if ring.len() >= RING_CAPACITY {
                        ring.pop_front();
                    }
                    ring.push_back(sample.clone());
                }
                *hub.latest_processes.write().unwrap() = processes.clone();

                let frame = HostFrame {
                    host_name: hub.host_name.clone(),
                    endpoint_id: hub.peers.local_id().to_string(),
                    is_local: true,
                    mdns_lan: false,
                    sample,
                    processes,
                    ports,
                    new_favicons,
                };
                let _ = hub.tx.send(frame);
            }
        });
    }

    pub fn local_history(&self) -> HostHistory {
        HostHistory {
            host_name: self.host_name.clone(),
            endpoint_id: self.peers.local_id().to_string(),
            is_local: true,
            mdns_lan: false,
            samples: self.ring.read().unwrap().iter().cloned().collect(),
            processes: self.latest_processes.read().unwrap().clone(),
            ports: self.ports.latest_ports(),
            favicons: self.ports.active_favicons(),
        }
    }

    /// Snapshot of listening ports on this machine and all currently reachable peers (used by `flock ports`).
    pub async fn fleet_ports_snapshot(&self) -> Vec<HostPortsSnapshot> {
        let excluded = self.tunnels.active_ports();
        let (local_ports, _) = tokio::task::block_in_place(|| self.ports.scan_and_refresh(&excluded));
        let mut out = vec![HostPortsSnapshot {
            host_name: self.host_name.clone(),
            endpoint_id: self.peers.local_id().to_string(),
            is_local: true,
            online: true,
            ports: local_ports,
        }];

        let mut tasks = Vec::new();
        for peer_id in self.peers.ordered_peers() {
            let peers = self.peers.clone();
            let peer_name = peers.peer_name(&peer_id);
            tasks.push(tokio::spawn(async move {
                match fetch_peer_ports_once(&peers, peer_id).await {
                    Ok((host_name, ports)) => HostPortsSnapshot {
                        host_name,
                        endpoint_id: peer_id.to_string(),
                        is_local: false,
                        online: true,
                        ports,
                    },
                    Err(_) => HostPortsSnapshot {
                        host_name: peer_name,
                        endpoint_id: peer_id.to_string(),
                        is_local: false,
                        online: false,
                        ports: Vec::new(),
                    },
                }
            }));
        }

        for t in tasks {
            if let Ok(snap) = t.await {
                out.push(snap);
            }
        }
        out
    }

    pub fn subscribe_local(&self) -> broadcast::Receiver<HostFrame> {
        self.tx.subscribe()
    }

    /// Streams local + on-demand remote peer telemetry and active tunnel updates into `out_tx` until `out_tx` closes.
    pub fn spawn_fleet_stream(self: &Arc<Self>, out_tx: mpsc::Sender<TelemetryMessage>) {
        // Send initial active tunnels snapshot and stream live tunnel updates
        // (plus 1 Hz byte-counter refreshes while any tunnel is active).
        let tunnels = self.tunnels.clone();
        let tunnel_tx = out_tx.clone();
        tokio::spawn(async move {
            let mut rx = tunnels.subscribe();
            let mut last_sent = tunnels.list();
            if tunnel_tx
                .send(TelemetryMessage::Tunnels(last_sent.clone()))
                .await
                .is_err()
            {
                return;
            }
            let mut stats_tick = tokio::time::interval(Duration::from_secs(1));
            stats_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    _ = tunnel_tx.closed() => break,
                    res = rx.recv() => {
                        match res {
                            Ok(list) => {
                                last_sent = list.clone();
                                if tunnel_tx.send(TelemetryMessage::Tunnels(list)).await.is_err() {
                                    break;
                                }
                            }
                            Err(broadcast::error::RecvError::Lagged(_)) => {
                                let list = tunnels.list();
                                last_sent = list.clone();
                                if tunnel_tx.send(TelemetryMessage::Tunnels(list)).await.is_err() {
                                    break;
                                }
                            }
                            Err(broadcast::error::RecvError::Closed) => break,
                        }
                    }
                    _ = stats_tick.tick() => {
                        if !last_sent.is_empty() {
                            let list = tunnels.list();
                            if list != last_sent {
                                last_sent = list.clone();
                                if tunnel_tx.send(TelemetryMessage::Tunnels(list)).await.is_err() {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        });

        // Send local history immediately, then live local ticks.
        let hub = self.clone();
        let local_tx = out_tx.clone();
        tokio::spawn(async move {
            let mut rx = hub.subscribe_local();
            if local_tx
                .send(TelemetryMessage::History(hub.local_history()))
                .await
                .is_err()
            {
                return;
            }
            loop {
                match rx.recv().await {
                    Ok(frame) => {
                        if local_tx.send(TelemetryMessage::Tick(frame)).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        });

        // For each configured peer, open an on-demand /flock/telemetry/1 stream while UI is open.
        for peer_id in self.peers.ordered_peers() {
            let peers = self.peers.clone();
            let peer_tx = out_tx.clone();
            tokio::spawn(async move {
                let peer_name = peers.peer_name(&peer_id);
                let mut sent_offline = false;
                loop {
                    if peer_tx.is_closed() {
                        break;
                    }
                    match stream_peer_telemetry(&peers, peer_id, &peer_tx).await {
                        Ok(()) => {
                            sent_offline = false;
                        }
                        Err(err) => {
                            debug!(peer = %peer_name, %err, "peer telemetry disconnected");
                            if !sent_offline {
                                let _ = peer_tx
                                    .send(TelemetryMessage::PeerOffline {
                                        name: peer_name.clone(),
                                        endpoint_id: peer_id.to_string(),
                                    })
                                    .await;
                                sent_offline = true;
                            }
                        }
                    }
                    tokio::select! {
                        _ = peer_tx.closed() => break,
                        _ = tokio::time::sleep(Duration::from_secs(3)) => {}
                    }
                }
            });
        }
    }
}

async fn fetch_peer_ports_once(
    peers: &PeerManager,
    peer_id: iroh::EndpointId,
) -> Result<(String, Vec<crate::protocol::ListeningPort>)> {
    let conn = peers.connect_clipboard(peer_id, TELEMETRY_ALPN).await?;
    let (mut send, mut recv) = match conn.open_bi().await {
        Ok(pair) => pair,
        Err(err) => {
            peers.invalidate(peer_id, TELEMETRY_ALPN);
            return Err(err.into());
        }
    };
    let _ = send.finish();
    let msg: TelemetryMessage =
        tokio::time::timeout(Duration::from_secs(2), read_json_max(&mut recv, MAX_TELEMETRY_FRAME))
            .await??;
    match msg {
        TelemetryMessage::History(h) => Ok((h.host_name, h.ports)),
        TelemetryMessage::Tick(f) => Ok((f.host_name, f.ports)),
        other => anyhow::bail!("unexpected telemetry message: {other:?}"),
    }
}

async fn stream_peer_telemetry(
    peers: &PeerManager,
    peer_id: iroh::EndpointId,
    out_tx: &mpsc::Sender<TelemetryMessage>,
) -> Result<()> {
    let conn = peers.connect_clipboard(peer_id, TELEMETRY_ALPN).await?;
    let (mut send, mut recv) = match conn.open_bi().await {
        Ok(pair) => pair,
        Err(err) => {
            peers.invalidate(peer_id, TELEMETRY_ALPN);
            return Err(err.into());
        }
    };
    let _ = send.finish();

    let is_lan = peers.is_mdns_lan(&peer_id);
    loop {
        let msg: TelemetryMessage = tokio::select! {
            _ = out_tx.closed() => return Ok(()),
            res = read_json_max(&mut recv, MAX_TELEMETRY_FRAME) => res?,
        };
        let patched = match msg {
            TelemetryMessage::History(mut h) => {
                h.is_local = false;
                h.mdns_lan = peers.is_mdns_lan(&peer_id) || is_lan;
                TelemetryMessage::History(h)
            }
            TelemetryMessage::Tick(mut f) => {
                f.is_local = false;
                f.mdns_lan = peers.is_mdns_lan(&peer_id);
                TelemetryMessage::Tick(f)
            }
            other => other,
        };
        if out_tx.send(patched).await.is_err() {
            return Ok(());
        }
    }
}

#[derive(Clone)]
pub struct TelemetryHandler {
    peers: Arc<PeerManager>,
    hub: Arc<TelemetryHub>,
}

impl std::fmt::Debug for TelemetryHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TelemetryHandler").finish()
    }
}

impl TelemetryHandler {
    pub fn new(peers: Arc<PeerManager>, hub: Arc<TelemetryHub>) -> Self {
        Self { peers, hub }
    }
}

impl ProtocolHandler for TelemetryHandler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        let remote = connection.remote_id();
        if !self.peers.is_allowed(&remote) {
            warn!(id = %remote.fmt_short(), "rejected unauthorized telemetry peer");
            connection.close(1u32.into(), b"unauthorized");
            return Ok(());
        }

        loop {
            let (mut send, _recv) = match connection.accept_bi().await {
                Ok(pair) => pair,
                Err(_) => break,
            };
            let hub = self.hub.clone();
            tokio::spawn(async move {
                let mut rx = hub.subscribe_local();
                let history = TelemetryMessage::History(hub.local_history());
                if write_json(&mut send, &history).await.is_err() {
                    return;
                }
                loop {
                    match rx.recv().await {
                        Ok(frame) => {
                            if write_json(&mut send, &TelemetryMessage::Tick(frame))
                                .await
                                .is_err()
                            {
                                break;
                            }
                        }
                        Err(broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(broadcast::error::RecvError::Closed) => break,
                    }
                }
                let _ = send.finish();
            });
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Local Linux / Strix Halo telemetry collector
// ---------------------------------------------------------------------------

struct CpuTotals {
    total: u64,
    idle: u64,
}

struct PrevProc {
    cpu_ticks: u64,
    gpu_ns: u64,
}

struct LocalCollector {
    prev_total_cpu: Option<CpuTotals>,
    prev_cores: Vec<CpuTotals>,
    prev_disk: Option<(u64, u64)>,
    prev_net: Option<(u64, u64)>,
    prev_procs: HashMap<u32, PrevProc>,
    prev_time: Option<std::time::Instant>,
    drm_card_dir: Option<std::path::PathBuf>,
    cpu_temp_path: Option<std::path::PathBuf>,
    gpu_temp_path: Option<std::path::PathBuf>,
    gpu_power_path: Option<std::path::PathBuf>,
    clk_tck: f64,
    page_size: u64,
    num_cpus: f64,
}

impl LocalCollector {
    fn new() -> Self {
        let drm_card_dir = find_amdgpu_card();
        let cpu_temp_path = find_hwmon_sensor(&["k10temp", "coretemp", "zenpower"], "temp1_input");
        let gpu_temp_path = drm_card_dir
            .as_deref()
            .and_then(|d| find_card_hwmon_file(d, "temp1_input"))
            .or_else(|| find_hwmon_sensor(&["amdgpu"], "temp1_input"));
        let gpu_power_path = drm_card_dir
            .as_deref()
            .and_then(|d| {
                find_card_hwmon_file(d, "power1_average")
                    .or_else(|| find_card_hwmon_file(d, "power1_input"))
            })
            .or_else(|| find_hwmon_sensor(&["amdgpu"], "power1_average"));

        let num_cpus = std::thread::available_parallelism()
            .map(|n| n.get() as f64)
            .unwrap_or(1.0);

        Self {
            prev_total_cpu: None,
            prev_cores: Vec::new(),
            prev_disk: None,
            prev_net: None,
            prev_procs: HashMap::new(),
            prev_time: None,
            drm_card_dir,
            cpu_temp_path,
            gpu_temp_path,
            gpu_power_path,
            clk_tck: 100.0,
            page_size: 4096,
            num_cpus,
        }
    }

    fn sample(&mut self, cache_hits: u64, cache_bytes_served: u64) -> (TelemetrySample, Vec<ProcessSample>) {
        let now = std::time::Instant::now();
        let dt_secs = self
            .prev_time
            .map(|t| now.duration_since(t).as_secs_f64().max(0.1))
            .unwrap_or(1.0);
        self.prev_time = Some(now);

        let timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        let (cpu_percent, per_core_percent) = self.read_cpu();
        let (disk_read_bps, disk_write_bps) = self.read_disk(dt_secs);
        let (net_rx_bps, net_tx_bps) = self.read_net(dt_secs);
        let (gtt_used, gtt_total, vram_used, vram_total, gpu_busy) = self.read_gpu();
        let mem = read_meminfo(gtt_used);
        let (psi_some, psi_full) = read_mem_psi();
        let (root_free, root_total) = read_root_fs();
        let (battery_percent, battery_watts, battery_charging) = read_battery();

        let cpu_temp_c = self
            .cpu_temp_path
            .as_deref()
            .and_then(read_u64_file)
            .map(|mc| mc as f32 / 1000.0);
        let gpu_temp_c = self
            .gpu_temp_path
            .as_deref()
            .and_then(read_u64_file)
            .map(|mc| mc as f32 / 1000.0);
        let gpu_power_watts = self
            .gpu_power_path
            .as_deref()
            .and_then(read_u64_file)
            .map(|uw| uw as f32 / 1_000_000.0);

        let (processes, active_llm_service) = self.read_processes(dt_secs);
        let thermal = read_fw_thermal_state(timestamp_ms);

        let sample = TelemetrySample {
            timestamp_ms,
            cpu_percent,
            per_core_percent,
            cpu_temp_c,
            mem_total_bytes: mem.total,
            mem_available_bytes: mem.available,
            mem_app_bytes: mem.app_non_gtt,
            mem_cache_bytes: mem.cache,
            swap_total_bytes: mem.swap_total,
            swap_used_bytes: mem.swap_used,
            mem_pressure_some_avg10: psi_some,
            mem_pressure_full_avg10: psi_full,
            gtt_used_bytes: gtt_used,
            gtt_total_bytes: gtt_total,
            vram_used_bytes: vram_used,
            vram_total_bytes: vram_total,
            gpu_busy_percent: gpu_busy,
            gpu_power_watts,
            gpu_temp_c,
            disk_read_bps,
            disk_write_bps,
            net_rx_bps,
            net_tx_bps,
            root_free_bytes: root_free,
            root_total_bytes: root_total,
            battery_percent,
            battery_watts,
            battery_charging,
            active_llm_service,
            cache_hits,
            cache_bytes_served,
            thermal,
        };
        (sample, processes)
    }

    fn read_cpu(&mut self) -> (f32, Vec<f32>) {
        let Ok(raw) = fs::read_to_string("/proc/stat") else {
            return (0.0, Vec::new());
        };
        let mut total_now = None;
        let mut cores_now = Vec::new();
        for line in raw.lines() {
            if let Some(rest) = line.strip_prefix("cpu ") {
                total_now = parse_cpu_line(rest);
            } else if line.starts_with("cpu") {
                if let Some((_, rest)) = line.split_once(' ')
                    && let Some(c) = parse_cpu_line(rest)
                {
                    cores_now.push(c);
                }
            } else {
                break;
            }
        }

        let total_pct = match (&self.prev_total_cpu, &total_now) {
            (Some(prev), Some(curr)) => cpu_delta_pct(prev, curr),
            _ => 0.0,
        };
        let core_pcts: Vec<f32> = cores_now
            .iter()
            .enumerate()
            .map(|(i, curr)| {
                self.prev_cores
                    .get(i)
                    .map(|prev| cpu_delta_pct(prev, curr))
                    .unwrap_or(0.0)
            })
            .collect();

        self.prev_total_cpu = total_now;
        self.prev_cores = cores_now;
        (total_pct, core_pcts)
    }

    fn read_disk(&mut self, dt_secs: f64) -> (u64, u64) {
        let Ok(raw) = fs::read_to_string("/proc/diskstats") else {
            return (0, 0);
        };
        let mut read_sectors = 0u64;
        let mut write_sectors = 0u64;
        for line in raw.lines() {
            let cols: Vec<&str> = line.split_whitespace().collect();
            if cols.len() < 10 {
                continue;
            }
            let dev = cols[2];
            // Whole block devices only (nvme0n1, sda, vda) to avoid double-counting partitions.
            let is_whole = (dev.starts_with("nvme") && !dev.contains('p'))
                || (dev.starts_with("sd") && dev.len() == 3)
                || (dev.starts_with("vd") && dev.len() == 3);
            if !is_whole {
                continue;
            }
            read_sectors = read_sectors.saturating_add(cols[5].parse::<u64>().unwrap_or(0));
            write_sectors = write_sectors.saturating_add(cols[9].parse::<u64>().unwrap_or(0));
        }
        let rates = match self.prev_disk {
            Some((pr, pw)) => (
                ((read_sectors.saturating_sub(pr) * 512) as f64 / dt_secs) as u64,
                ((write_sectors.saturating_sub(pw) * 512) as f64 / dt_secs) as u64,
            ),
            None => (0, 0),
        };
        self.prev_disk = Some((read_sectors, write_sectors));
        rates
    }

    fn read_net(&mut self, dt_secs: f64) -> (u64, u64) {
        let Ok(raw) = fs::read_to_string("/proc/net/dev") else {
            return (0, 0);
        };
        let mut rx = 0u64;
        let mut tx = 0u64;
        for line in raw.lines().skip(2) {
            let Some((iface, rest)) = line.split_once(':') else {
                continue;
            };
            let iface = iface.trim();
            if iface == "lo" || iface.starts_with("veth") || iface.starts_with("docker") || iface.starts_with("podman") {
                continue;
            }
            let cols: Vec<&str> = rest.split_whitespace().collect();
            if cols.len() >= 9 {
                rx = rx.saturating_add(cols[0].parse::<u64>().unwrap_or(0));
                tx = tx.saturating_add(cols[8].parse::<u64>().unwrap_or(0));
            }
        }
        let rates = match self.prev_net {
            Some((prx, ptx)) => (
                (rx.saturating_sub(prx) as f64 / dt_secs) as u64,
                (tx.saturating_sub(ptx) as f64 / dt_secs) as u64,
            ),
            None => (0, 0),
        };
        self.prev_net = Some((rx, tx));
        rates
    }

    fn read_gpu(&self) -> (u64, u64, u64, u64, Option<f32>) {
        let Some(card) = self.drm_card_dir.as_deref() else {
            return (0, 0, 0, 0, None);
        };
        let gtt_used = read_u64_file(&card.join("mem_info_gtt_used")).unwrap_or(0);
        let gtt_total = read_u64_file(&card.join("mem_info_gtt_total")).unwrap_or(0);
        let vram_used = read_u64_file(&card.join("mem_info_vram_used")).unwrap_or(0);
        let vram_total = read_u64_file(&card.join("mem_info_vram_total")).unwrap_or(0);
        let busy = read_u64_file(&card.join("gpu_busy_percent")).map(|v| v as f32);
        (gtt_used, gtt_total, vram_used, vram_total, busy)
    }

    fn read_processes(&mut self, dt_secs: f64) -> (Vec<ProcessSample>, Option<String>) {
        let Ok(entries) = fs::read_dir("/proc") else {
            return (Vec::new(), None);
        };
        let mut next_prev = HashMap::new();
        let mut list = Vec::new();
        let mut active_llm = None;

        for entry in entries.flatten() {
            let name_os = entry.file_name();
            let Some(pid_str) = name_os.to_str() else {
                continue;
            };
            let Ok(pid) = pid_str.parse::<u32>() else {
                continue;
            };
            let pdir = entry.path();
            let Ok(stat_raw) = fs::read_to_string(pdir.join("stat")) else {
                continue;
            };
            let Some((comm, cpu_ticks, rss_pages)) = parse_proc_stat(&stat_raw) else {
                continue;
            };

            if comm.contains("gufo") {
                active_llm = Some("gufo".to_string());
            } else if comm.contains("llama-server") && active_llm.is_none() {
                active_llm = Some("llama-server".to_string());
            }

            let rss_bytes = rss_pages.saturating_mul(self.page_size);
            let (gtt_bytes, vram_bytes, gpu_ns) = read_proc_drm_fdinfo(&pdir.join("fdinfo"));

            let (cpu_percent, gpu_percent) = match self.prev_procs.get(&pid) {
                Some(prev) => {
                    let d_cpu = cpu_ticks.saturating_sub(prev.cpu_ticks) as f64;
                    let cpu_pct = ((d_cpu / self.clk_tck) / dt_secs * 100.0)
                        .clamp(0.0, 100.0 * self.num_cpus) as f32;
                    let d_gpu = gpu_ns.saturating_sub(prev.gpu_ns) as f64;
                    let gpu_pct = ((d_gpu / 1e9) / dt_secs * 100.0).clamp(0.0, 100.0) as f32;
                    (cpu_pct, gpu_pct)
                }
                None => (0.0, 0.0),
            };

            next_prev.insert(pid, PrevProc { cpu_ticks, gpu_ns });

            if rss_bytes == 0 && gtt_bytes == 0 && vram_bytes == 0 && cpu_percent < 0.1 {
                continue;
            }

            list.push(ProcessSample {
                pid,
                name: comm,
                cmdline: String::new(),
                cpu_percent,
                gpu_percent,
                rss_bytes,
                gtt_bytes,
                vram_bytes,
            });
        }

        self.prev_procs = next_prev;

        // Keep top N processes prioritized by GTT, RSS, and CPU/GPU activity.
        list.sort_by(|a, b| {
            let score = |p: &ProcessSample| {
                p.gtt_bytes
                    .saturating_add(p.vram_bytes)
                    .saturating_add(p.rss_bytes)
                    .saturating_add((p.cpu_percent as u64) * 8 * 1024 * 1024)
                    .saturating_add((p.gpu_percent as u64) * 16 * 1024 * 1024)
            };
            score(b).cmp(&score(a))
        });
        list.truncate(MAX_PROCESSES);

        for proc in &mut list {
            proc.cmdline = read_proc_cmdline(proc.pid);
        }

        (list, active_llm)
    }
}

struct MemBreakdown {
    total: u64,
    available: u64,
    cache: u64,
    app_non_gtt: u64,
    swap_total: u64,
    swap_used: u64,
}

fn read_meminfo(gtt_used: u64) -> MemBreakdown {
    let Ok(raw) = fs::read_to_string("/proc/meminfo") else {
        return MemBreakdown {
            total: 0,
            available: 0,
            cache: 0,
            app_non_gtt: 0,
            swap_total: 0,
            swap_used: 0,
        };
    };
    let mut vals = HashMap::new();
    for line in raw.lines() {
        if let Some((k, rest)) = line.split_once(':')
            && let Some(num_str) = rest.split_whitespace().next()
            && let Ok(kb) = num_str.parse::<u64>()
        {
            vals.insert(k, kb * 1024);
        }
    }
    let total = *vals.get("MemTotal").unwrap_or(&0);
    let free = *vals.get("MemFree").unwrap_or(&0);
    let available = *vals.get("MemAvailable").unwrap_or(&free);
    let buffers = *vals.get("Buffers").unwrap_or(&0);
    let cached = *vals.get("Cached").unwrap_or(&0);
    let sreclaim = *vals.get("SReclaimable").unwrap_or(&0);
    let shmem = *vals.get("Shmem").unwrap_or(&0);
    let swap_total = *vals.get("SwapTotal").unwrap_or(&0);
    let swap_free = *vals.get("SwapFree").unwrap_or(&0);

    let cache = buffers
        .saturating_add(cached)
        .saturating_add(sreclaim)
        .saturating_sub(shmem);
    // Deduplicate GTT-backed system RAM so App RSS + GTT + Cache + Free doesn't double-count.
    let used_minus_cache = total.saturating_sub(free).saturating_sub(cache);
    let app_non_gtt = used_minus_cache.saturating_sub(gtt_used);

    MemBreakdown {
        total,
        available,
        cache,
        app_non_gtt,
        swap_total,
        swap_used: swap_total.saturating_sub(swap_free),
    }
}

fn read_mem_psi() -> (f32, f32) {
    let Ok(raw) = fs::read_to_string("/proc/pressure/memory") else {
        return (0.0, 0.0);
    };
    let mut some = 0.0;
    let mut full = 0.0;
    for line in raw.lines() {
        for part in line.split_whitespace() {
            if let Some(v) = part.strip_prefix("avg10=")
                && let Ok(n) = v.parse::<f32>()
            {
                if line.starts_with("some") {
                    some = n;
                } else if line.starts_with("full") {
                    full = n;
                }
            }
        }
    }
    (some, full)
}

fn read_root_fs() -> (u64, u64) {
    use std::ffi::CString;
    let Ok(path) = CString::new("/") else {
        return (0, 0);
    };
    unsafe {
        let mut st: libc::statvfs = std::mem::zeroed();
        if libc::statvfs(path.as_ptr(), &mut st) == 0 {
            let frsize = st.f_frsize as u64;
            let free = (st.f_bavail as u64).saturating_mul(frsize);
            let total = (st.f_blocks as u64).saturating_mul(frsize);
            return (free, total);
        }
    }
    (0, 0)
}

fn read_fw_thermal_state(now_ms: u64) -> Option<ThermalState> {
    let raw = fs::read_to_string("/run/fw-thermal/state.json").ok()?;
    let st: ThermalState = serde_json::from_str(&raw).ok()?;
    // Ignore stale snapshots if fw-thermal stopped or crashed (>15s old).
    if now_ms.saturating_sub(st.timestamp_ms) > 15_000 {
        return None;
    }
    Some(st)
}

fn read_battery() -> (Option<f32>, Option<f32>, Option<bool>) {
    let Ok(entries) = fs::read_dir("/sys/class/power_supply") else {
        return (None, None, None);
    };
    for entry in entries.flatten() {
        let dir = entry.path();
        let kind = fs::read_to_string(dir.join("type")).unwrap_or_default();
        if kind.trim() != "Battery" {
            continue;
        }
        // Skip peripheral batteries (e.g. Logitech hidpp_battery_*, Bluetooth devices)
        let scope = fs::read_to_string(dir.join("scope")).unwrap_or_default();
        if scope.trim() == "Device" {
            continue;
        }
        let name = entry.file_name();
        let name_str = name.to_str().unwrap_or("");
        if scope.trim() != "System" && !name_str.starts_with("BAT") {
            continue;
        }
        let cap = read_u64_file(&dir.join("capacity")).map(|v| v as f32);
        let power = read_u64_file(&dir.join("power_now")).map(|uw| uw as f32 / 1_000_000.0);
        let status = fs::read_to_string(dir.join("status")).unwrap_or_default();
        let charging = match status.trim() {
            "Charging" => Some(true),
            "Discharging" => Some(false),
            _ => None,
        };
        return (cap, power, charging);
    }
    (None, None, None)
}

fn parse_cpu_line(rest: &str) -> Option<CpuTotals> {
    let nums: Vec<u64> = rest
        .split_whitespace()
        .filter_map(|s| s.parse::<u64>().ok())
        .collect();
    if nums.len() < 4 {
        return None;
    }
    let idle = nums[3].saturating_add(*nums.get(4).unwrap_or(&0));
    let total: u64 = nums.iter().copied().sum();
    Some(CpuTotals { total, idle })
}

fn cpu_delta_pct(prev: &CpuTotals, curr: &CpuTotals) -> f32 {
    let dt = curr.total.saturating_sub(prev.total);
    let di = curr.idle.saturating_sub(prev.idle);
    if dt == 0 {
        return 0.0;
    }
    ((dt.saturating_sub(di)) as f64 / dt as f64 * 100.0).clamp(0.0, 100.0) as f32
}

fn read_proc_cmdline(pid: u32) -> String {
    let Ok(raw) = fs::read(format!("/proc/{pid}/cmdline")) else {
        return String::new();
    };
    let mut parts = raw
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| String::from_utf8_lossy(s));
    let mut out = String::new();
    for part in &mut parts {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&part);
        if out.len() >= 512 {
            out.truncate(512);
            while !out.is_char_boundary(out.len()) {
                out.pop();
            }
            out.push('…');
            break;
        }
    }
    out
}

fn parse_proc_stat(raw: &str) -> Option<(String, u64, u64)> {
    let open = raw.find('(')?;
    let close = raw.rfind(')')?;
    let comm = raw[open + 1..close].to_string();
    let fields: Vec<&str> = raw[close + 2..].split_whitespace().collect();
    // After ')': index 0=state, 11=utime, 12=stime, 21=rss
    if fields.len() <= 21 {
        return None;
    }
    let utime: u64 = fields[11].parse().ok()?;
    let stime: u64 = fields[12].parse().ok()?;
    let rss: u64 = fields[21].parse().ok()?;
    Some((comm, utime.saturating_add(stime), rss))
}

/// Reads amdgpu DRM fdinfo entries for one process, deduplicated by `drm-client-id`.
fn read_proc_drm_fdinfo(fdinfo_dir: &Path) -> (u64, u64, u64) {
    let Ok(entries) = fs::read_dir(fdinfo_dir) else {
        return (0, 0, 0);
    };
    let mut seen_clients = HashSet::new();
    let mut gtt_total = 0u64;
    let mut vram_total = 0u64;
    let mut gpu_ns_total = 0u64;

    for entry in entries.flatten() {
        let Ok(raw) = fs::read_to_string(entry.path()) else {
            continue;
        };
        if !raw.contains("drm-driver:") {
            continue;
        }
        let mut client_id: Option<u64> = None;
        let mut gtt = 0u64;
        let mut vram = 0u64;
        let mut gpu_ns = 0u64;

        for line in raw.lines() {
            let Some((k, v)) = line.split_once(':') else {
                continue;
            };
            let v = v.trim();
            match k {
                "drm-client-id" => client_id = v.parse().ok(),
                "drm-memory-gtt" => gtt = parse_size_unit(v),
                "drm-memory-vram" => vram = parse_size_unit(v),
                "drm-engine-gfx" | "drm-engine-compute" => {
                    gpu_ns = gpu_ns.saturating_add(parse_ns_unit(v));
                }
                _ => {}
            }
        }

        if let Some(cid) = client_id
            && !seen_clients.insert(cid)
        {
            continue;
        }
        gtt_total = gtt_total.saturating_add(gtt);
        vram_total = vram_total.saturating_add(vram);
        gpu_ns_total = gpu_ns_total.saturating_add(gpu_ns);
    }

    (gtt_total, vram_total, gpu_ns_total)
}

fn parse_size_unit(s: &str) -> u64 {
    let mut parts = s.split_whitespace();
    let Some(num_str) = parts.next() else {
        return 0;
    };
    let Ok(val) = num_str.parse::<u64>() else {
        return 0;
    };
    match parts.next() {
        Some("KiB") => val.saturating_mul(1024),
        Some("MiB") => val.saturating_mul(1024 * 1024),
        Some("GiB") => val.saturating_mul(1024 * 1024 * 1024),
        _ => val,
    }
}

fn parse_ns_unit(s: &str) -> u64 {
    let mut parts = s.split_whitespace();
    let Some(num_str) = parts.next() else {
        return 0;
    };
    let Ok(val) = num_str.parse::<u64>() else {
        return 0;
    };
    match parts.next() {
        Some("ns") | None => val,
        Some("us") => val.saturating_mul(1_000),
        Some("ms") => val.saturating_mul(1_000_000),
        _ => val,
    }
}

fn find_amdgpu_card() -> Option<std::path::PathBuf> {
    let entries = fs::read_dir("/sys/class/drm").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.starts_with("card") || name_str.contains('-') {
            continue;
        }
        let dev = entry.path().join("device");
        if dev.join("mem_info_gtt_used").exists() {
            return Some(dev);
        }
    }
    None
}

fn find_card_hwmon_file(card_dev: &Path, filename: &str) -> Option<std::path::PathBuf> {
    let hwmon_dir = card_dev.join("hwmon");
    for entry in fs::read_dir(hwmon_dir).ok()?.flatten() {
        let p = entry.path().join(filename);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

fn find_hwmon_sensor(names: &[&str], filename: &str) -> Option<std::path::PathBuf> {
    for entry in fs::read_dir("/sys/class/hwmon").ok()?.flatten() {
        let dir = entry.path();
        let name = fs::read_to_string(dir.join("name")).unwrap_or_default();
        if names.iter().any(|n| name.trim() == *n) {
            let p = dir.join(filename);
            if p.exists() {
                return Some(p);
            }
        }
    }
    None
}

fn read_u64_file(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_amdgpu_fdinfo_units() {
        assert_eq!(parse_size_unit("2048 KiB"), 2 * 1024 * 1024);
        assert_eq!(parse_size_unit("2 MiB"), 2 * 1024 * 1024);
        assert_eq!(parse_size_unit("1 GiB"), 1024 * 1024 * 1024);
        assert_eq!(parse_size_unit("0"), 0);
        assert_eq!(parse_ns_unit("123456 ns"), 123456);
    }

    #[test]
    fn local_collector_samples_cleanly() {
        let mut c = LocalCollector::new();
        let (sample, _procs) = c.sample(0, 0);
        assert!(sample.mem_total_bytes > 0);
        assert!(sample.root_total_bytes > 0);
    }
}
