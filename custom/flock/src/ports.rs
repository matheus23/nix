use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    path::Path,
    sync::{Arc, RwLock},
    time::{Duration, Instant},
};

use sha2::{Digest, Sha256};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
};
use tracing::debug;

use crate::protocol::{FaviconAsset, HttpProbeInfo, ListeningPort};

const MAX_HTML_BYTES: usize = 64 * 1024;
const MAX_FAVICON_BYTES: usize = 64 * 1024;
const PROBE_CONNECT_TIMEOUT: Duration = Duration::from_millis(350);
const PROBE_READ_TIMEOUT: Duration = Duration::from_millis(750);
const RETRY_FAILED_AFTER: Duration = Duration::from_secs(4);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ProbeKey {
    port: u16,
    pid: u32,
    start_time: u64,
}

#[derive(Debug, Clone)]
enum ProbeEntry {
    InFlight(u8),
    Done {
        http: Option<HttpProbeInfo>,
        favicon: Option<(String, FaviconAsset)>,
        failed_at: Option<Instant>,
        attempts: u8,
    },
}

/// Tracks local listening TCP ports via `/proc` and runs cached one-shot HTTP
/// title + favicon probes for newly discovered listeners.
pub struct PortRegistry {
    cache: RwLock<HashMap<ProbeKey, ProbeEntry>>,
    latest_ports: RwLock<Vec<ListeningPort>>,
    active_favicons: RwLock<HashMap<String, FaviconAsset>>,
    pending_new_favicons: RwLock<HashMap<String, FaviconAsset>>,
    announced_hashes: RwLock<HashSet<String>>,
}

impl PortRegistry {
    pub fn new() -> Self {
        Self {
            cache: RwLock::new(HashMap::new()),
            latest_ports: RwLock::new(Vec::new()),
            active_favicons: RwLock::new(HashMap::new()),
            pending_new_favicons: RwLock::new(HashMap::new()),
            announced_hashes: RwLock::new(HashSet::new()),
        }
    }

    /// Scans `/proc` for listening TCP sockets (excluding `excluded_ports`, e.g.
    /// flock's own tunnel listeners), spawns one-shot HTTP probes for new
    /// listeners, and returns the current port list plus any newly discovered favicons.
    pub fn scan_and_refresh(
        self: &Arc<Self>,
        excluded_ports: &HashSet<u16>,
    ) -> (Vec<ListeningPort>, HashMap<String, FaviconAsset>) {
        let raw = scan_proc_listening_ports(excluded_ports);
        let live_keys: HashSet<ProbeKey> = raw
            .iter()
            .map(|r| ProbeKey {
                port: r.port,
                pid: r.pid,
                start_time: r.start_time,
            })
            .collect();

        // Prune dead listeners from probe cache.
        {
            let mut cache = self.cache.write().unwrap();
            cache.retain(|k, _| live_keys.contains(k));
        }

        let mut ports = Vec::with_capacity(raw.len());
        let mut active_favicons = HashMap::new();
        let mut to_probe: Vec<(ProbeKey, SocketAddr)> = Vec::new();
        let now = Instant::now();

        {
            let mut cache = self.cache.write().unwrap();
            for item in raw {
                let key = ProbeKey {
                    port: item.port,
                    pid: item.pid,
                    start_time: item.start_time,
                };
                let http = if should_skip_http_probe(item.port, &item.comm) {
                    None
                } else {
                    match cache.get(&key) {
                        Some(ProbeEntry::InFlight(_)) => None,
                        Some(ProbeEntry::Done {
                            http,
                            favicon,
                            failed_at,
                            attempts,
                        }) => {
                            let http_cloned = http.clone();
                            let prev_attempts = *attempts;
                            if let Some((hash, asset)) = favicon {
                                active_favicons.insert(hash.clone(), asset.clone());
                            }
                            let should_retry = http_cloned.is_none()
                                && prev_attempts < 2
                                && failed_at
                                    .is_some_and(|t| now.duration_since(t) >= RETRY_FAILED_AFTER);
                            if should_retry {
                                cache.insert(key.clone(), ProbeEntry::InFlight(prev_attempts));
                                to_probe.push((key, item.probe_addr));
                            }
                            http_cloned
                        }
                        None => {
                            cache.insert(key.clone(), ProbeEntry::InFlight(0));
                            to_probe.push((key, item.probe_addr));
                            None
                        }
                    }
                };

                // Hide untitled/iconless ephemeral-range ports (>= 32768, e.g. internal RPC
                // sockets from agy/suimon/steam/spotify) under the system toggle by default.
                let is_ephemeral_noise = item.port >= 32768
                    && http
                        .as_ref()
                        .is_none_or(|h| h.title.is_none() && h.favicon_hash.is_none() && !h.is_html);
                let is_system = item.is_system || is_ephemeral_noise;

                ports.push(ListeningPort {
                    port: item.port,
                    bind_addr: item.bind_addr,
                    bind_addrs: item.bind_addrs,
                    pid: item.pid,
                    comm: item.comm,
                    cmdline: item.cmdline,
                    cwd: item.cwd,
                    systemd_unit: item.systemd_unit,
                    is_system,
                    http,
                });
            }
        }

        // Spawn async probes outside the lock.
        for (key, addr) in to_probe {
            let reg = self.clone();
            tokio::spawn(async move {
                let (http, favicon) = probe_http_service(addr).await;
                let mut cache = reg.cache.write().unwrap();
                let prev_attempts = match cache.get(&key) {
                    Some(ProbeEntry::InFlight(a)) | Some(ProbeEntry::Done { attempts: a, .. }) => *a,
                    None => 0,
                };
                let failed_at = if http.is_none() {
                    Some(Instant::now())
                } else {
                    None
                };
                if let Some((ref hash, ref asset)) = favicon {
                    let mut announced = reg.announced_hashes.write().unwrap();
                    if announced.insert(hash.clone()) {
                        reg.pending_new_favicons
                            .write()
                            .unwrap()
                            .insert(hash.clone(), asset.clone());
                    }
                }
                cache.insert(
                    key,
                    ProbeEntry::Done {
                        http,
                        favicon,
                        failed_at,
                        attempts: prev_attempts.saturating_add(1),
                    },
                );
            });
        }

        // Keep announced_hashes bounded to currently active favicons so if a service
        // restarts later with the same favicon, new subscribers still get it via history.
        {
            let active_keys: HashSet<String> = active_favicons.keys().cloned().collect();
            self.announced_hashes
                .write()
                .unwrap()
                .retain(|h| active_keys.contains(h));
        }

        *self.latest_ports.write().unwrap() = ports.clone();
        *self.active_favicons.write().unwrap() = active_favicons;
        let new_favicons = std::mem::take(&mut *self.pending_new_favicons.write().unwrap());

        (ports, new_favicons)
    }

    pub fn latest_ports(&self) -> Vec<ListeningPort> {
        self.latest_ports.read().unwrap().clone()
    }

    pub fn active_favicons(&self) -> HashMap<String, FaviconAsset> {
        self.active_favicons.read().unwrap().clone()
    }

    /// Looks up which local process currently holds `port` (used for friendly
    /// "port already in use" errors when starting a 1:1 tunnel).
    pub fn find_local_owner(&self, port: u16) -> Option<ListeningPort> {
        self.latest_ports
            .read()
            .unwrap()
            .iter()
            .find(|p| p.port == port)
            .cloned()
    }
}

// ---------------------------------------------------------------------------
// Passive `/proc/net/tcp{,6}` + `/proc/<pid>` scanner
// ---------------------------------------------------------------------------

struct RawListener {
    port: u16,
    bind_addr: String,
    bind_addrs: Vec<String>,
    probe_addr: SocketAddr,
    pid: u32,
    start_time: u64,
    comm: String,
    cmdline: String,
    cwd: Option<String>,
    systemd_unit: Option<String>,
    is_system: bool,
}

#[derive(Debug, Clone)]
struct SocketEntry {
    addr: IpAddr,
    port: u16,
    inode: u64,
}

fn scan_proc_listening_ports(excluded_ports: &HashSet<u16>) -> Vec<RawListener> {
    let mut sockets = Vec::new();
    if let Ok(raw) = fs::read_to_string("/proc/net/tcp") {
        parse_proc_net_tcp(&raw, false, &mut sockets);
    }
    if let Ok(raw) = fs::read_to_string("/proc/net/tcp6") {
        parse_proc_net_tcp(&raw, true, &mut sockets);
    }

    sockets.retain(|s| !excluded_ports.contains(&s.port) && s.inode != 0);
    if sockets.is_empty() {
        return Vec::new();
    }

    let wanted_inodes: HashSet<u64> = sockets.iter().map(|s| s.inode).collect();
    let inode_to_pid = map_socket_inodes_to_pids(&wanted_inodes);

    // Group by (port, pid) so dual-stack listeners (127.0.0.1 + ::1) collapse cleanly.
    let mut grouped: BTreeMap<(u16, u32), Vec<IpAddr>> = BTreeMap::new();
    for s in sockets {
        let pid = inode_to_pid.get(&s.inode).copied().unwrap_or(0);
        grouped.entry((s.port, pid)).or_default().push(s.addr);
    }

    // Deduplicate across same port if we have a real pid entry alongside pid=0.
    let ports_with_pid: HashSet<u16> = grouped
        .keys()
        .filter(|(_, pid)| *pid != 0)
        .map(|(port, _)| *port)
        .collect();

    let my_pid = std::process::id();
    let mut out = Vec::new();
    for ((port, pid), mut addrs) in grouped {
        if pid == 0 && ports_with_pid.contains(&port) {
            continue;
        }
        // Never report flock daemon's own ports as user services unless shown as system;
        // tunnel listeners are already filtered by excluded_ports.
        addrs.sort_by_key(|a| match a {
            IpAddr::V4(v4) if v4.is_loopback() => (0, a.to_string()),
            IpAddr::V4(v4) if v4.is_unspecified() => (1, a.to_string()),
            IpAddr::V4(_) => (2, a.to_string()),
            IpAddr::V6(v6) if v6.is_loopback() => (3, a.to_string()),
            IpAddr::V6(v6) if v6.is_unspecified() => (4, a.to_string()),
            IpAddr::V6(_) => (5, a.to_string()),
        });
        addrs.dedup();

        let probe_addr = choose_probe_addr(&addrs, port);
        let bind_addrs: Vec<String> = addrs.iter().map(|a| a.to_string()).collect();
        let bind_addr = bind_addrs
            .first()
            .cloned()
            .unwrap_or_else(|| "127.0.0.1".to_string());

        let info = if pid != 0 {
            read_process_meta(pid)
        } else {
            ProcessMeta::default()
        };

        let is_system = pid == my_pid || classify_is_system(port, &info.comm, info.systemd_unit.as_deref());

        out.push(RawListener {
            port,
            bind_addr,
            bind_addrs,
            probe_addr,
            pid,
            start_time: info.start_time,
            comm: if info.comm.is_empty() {
                "unknown".to_string()
            } else {
                info.comm
            },
            cmdline: info.cmdline,
            cwd: info.cwd,
            systemd_unit: info.systemd_unit,
            is_system,
        });
    }

    out.sort_by_key(|r| (r.is_system, r.port, r.pid));
    out
}

fn choose_probe_addr(addrs: &[IpAddr], port: u16) -> SocketAddr {
    for addr in addrs {
        match addr {
            IpAddr::V4(v4) if v4.is_loopback() || v4.is_unspecified() => {
                return SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
            }
            IpAddr::V4(v4) => return SocketAddr::new(IpAddr::V4(*v4), port),
            _ => {}
        }
    }
    for addr in addrs {
        match addr {
            IpAddr::V6(v6) if v6.is_loopback() || v6.is_unspecified() => {
                return SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), port);
            }
            IpAddr::V6(v6) => return SocketAddr::new(IpAddr::V6(*v6), port),
            _ => {}
        }
    }
    SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port)
}

fn parse_proc_net_tcp(raw: &str, is_v6: bool, out: &mut Vec<SocketEntry>) {
    for line in raw.lines().skip(1) {
        let mut fields = line.split_whitespace();
        let _sl = fields.next();
        let Some(local) = fields.next() else { continue };
        let _rem = fields.next();
        let Some(state) = fields.next() else { continue };
        // 0A = TCP_LISTEN
        if state != "0A" {
            continue;
        }
        // Fields: 4=tx/rx, 5=tr/tm, 6=retrnsmt, 7=uid, 8=timeout, 9=inode
        let Some(inode_str) = fields.nth(5) else { continue };
        let Ok(inode) = inode_str.parse::<u64>() else { continue };
        let Some((ip_hex, port_hex)) = local.split_once(':') else { continue };
        let Ok(port) = u16::from_str_radix(port_hex, 16) else { continue };
        let Some(addr) = parse_proc_hex_ip(ip_hex, is_v6) else { continue };
        out.push(SocketEntry { addr, port, inode });
    }
}

fn parse_proc_hex_ip(hex: &str, is_v6: bool) -> Option<IpAddr> {
    if !is_v6 {
        if hex.len() != 8 {
            return None;
        }
        let val = u32::from_str_radix(hex, 16).ok()?;
        Some(IpAddr::V4(Ipv4Addr::from(val.to_ne_bytes())))
    } else {
        if hex.len() != 32 {
            return None;
        }
        let mut bytes = [0u8; 16];
        for i in 0..4 {
            let chunk = &hex[i * 8..(i + 1) * 8];
            let word = u32::from_str_radix(chunk, 16).ok()?;
            bytes[i * 4..(i + 1) * 4].copy_from_slice(&word.to_ne_bytes());
        }
        let v6 = Ipv6Addr::from(bytes);
        if let Some(v4) = v6.to_ipv4_mapped() {
            Some(IpAddr::V4(v4))
        } else {
            Some(IpAddr::V6(v6))
        }
    }
}

fn map_socket_inodes_to_pids(wanted: &HashSet<u64>) -> HashMap<u64, u32> {
    let mut map = HashMap::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return map;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(pid_str) = name.to_str() else { continue };
        let Ok(pid) = pid_str.parse::<u32>() else { continue };
        let fd_dir = entry.path().join("fd");
        let Ok(fds) = fs::read_dir(fd_dir) else { continue };
        for fd in fds.flatten() {
            let Ok(target) = fs::read_link(fd.path()) else { continue };
            let Some(s) = target.to_str() else { continue };
            if let Some(rest) = s.strip_prefix("socket:[")
                && let Some(num) = rest.strip_suffix(']')
                && let Ok(inode) = num.parse::<u64>()
                && wanted.contains(&inode)
            {
                map.entry(inode).or_insert(pid);
                if map.len() == wanted.len() {
                    return map;
                }
            }
        }
    }
    map
}

#[derive(Default)]
struct ProcessMeta {
    comm: String,
    cmdline: String,
    cwd: Option<String>,
    systemd_unit: Option<String>,
    start_time: u64,
}

fn read_process_meta(pid: u32) -> ProcessMeta {
    let base = format!("/proc/{pid}");
    let p = Path::new(&base);

    let (mut comm, start_time) = fs::read_to_string(p.join("stat"))
        .ok()
        .and_then(|raw| parse_stat_comm_and_starttime(&raw))
        .unwrap_or_default();

    let cmdline_bytes = fs::read(p.join("cmdline")).ok();
    let cmdline = cmdline_bytes
        .as_deref()
        .map(|bytes| {
            let parts: Vec<&str> = bytes
                .split(|&b| b == 0)
                .filter(|s| !s.is_empty())
                .filter_map(|s| std::str::from_utf8(s).ok())
                .collect();
            if matches!(comm.as_str(), "MainThread" | "main" | "tokio-runtime-w")
                && let Some(argv0) = parts.first()
                && let Some(base) = argv0.rsplit('/').next()
                && !base.is_empty()
            {
                comm = base.to_string();
            }
            let joined = parts.join(" ");
            if joined.len() > 240 {
                format!("{}…", &joined[..joined.floor_char_boundary(240)])
            } else {
                joined
            }
        })
        .unwrap_or_default();

    let cwd = fs::read_link(p.join("cwd"))
        .ok()
        .and_then(|pb| pb.to_str().map(str::to_owned));

    let systemd_unit = fs::read_to_string(p.join("cgroup"))
        .ok()
        .and_then(|raw| parse_systemd_unit(&raw));

    ProcessMeta {
        comm,
        cmdline,
        cwd,
        systemd_unit,
        start_time,
    }
}

fn parse_stat_comm_and_starttime(raw: &str) -> Option<(String, u64)> {
    let open = raw.find('(')?;
    let close = raw.rfind(')')?;
    let comm = raw[open + 1..close].to_string();
    let fields: Vec<&str> = raw[close + 2..].split_whitespace().collect();
    // After ')': index 0=state, ..., 19=starttime
    let start_time = fields.get(19).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
    Some((comm, start_time))
}

fn parse_systemd_unit(cgroup: &str) -> Option<String> {
    for line in cgroup.lines() {
        let Some(path) = line.rsplit(':').next() else { continue };
        for segment in path.rsplit('/') {
            if segment.ends_with(".service") {
                return Some(segment.to_string());
            }
        }
    }
    None
}

fn classify_is_system(port: u16, comm: &str, unit: Option<&str>) -> bool {
    if matches!(port, 22 | 53 | 631 | 5000 | 5731) {
        return true;
    }
    if matches!(
        comm,
        "sshd"
            | "systemd"
            | "systemd-resolve"
            | "systemd-resolved"
            | "cupsd"
            | "harmonia"
            | "flock"
            | "avahi-daemon"
            | "rpcbind"
            | "dnsmasq"
            | "chronyd"
            | "ntpd"
            | "xrdp"
            | "gvfsd"
    ) {
        return true;
    }
    if let Some(u) = unit
        && matches!(
            u,
            "sshd.service"
                | "harmonia.service"
                | "flock.service"
                | "cups.service"
                | "systemd-resolved.service"
                | "avahi-daemon.service"
        )
    {
        return true;
    }
    false
}

fn should_skip_http_probe(port: u16, comm: &str) -> bool {
    matches!(port, 22 | 53 | 5432 | 3306 | 6379 | 5672 | 5900 | 5000 | 5731)
        || matches!(
            comm,
            "sshd"
                | "postgres"
                | "mysqld"
                | "mariadbd"
                | "redis-server"
                | "valkey-server"
                | "harmonia"
                | "flock"
                | "systemd-resolve"
                | "systemd-resolved"
                | "cupsd"
        )
}

// ---------------------------------------------------------------------------
// Cached one-shot HTTP/1.1 title + favicon probe
// ---------------------------------------------------------------------------

async fn probe_http_service(addr: SocketAddr) -> (Option<HttpProbeInfo>, Option<(String, FaviconAsset)>) {
    let Some(mut resp) = fetch_http_path(addr, "/", MAX_HTML_BYTES).await else {
        return (None, None);
    };

    let mut current_path = "/".to_string();
    // Follow at most 1 local relative/same-origin redirect (e.g. `/` -> `/app`).
    if matches!(resp.status, 301 | 302 | 303 | 307 | 308)
        && let Some(loc) = resp.header("location")
        && let Some(next_path) = local_redirect_path(loc, addr.port())
        && let Some(next_resp) = fetch_http_path(addr, &next_path, MAX_HTML_BYTES).await
    {
        current_path = next_path;
        resp = next_resp;
    }

    let content_type = resp.header("content-type").map(str::to_owned);
    let server = resp.header("server").map(str::to_owned);
    let is_html = content_type
        .as_deref()
        .is_some_and(|ct| ct.to_ascii_lowercase().contains("html"))
        || looks_like_html(&resp.body);

    let (title, icon_href) = if is_html {
        let html = String::from_utf8_lossy(&resp.body);
        (extract_html_title(&html), extract_favicon_href(&html))
    } else {
        (None, None)
    };

    let mut favicon: Option<(String, FaviconAsset)> = None;
    if let Some(href) = icon_href {
        if href.starts_with("data:") {
            favicon = parse_data_uri_favicon(&href);
        } else if let Some(path) = resolve_local_href(&current_path, &href, addr.port()) {
            favicon = fetch_favicon(addr, &path).await;
        }
    }
    if favicon.is_none() && is_html {
        favicon = fetch_favicon(addr, "/favicon.ico").await;
    }

    let (favicon_hash, favicon_mime) = match &favicon {
        Some((hash, asset)) => (Some(hash.clone()), Some(asset.mime.clone())),
        None => (None, None),
    };

    let info = HttpProbeInfo {
        status: resp.status,
        title,
        is_html,
        content_type,
        server,
        favicon_hash,
        favicon_mime,
    };
    debug!(%addr, status = info.status, title = ?info.title, favicon = ?info.favicon_mime, "HTTP probe complete");
    (Some(info), favicon)
}

async fn fetch_favicon(addr: SocketAddr, path: &str) -> Option<(String, FaviconAsset)> {
    let resp = fetch_http_path(addr, path, MAX_FAVICON_BYTES).await?;
    if !(200..300).contains(&resp.status) || resp.body.is_empty() {
        return None;
    }
    let mime = detect_image_mime(resp.header("content-type"), &resp.body)?;
    Some(make_favicon_asset(mime, &resp.body))
}

fn make_favicon_asset(mime: &str, bytes: &[u8]) -> (String, FaviconAsset) {
    let digest = Sha256::digest(bytes);
    let hash = data_encoding::HEXLOWER.encode(&digest[..8]);
    let data_b64 = data_encoding::BASE64.encode(bytes);
    (
        hash,
        FaviconAsset {
            mime: mime.to_string(),
            data_b64,
        },
    )
}

struct SimpleHttpResponse {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl SimpleHttpResponse {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

async fn fetch_http_path(addr: SocketAddr, path: &str, max_body: usize) -> Option<SimpleHttpResponse> {
    let mut stream = tokio::time::timeout(PROBE_CONNECT_TIMEOUT, TcpStream::connect(addr))
        .await
        .ok()?
        .ok()?;

    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: localhost:{}\r\nUser-Agent: flock-probe/0.1\r\nAccept: text/html,image/*,*/*;q=0.8\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n",
        addr.port()
    );
    tokio::time::timeout(PROBE_CONNECT_TIMEOUT, stream.write_all(req.as_bytes()))
        .await
        .ok()?
        .ok()?;

    let max_total = max_body + 16 * 1024;
    let mut raw = Vec::with_capacity(4096);
    let mut buf = [0u8; 4096];
    let deadline = Instant::now() + PROBE_READ_TIMEOUT;
    while raw.len() < max_total {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            break;
        };
        match tokio::time::timeout(remaining, stream.read(&mut buf)).await {
            Ok(Ok(0)) => break,
            Ok(Ok(n)) => {
                let take = n.min(max_total - raw.len());
                raw.extend_from_slice(&buf[..take]);
            }
            _ => break,
        }
    }

    parse_http_response(&raw, max_body)
}

fn parse_http_response(raw: &[u8], max_body: usize) -> Option<SimpleHttpResponse> {
    if !raw.starts_with(b"HTTP/1.") {
        return None;
    }
    let header_end = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = std::str::from_utf8(&raw[..header_end]).ok()?;
    let mut lines = head.split("\r\n");
    let status_line = lines.next()?;
    let status: u16 = status_line.split_whitespace().nth(1)?.parse().ok()?;

    let mut headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }

    let body_raw = &raw[header_end + 4..];
    let is_chunked = headers.iter().any(|(k, v)| {
        k == "transfer-encoding" && v.to_ascii_lowercase().contains("chunked")
    });
    let mut body = if is_chunked {
        decode_chunked(body_raw, max_body)
    } else {
        body_raw[..body_raw.len().min(max_body)].to_vec()
    };
    if let Some(len) = headers
        .iter()
        .find(|(k, _)| k == "content-length")
        .and_then(|(_, v)| v.parse::<usize>().ok())
        && body.len() > len
    {
        body.truncate(len);
    }

    Some(SimpleHttpResponse {
        status,
        headers,
        body,
    })
}

fn decode_chunked(mut data: &[u8], max_body: usize) -> Vec<u8> {
    let mut out = Vec::new();
    while !data.is_empty() && out.len() < max_body {
        let Some(crlf) = data.windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_str = std::str::from_utf8(&data[..crlf])
            .unwrap_or("")
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let Ok(size) = usize::from_str_radix(size_str, 16) else {
            break;
        };
        if size == 0 {
            break;
        }
        data = &data[crlf + 2..];
        let avail = size.min(data.len()).min(max_body - out.len());
        out.extend_from_slice(&data[..avail]);
        if data.len() < size + 2 {
            break;
        }
        data = &data[size + 2..];
    }
    out
}

fn looks_like_html(body: &[u8]) -> bool {
    let sample = &body[..body.len().min(512)];
    let lower = String::from_utf8_lossy(sample).to_ascii_lowercase();
    let t = lower.trim_start();
    t.starts_with("<!doctype html") || t.starts_with("<html") || lower.contains("<title")
}

fn extract_html_title(html: &str) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    let start_tag = lower.find("<title")?;
    let after_open = html[start_tag..].find('>')? + start_tag + 1;
    let end_tag = lower[after_open..].find("</title")? + after_open;
    let raw = &html[after_open..end_tag];
    let decoded = decode_html_entities(raw);
    let collapsed: String = decoded.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim();
    if trimmed.is_empty() {
        None
    } else if trimmed.len() > 120 {
        Some(format!("{}…", &trimmed[..trimmed.floor_char_boundary(120)]))
    } else {
        Some(trimmed.to_string())
    }
}

fn decode_html_entities(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&nbsp;", " ")
        .replace("&mdash;", "—")
        .replace("&ndash;", "–")
        .replace("&middot;", "·")
}

fn extract_favicon_href(html: &str) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    let mut best: Option<(u8, String)> = None;
    let mut pos = 0;
    while let Some(rel_idx) = lower[pos..].find("<link") {
        let start = pos + rel_idx;
        let Some(end_off) = html[start..].find('>') else {
            break;
        };
        let tag = &html[start..start + end_off + 1];
        pos = start + end_off + 1;

        let Some(rel) = extract_attr(tag, "rel") else {
            continue;
        };
        let rel_l = rel.to_ascii_lowercase();
        let is_icon = rel_l.split_whitespace().any(|tok| tok == "icon")
            || rel_l.contains("shortcut icon")
            || rel_l.contains("apple-touch-icon");
        if !is_icon {
            continue;
        }
        let Some(href) = extract_attr(tag, "href") else {
            continue;
        };
        let href = href.trim();
        if href.is_empty() {
            continue;
        }
        // Prefer standard SVG/PNG/ICO icons over apple-touch-icon.
        let priority = if rel_l.contains("apple-touch-icon") {
            1
        } else if href.ends_with(".svg") || href.contains("image/svg") {
            4
        } else if href.ends_with(".png") || href.contains("image/png") {
            3
        } else {
            2
        };
        if best.as_ref().is_none_or(|(p, _)| priority > *p) {
            best = Some((priority, decode_html_entities(href)));
        }
    }
    best.map(|(_, h)| h)
}

fn extract_attr(tag: &str, name: &str) -> Option<String> {
    let lower = tag.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let name_bytes = name.as_bytes();
    let mut i = 0;
    while i + name_bytes.len() < bytes.len() {
        if &bytes[i..i + name_bytes.len()] == name_bytes {
            let prev_ok = i == 0 || bytes[i - 1].is_ascii_whitespace();
            let mut j = i + name_bytes.len();
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if prev_ok && j < bytes.len() && bytes[j] == b'=' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j >= bytes.len() {
                    return None;
                }
                let q = bytes[j];
                if q == b'"' || q == b'\'' {
                    let val_start = j + 1;
                    let val_end = tag[val_start..].find(q as char)? + val_start;
                    return Some(tag[val_start..val_end].to_string());
                } else {
                    let val_start = j;
                    let val_end = tag[val_start..]
                        .find(|c: char| c.is_ascii_whitespace() || c == '>' || c == '/')
                        .map(|o| val_start + o)
                        .unwrap_or(tag.len());
                    return Some(tag[val_start..val_end].to_string());
                }
            }
        }
        i += 1;
    }
    None
}

fn local_redirect_path(loc: &str, port: u16) -> Option<String> {
    let loc = loc.trim();
    if loc.starts_with('/') && !loc.starts_with("//") {
        return Some(loc.to_string());
    }
    for prefix in [
        format!("http://localhost:{port}"),
        format!("http://127.0.0.1:{port}"),
        format!("http://[::1]:{port}"),
    ] {
        if let Some(rest) = loc.strip_prefix(&prefix) {
            return Some(if rest.is_empty() {
                "/".to_string()
            } else {
                rest.to_string()
            });
        }
    }
    None
}

fn resolve_local_href(base_path: &str, href: &str, port: u16) -> Option<String> {
    let href = href.trim();
    if href.starts_with("http://") || href.starts_with("https://") {
        return local_redirect_path(href, port);
    }
    if href.starts_with("//") {
        return None;
    }
    if href.starts_with('/') {
        return Some(href.to_string());
    }
    let dir = match base_path.rfind('/') {
        Some(idx) => &base_path[..=idx],
        None => "/",
    };
    Some(format!("{dir}{href}"))
}

fn parse_data_uri_favicon(uri: &str) -> Option<(String, FaviconAsset)> {
    let rest = uri.strip_prefix("data:")?;
    let (meta, payload) = rest.split_once(',')?;
    let is_base64 = meta.to_ascii_lowercase().ends_with(";base64");
    let mime_hint = meta.split(';').next().unwrap_or("").trim();
    let bytes = if is_base64 {
        let cleaned: String = payload.chars().filter(|c| !c.is_ascii_whitespace()).collect();
        data_encoding::BASE64.decode(cleaned.as_bytes()).ok()?
    } else {
        percent_decode(payload)
    };
    if bytes.is_empty() || bytes.len() > MAX_FAVICON_BYTES {
        return None;
    }
    let mime = detect_image_mime(Some(mime_hint), &bytes)?;
    Some(make_favicon_asset(mime, &bytes))
}

fn percent_decode(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && let Ok(s_hex) = std::str::from_utf8(&b[i + 1..i + 3])
            && let Ok(val) = u8::from_str_radix(s_hex, 16)
        {
            out.push(val);
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    out
}

fn detect_image_mime(header_mime: Option<&str>, bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return Some("image/png");
    }
    if bytes.len() >= 4 && bytes[0..4] == [0x00, 0x00, 0x01, 0x00] {
        return Some("image/x-icon");
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return Some("image/gif");
    }
    if bytes.len() >= 3 && bytes[0..3] == [0xFF, 0xD8, 0xFF] {
        return Some("image/jpeg");
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some("image/webp");
    }
    if bytes.len() >= 26 && bytes.starts_with(b"BM") {
        return Some("image/bmp");
    }
    // SVG check (reject HTML pages masquerading as favicons)
    let sample = &bytes[..bytes.len().min(512)];
    if let Ok(s) = std::str::from_utf8(sample) {
        let lower = s.trim_start().to_ascii_lowercase();
        if (lower.starts_with("<svg") || lower.starts_with("<?xml")) && lower.contains("<svg") {
            return Some("image/svg+xml");
        }
    }
    let _ = header_mime;
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_proc_hex_ips() {
        assert_eq!(
            parse_proc_hex_ip("0100007F", false),
            Some(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)))
        );
        assert_eq!(
            parse_proc_hex_ip("00000000", false),
            Some(IpAddr::V4(Ipv4Addr::UNSPECIFIED))
        );
        assert_eq!(
            parse_proc_hex_ip("00000000000000000000000001000000", true),
            Some(IpAddr::V6(Ipv6Addr::LOCALHOST))
        );
    }

    #[test]
    fn extracts_title_and_favicon() {
        let html = r#"<!doctype html>
            <html><head>
            <title>Suimon &amp; Co</title>
            <link href="/assets/logo.svg" rel="icon" type="image/svg+xml">
            </head><body>hi</body></html>"#;
        assert_eq!(extract_html_title(html).as_deref(), Some("Suimon & Co"));
        assert_eq!(extract_favicon_href(html).as_deref(), Some("/assets/logo.svg"));
    }

    #[test]
    fn rejects_html_as_favicon() {
        let html = b"<!DOCTYPE html><html><body>SPA fallback</body></html>";
        assert_eq!(detect_image_mime(Some("image/x-icon"), html), None);
        let svg = b"<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 16 16\"></svg>";
        assert_eq!(detect_image_mime(None, svg), Some("image/svg+xml"));
    }

    #[test]
    fn decodes_chunked_body() {
        let raw = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        assert_eq!(decode_chunked(raw, 1024), b"hello world");
    }
}
