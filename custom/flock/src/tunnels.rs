use std::{
    collections::{HashMap, HashSet},
    io,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    sync::{
        Arc, RwLock,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Result, anyhow, bail};
use iroh::{
    EndpointId,
    endpoint::{Connection, RecvStream, SendStream},
    protocol::{AcceptError, ProtocolHandler},
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::broadcast,
};
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use crate::{
    peers::PeerManager,
    ports::PortRegistry,
    protocol::{
        ActiveTunnel, PORT_FORWARD_ALPN, PortForwardRequest, PortForwardResponse, read_json,
        write_json,
    },
};

struct TunnelEntry {
    port: u16,
    peer_id: EndpointId,
    peer_name: String,
    local_addr: SocketAddr,
    cancel: CancellationToken,
    active_conns: Arc<AtomicUsize>,
    total_conns: Arc<AtomicU64>,
    bytes_tx: Arc<AtomicU64>,
    bytes_rx: Arc<AtomicU64>,
    started_at_ms: u64,
}

impl TunnelEntry {
    fn snapshot(&self) -> ActiveTunnel {
        ActiveTunnel {
            port: self.port,
            peer_name: self.peer_name.clone(),
            peer_id: self.peer_id.to_string(),
            local_addr: self.local_addr.to_string(),
            active_conns: self.active_conns.load(Ordering::Relaxed),
            total_conns: self.total_conns.load(Ordering::Relaxed),
            bytes_tx: self.bytes_tx.load(Ordering::Relaxed),
            bytes_rx: self.bytes_rx.load(Ordering::Relaxed),
            started_at_ms: self.started_at_ms,
        }
    }
}

/// Manages daemon-owned local 1:1 TCP tunnels (`127.0.0.1:<port>` -> `<peer>:127.0.0.1:<port>`),
/// modeled after `dumbpipe`'s `connect-tcp` / `listen-tcp` bidirectional forwarding.
pub struct TunnelManager {
    peers: Arc<PeerManager>,
    ports: Arc<PortRegistry>,
    tunnels: RwLock<HashMap<u16, TunnelEntry>>,
    changes_tx: broadcast::Sender<Vec<ActiveTunnel>>,
}

impl TunnelManager {
    pub fn new(peers: Arc<PeerManager>, ports: Arc<PortRegistry>) -> Self {
        let (changes_tx, _) = broadcast::channel(32);
        Self {
            peers,
            ports,
            tunnels: RwLock::new(HashMap::new()),
            changes_tx,
        }
    }

    pub fn subscribe(&self) -> broadcast::Receiver<Vec<ActiveTunnel>> {
        self.changes_tx.subscribe()
    }

    pub fn list(&self) -> Vec<ActiveTunnel> {
        let mut out: Vec<ActiveTunnel> = self
            .tunnels
            .read()
            .unwrap()
            .values()
            .map(TunnelEntry::snapshot)
            .collect();
        out.sort_by_key(|t| t.port);
        out
    }

    /// Returns the set of locally bound tunnel ports so `/proc` port scanning
    /// excludes flock's own tunnel listeners.
    pub fn active_ports(&self) -> HashSet<u16> {
        self.tunnels.read().unwrap().keys().copied().collect()
    }

    pub fn is_tunnel_port(&self, port: u16) -> bool {
        self.tunnels.read().unwrap().contains_key(&port)
    }

    /// Starts (or reuses) a strict 1:1 local tunnel `127.0.0.1:<port>` -> `<peer>:<port>`.
    /// Fails with a descriptive error if `<port>` is already occupied locally.
    pub async fn start_tunnel(
        self: &Arc<Self>,
        peer_query: &str,
        port: u16,
    ) -> Result<ActiveTunnel> {
        if port == 0 {
            bail!("port must be between 1 and 65535");
        }
        let (peer_id, peer_name) = self
            .peers
            .resolve_peer(peer_query)
            .ok_or_else(|| anyhow!("unknown peer '{peer_query}'"))?;

        // Check existing tunnel on this port.
        {
            let guard = self.tunnels.read().unwrap();
            if let Some(existing) = guard.get(&port) {
                if existing.peer_id == peer_id {
                    return Ok(existing.snapshot());
                }
                bail!(
                    "Port {port} is already tunneled to {} (stop that tunnel first)",
                    existing.peer_name
                );
            }
        }

        // Verify the remote peer is reachable before binding so the user gets immediate feedback.
        self.peers
            .connect_tunnel(peer_id)
            .await
            .map_err(|err| anyhow!("Peer {peer_name} is unreachable: {err}"))?;

        let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
        let listener = match TcpListener::bind(bind_addr).await {
            Ok(l) => l,
            Err(err) if err.kind() == io::ErrorKind::AddrInUse => {
                if let Some(owner) = self.ports.find_local_owner(port) {
                    bail!(
                        "Port {port} is already in use locally by {} (pid {})",
                        owner.comm,
                        owner.pid
                    );
                }
                bail!("Port {port} is already in use locally");
            }
            Err(err) => {
                bail!("Failed to bind 127.0.0.1:{port}: {err}");
            }
        };

        let cancel = CancellationToken::new();
        let active_conns = Arc::new(AtomicUsize::new(0));
        let total_conns = Arc::new(AtomicU64::new(0));
        let bytes_tx = Arc::new(AtomicU64::new(0));
        let bytes_rx = Arc::new(AtomicU64::new(0));
        let started_at_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        let entry = TunnelEntry {
            port,
            peer_id,
            peer_name: peer_name.clone(),
            local_addr: bind_addr,
            cancel: cancel.clone(),
            active_conns: active_conns.clone(),
            total_conns: total_conns.clone(),
            bytes_tx: bytes_tx.clone(),
            bytes_rx: bytes_rx.clone(),
            started_at_ms,
        };
        let snap = entry.snapshot();

        {
            let mut guard = self.tunnels.write().unwrap();
            // Handle concurrent start_tunnel races cleanly.
            if let Some(existing) = guard.get(&port) {
                if existing.peer_id == peer_id {
                    return Ok(existing.snapshot());
                }
                bail!(
                    "Port {port} is already tunneled to {}",
                    existing.peer_name
                );
            }
            guard.insert(port, entry);
        }

        info!(
            peer = %peer_name,
            port,
            local = %bind_addr,
            "started 1:1 port tunnel"
        );
        self.notify_changes();

        let mgr = self.clone();
        let peers = self.peers.clone();
        tokio::spawn(async move {
            loop {
                let accepted = tokio::select! {
                    _ = cancel.cancelled() => break,
                    res = listener.accept() => res,
                };
                let (tcp_stream, client_addr) = match accepted {
                    Ok(pair) => pair,
                    Err(err) => {
                        warn!(port, %err, "tunnel accept error");
                        continue;
                    }
                };
                let _ = tcp_stream.set_nodelay(true);

                let peers = peers.clone();
                let cancel = cancel.clone();
                let active_conns = active_conns.clone();
                let total_conns = total_conns.clone();
                let bytes_tx = bytes_tx.clone();
                let bytes_rx = bytes_rx.clone();
                let peer_name = peer_name.clone();
                let mgr_inner = mgr.clone();

                tokio::spawn(async move {
                    active_conns.fetch_add(1, Ordering::Relaxed);
                    total_conns.fetch_add(1, Ordering::Relaxed);
                    mgr_inner.notify_changes();

                    if let Err(err) = handle_local_tcp_conn(
                        tcp_stream,
                        &peers,
                        peer_id,
                        port,
                        cancel,
                        bytes_tx,
                        bytes_rx,
                    )
                    .await
                    {
                        debug!(peer = %peer_name, port, %client_addr, %err, "tunnel stream ended");
                    }

                    active_conns.fetch_sub(1, Ordering::Relaxed);
                    mgr_inner.notify_changes();
                });
            }
            info!(port, "stopped 1:1 port tunnel listener");
        });

        Ok(snap)
    }

    pub fn stop_tunnel(&self, port: u16) -> Result<()> {
        let entry = self
            .tunnels
            .write()
            .unwrap()
            .remove(&port)
            .ok_or_else(|| anyhow!("no active tunnel on port {port}"))?;
        entry.cancel.cancel();
        info!(peer = %entry.peer_name, port, "stopped 1:1 port tunnel");
        self.notify_changes();
        Ok(())
    }

    pub fn shutdown_all(&self) {
        let entries: Vec<TunnelEntry> = self
            .tunnels
            .write()
            .unwrap()
            .drain()
            .map(|(_, v)| v)
            .collect();
        for entry in entries {
            entry.cancel.cancel();
        }
    }

    fn notify_changes(&self) {
        let _ = self.changes_tx.send(self.list());
    }
}

async fn handle_local_tcp_conn(
    tcp_stream: TcpStream,
    peers: &PeerManager,
    peer_id: EndpointId,
    port: u16,
    tunnel_cancel: CancellationToken,
    bytes_tx: Arc<AtomicU64>,
    bytes_rx: Arc<AtomicU64>,
) -> Result<()> {
    let conn = peers.connect_tunnel(peer_id).await?;
    let (mut quic_send, mut quic_recv) = match conn.open_bi().await {
        Ok(pair) => pair,
        Err(err) => {
            peers.invalidate(peer_id, PORT_FORWARD_ALPN);
            let conn = peers.connect_tunnel(peer_id).await?;
            conn.open_bi().await.map_err(|_| err)?
        }
    };

    write_json(&mut quic_send, &PortForwardRequest { port }).await?;
    match read_json::<_, PortForwardResponse>(&mut quic_recv).await? {
        PortForwardResponse::Ok => {}
        PortForwardResponse::Error(msg) => bail!("remote port {port}: {msg}"),
    }

    forward_bidi(
        tcp_stream,
        quic_recv,
        quic_send,
        tunnel_cancel,
        Some(bytes_tx),
        Some(bytes_rx),
    )
    .await
}

/// Remote server-side `/flock/port-forward/1` protocol handler (modeled after `dumbpipe listen-tcp`).
#[derive(Clone)]
pub struct PortForwardHandler {
    peers: Arc<PeerManager>,
    tunnels: Arc<TunnelManager>,
}

impl std::fmt::Debug for PortForwardHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PortForwardHandler").finish()
    }
}

impl PortForwardHandler {
    pub fn new(peers: Arc<PeerManager>, tunnels: Arc<TunnelManager>) -> Self {
        Self { peers, tunnels }
    }
}

impl ProtocolHandler for PortForwardHandler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        let remote = connection.remote_id();
        if !self.peers.is_allowed(&remote) {
            warn!(id = %remote.fmt_short(), "rejected unauthorized port-forward peer");
            connection.close(1u32.into(), b"unauthorized");
            return Ok(());
        }

        let peer_name = self.peers.peer_name(&remote);
        debug!(peer = %peer_name, "accepted port-forward connection");

        loop {
            let (send, recv) = match connection.accept_bi().await {
                Ok(pair) => pair,
                Err(_) => break,
            };
            let peer_name = peer_name.clone();
            let tunnels = self.tunnels.clone();
            tokio::spawn(async move {
                if let Err(err) = handle_remote_forward_stream(send, recv, tunnels).await {
                    debug!(peer = %peer_name, %err, "remote port-forward stream ended");
                }
            });
        }
        Ok(())
    }
}

async fn handle_remote_forward_stream(
    mut quic_send: SendStream,
    mut quic_recv: RecvStream,
    tunnels: Arc<TunnelManager>,
) -> Result<()> {
    let req: PortForwardRequest = read_json(&mut quic_recv).await?;
    if tunnels.is_tunnel_port(req.port) {
        let _ = write_json(
            &mut quic_send,
            &PortForwardResponse::Error(format!(
                "port {} is a flock tunnel, not a local service",
                req.port
            )),
        )
        .await;
        let _ = quic_send.finish();
        return Ok(());
    }
    let tcp_stream = match connect_local_port(req.port).await {
        Ok(s) => {
            let _ = s.set_nodelay(true);
            write_json(&mut quic_send, &PortForwardResponse::Ok).await?;
            s
        }
        Err(err) => {
            let _ = write_json(
                &mut quic_send,
                &PortForwardResponse::Error(format!("cannot connect to localhost:{}: {err}", req.port)),
            )
            .await;
            let _ = quic_send.finish();
            return Ok(());
        }
    };

    forward_bidi(
        tcp_stream,
        quic_recv,
        quic_send,
        CancellationToken::new(),
        None,
        None,
    )
    .await
}

async fn connect_local_port(port: u16) -> io::Result<TcpStream> {
    let v4 = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
    match TcpStream::connect(v4).await {
        Ok(s) => Ok(s),
        Err(v4_err) => {
            let v6 = SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), port);
            TcpStream::connect(v6).await.map_err(|_| v4_err)
        }
    }
}

/// Bidirectionally forwards bytes between a TCP socket and an iroh QUIC bi-stream,
/// modeled on `dumbpipe` with proper TCP half-close support and clean cancellation.
async fn forward_bidi(
    tcp: TcpStream,
    mut quic_recv: RecvStream,
    mut quic_send: SendStream,
    tunnel_cancel: CancellationToken,
    bytes_tx: Option<Arc<AtomicU64>>,
    bytes_rx: Option<Arc<AtomicU64>>,
) -> Result<()> {
    let (mut tcp_recv, mut tcp_send) = tcp.into_split();
    let err_cancel = CancellationToken::new();

    let c_tx = err_cancel.clone();
    let t_tx = tunnel_cancel.clone();
    let tx_task = tokio::spawn(async move {
        let mut buf = [0u8; 32 * 1024];
        loop {
            let read_res = tokio::select! {
                _ = t_tx.cancelled() => {
                    let _ = quic_send.reset(0u32.into());
                    return Ok(());
                }
                _ = c_tx.cancelled() => {
                    let _ = quic_send.reset(0u32.into());
                    return Ok(());
                }
                res = tcp_recv.read(&mut buf) => res,
            };
            match read_res {
                Ok(0) => {
                    let _ = quic_send.finish();
                    // Give the peer a moment to ACK the FIN (like dumbpipe) without ever hanging forever.
                    tokio::select! {
                        _ = t_tx.cancelled() => {}
                        _ = c_tx.cancelled() => {}
                        _ = quic_send.stopped() => {}
                        _ = tokio::time::sleep(std::time::Duration::from_secs(2)) => {}
                    }
                    return Ok(());
                }
                Ok(n) => {
                    if let Some(counter) = &bytes_tx {
                        counter.fetch_add(n as u64, Ordering::Relaxed);
                    }
                    if let Err(err) = quic_send.write_all(&buf[..n]).await {
                        let _ = quic_send.reset(0u32.into());
                        c_tx.cancel();
                        return Err(anyhow!("quic write: {err}"));
                    }
                }
                Err(err) => {
                    let _ = quic_send.reset(0u32.into());
                    c_tx.cancel();
                    return Err(anyhow!("tcp read: {err}"));
                }
            }
        }
    });

    let c_rx = err_cancel.clone();
    let t_rx = tunnel_cancel.clone();
    let rx_task = tokio::spawn(async move {
        let mut buf = [0u8; 32 * 1024];
        loop {
            let read_res = tokio::select! {
                _ = t_rx.cancelled() => {
                    let _ = quic_recv.stop(0u32.into());
                    return Ok(());
                }
                _ = c_rx.cancelled() => {
                    let _ = quic_recv.stop(0u32.into());
                    return Ok(());
                }
                res = quic_recv.read(&mut buf) => res,
            };
            match read_res {
                Ok(None) => {
                    let _ = tcp_send.shutdown().await;
                    return Ok(());
                }
                Ok(Some(n)) => {
                    if let Some(counter) = &bytes_rx {
                        counter.fetch_add(n as u64, Ordering::Relaxed);
                    }
                    if let Err(err) = tcp_send.write_all(&buf[..n]).await {
                        let _ = quic_recv.stop(0u32.into());
                        c_rx.cancel();
                        return Err(anyhow!("tcp write: {err}"));
                    }
                }
                Err(err) => {
                    let _ = tcp_send.shutdown().await;
                    c_rx.cancel();
                    return Err(anyhow!("quic read: {err}"));
                }
            }
        }
    });

    let (r1, r2) = tokio::join!(tx_task, rx_task);
    if let Ok(Err(e)) = r1 {
        return Err(e);
    }
    if let Ok(Err(e)) = r2 {
        return Err(e);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use iroh::{Endpoint, endpoint::presets};

    #[tokio::test]
    async fn forward_bidi_pipes_http_over_iroh() {
        // Local echo/HTTP server on an ephemeral port
        let backend = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let backend_addr = backend.local_addr().unwrap();
        let backend_task = tokio::spawn(async move {
            let (mut sock, _) = backend.accept().await.unwrap();
            let mut req = [0u8; 64];
            let n = sock.read(&mut req).await.unwrap();
            assert!(String::from_utf8_lossy(&req[..n]).starts_with("GET / HTTP/1.1"));
            sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\nConnection: close\r\n\r\nsuimon-v2")
                .await
                .unwrap();
            sock.shutdown().await.unwrap();
        });

        let server_ep = Endpoint::builder(presets::Minimal)
            .bind_addr(SocketAddr::from(([127, 0, 0, 1], 0)))
            .unwrap()
            .alpns(vec![PORT_FORWARD_ALPN.to_vec()])
            .bind()
            .await
            .unwrap();
        let client_ep = Endpoint::builder(presets::Minimal)
            .bind_addr(SocketAddr::from(([127, 0, 0, 1], 0)))
            .unwrap()
            .bind()
            .await
            .unwrap();
        let server_addr = server_ep.addr();

        let server_task = tokio::spawn(async move {
            let conn = server_ep.accept().await.unwrap().await.unwrap();
            let (mut send, mut recv) = conn.accept_bi().await.unwrap();
            let req: PortForwardRequest = read_json(&mut recv).await.unwrap();
            assert_eq!(req.port, backend_addr.port());
            let tcp = connect_local_port(req.port).await.unwrap();
            write_json(&mut send, &PortForwardResponse::Ok).await.unwrap();
            forward_bidi(tcp, recv, send, CancellationToken::new(), None, None)
                .await
                .unwrap();
            server_ep.close().await;
        });

        // Front-end listener simulating the local tunnel socket on a distinct port
        let frontend = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let frontend_addr = frontend.local_addr().unwrap();
        let tx_bytes = Arc::new(AtomicU64::new(0));
        let rx_bytes = Arc::new(AtomicU64::new(0));
        let tx_c = tx_bytes.clone();
        let rx_c = rx_bytes.clone();

        let client_task = tokio::spawn(async move {
            let (tcp, _) = frontend.accept().await.unwrap();
            let conn = client_ep
                .connect(server_addr, PORT_FORWARD_ALPN)
                .await
                .unwrap();
            let (mut send, mut recv) = conn.open_bi().await.unwrap();
            write_json(
                &mut send,
                &PortForwardRequest {
                    port: backend_addr.port(),
                },
            )
            .await
            .unwrap();
            match read_json::<_, PortForwardResponse>(&mut recv).await.unwrap() {
                PortForwardResponse::Ok => {}
                PortForwardResponse::Error(e) => panic!("unexpected error: {e}"),
            }
            forward_bidi(
                tcp,
                recv,
                send,
                CancellationToken::new(),
                Some(tx_c),
                Some(rx_c),
            )
            .await
            .unwrap();
            client_ep.close().await;
        });

        let mut caller = TcpStream::connect(frontend_addr).await.unwrap();
        caller
            .write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .await
            .unwrap();
        let mut resp = Vec::new();
        caller.read_to_end(&mut resp).await.unwrap();
        drop(caller);
        let resp_str = String::from_utf8_lossy(&resp);
        assert!(resp_str.ends_with("suimon-v2"), "unexpected response: {resp_str}");

        backend_task.await.unwrap();
        client_task.await.unwrap();
        server_task.await.unwrap();
        assert!(tx_bytes.load(Ordering::Relaxed) > 0);
        assert!(rx_bytes.load(Ordering::Relaxed) > 0);
    }
}
