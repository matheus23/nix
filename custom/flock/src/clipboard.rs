use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use anyhow::{Result, bail};
use bytes::Bytes;
use iroh::{
    endpoint::Connection,
    protocol::{AcceptError, ProtocolHandler},
};
use n0_future::StreamExt;
use sha2::{Digest, Sha256};
use tokio::{net::UnixStream, sync::broadcast};
use tracing::{debug, info, warn};
use zbus::proxy;

use crate::{
    peers::PeerManager,
    protocol::{
        CLIPBOARD_ALPN, ClipboardMeta, IpcRequest, IpcResponse, read_frame, read_json, write_frame,
        write_json,
    },
};

const ECHO_TTL: Duration = Duration::from_secs(5);
const ECHO_CAPACITY: usize = 16;

pub fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    data_encoding::HEXLOWER.encode(&digest)
}

/// Suppresses clipboard feedback loops when setting the local clipboard triggers an owner-changed event.
#[derive(Default)]
pub struct EchoGuard {
    recent: Mutex<VecDeque<(String, Instant)>>,
}

impl EchoGuard {
    pub fn record(&self, hash: &str) {
        let mut guard = self.recent.lock().unwrap();
        let now = Instant::now();
        while guard
            .front()
            .is_some_and(|(_, ts)| now.duration_since(*ts) > ECHO_TTL)
        {
            guard.pop_front();
        }
        if guard.len() >= ECHO_CAPACITY {
            guard.pop_front();
        }
        guard.push_back((hash.to_owned(), now));
    }

    pub fn is_recent(&self, hash: &str) -> bool {
        let mut guard = self.recent.lock().unwrap();
        let now = Instant::now();
        while guard
            .front()
            .is_some_and(|(_, ts)| now.duration_since(*ts) > ECHO_TTL)
        {
            guard.pop_front();
        }
        guard.iter().any(|(h, _)| h == hash)
    }
}

pub struct ClipboardHub {
    peers: Arc<PeerManager>,
    tx: broadcast::Sender<(ClipboardMeta, Bytes)>,
    echo: EchoGuard,
    max_bytes: usize,
}

impl ClipboardHub {
    pub fn new(peers: Arc<PeerManager>, max_bytes: usize) -> Self {
        let (tx, _) = broadcast::channel(16);
        Self {
            peers,
            tx,
            echo: EchoGuard::default(),
            max_bytes,
        }
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn subscribe(&self) -> broadcast::Receiver<(ClipboardMeta, Bytes)> {
        self.tx.subscribe()
    }

    pub fn subscriber_count(&self) -> usize {
        self.tx.receiver_count()
    }

    /// Receive a clipboard update from a remote peer and fan it out to local IPC subscribers.
    pub fn handle_remote(&self, meta: ClipboardMeta, data: Bytes) {
        if self.echo.is_recent(&meta.sha256) {
            debug!(hash = %&meta.sha256[..8], "ignoring echoed remote clipboard");
            return;
        }
        self.echo.record(&meta.sha256);
        info!(
            origin = %meta.origin,
            mime = %meta.mime,
            bytes = meta.size,
            "received clipboard update from peer"
        );
        let _ = self.tx.send((meta, data));
    }

    /// Push a local clipboard update to all configured peers.
    pub fn publish_local(self: &Arc<Self>, mut meta: ClipboardMeta, data: Bytes) {
        if data.is_empty() || data.len() > self.max_bytes {
            return;
        }
        if self.echo.is_recent(&meta.sha256) {
            debug!(hash = %&meta.sha256[..8], "suppressing local clipboard echo");
            return;
        }
        self.echo.record(&meta.sha256);
        meta.origin = self.peers.local_id().fmt_short().to_string();
        meta.size = data.len();

        let peers = self.peers.clone();
        for peer in peers.ordered_peers() {
            let peers = peers.clone();
            let meta = meta.clone();
            let data = data.clone();
            tokio::spawn(async move {
                if let Err(err) = push_to_peer(&peers, peer, &meta, &data).await {
                    debug!(peer = %peers.peer_name(&peer), %err, "clipboard push skipped");
                }
            });
        }
    }
}

async fn push_to_peer(
    peers: &PeerManager,
    peer: iroh::EndpointId,
    meta: &ClipboardMeta,
    data: &[u8],
) -> Result<()> {
    let conn = peers.connect_clipboard(peer, CLIPBOARD_ALPN).await?;
    let (mut send, mut recv) = match conn.open_bi().await {
        Ok(pair) => pair,
        Err(err) => {
            peers.invalidate(peer, CLIPBOARD_ALPN);
            return Err(err.into());
        }
    };
    write_json(&mut send, meta).await?;
    write_frame(&mut send, data).await?;
    send.finish()?;

    let mut ack = [0u8; 1];
    let _ = tokio::io::AsyncReadExt::read_exact(&mut recv, &mut ack).await;
    debug!(
        peer = %peers.peer_name(&peer),
        mime = %meta.mime,
        bytes = data.len(),
        "pushed clipboard update"
    );
    Ok(())
}

#[derive(Clone)]
pub struct ClipboardHandler {
    peers: Arc<PeerManager>,
    hub: Arc<ClipboardHub>,
}

impl std::fmt::Debug for ClipboardHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClipboardHandler").finish()
    }
}

impl ClipboardHandler {
    pub fn new(peers: Arc<PeerManager>, hub: Arc<ClipboardHub>) -> Self {
        Self { peers, hub }
    }
}

impl ProtocolHandler for ClipboardHandler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        let remote = connection.remote_id();
        if !self.peers.is_allowed(&remote) {
            warn!(id = %remote.fmt_short(), "rejected unauthorized clipboard peer");
            connection.close(1u32.into(), b"unauthorized");
            return Ok(());
        }

        loop {
            let (mut send, mut recv) = match connection.accept_bi().await {
                Ok(pair) => pair,
                Err(_) => break,
            };
            let hub = self.hub.clone();
            let peer_name = self.peers.peer_name(&remote);
            tokio::spawn(async move {
                match read_clipboard_stream(&mut recv, hub.max_bytes()).await {
                    Ok((mut meta, data)) => {
                        meta.origin = peer_name;
                        hub.handle_remote(meta, data);
                        let _ = tokio::io::AsyncWriteExt::write_all(&mut send, &[1u8]).await;
                        let _ = send.finish();
                    }
                    Err(err) => {
                        debug!(%err, "invalid clipboard frame from peer");
                    }
                }
            });
        }
        Ok(())
    }
}

async fn read_clipboard_stream(
    recv: &mut iroh::endpoint::RecvStream,
    max_bytes: usize,
) -> Result<(ClipboardMeta, Bytes)> {
    let mut meta: ClipboardMeta = read_json(recv).await?;
    if meta.size > max_bytes {
        bail!("clipboard payload {} exceeds limit {}", meta.size, max_bytes);
    }
    let data = read_frame(recv, max_bytes).await?;
    let actual_hash = sha256_hex(&data);
    meta.sha256 = actual_hash;
    meta.size = data.len();
    Ok((meta, Bytes::from(data)))
}

#[proxy(
    interface = "de.philipp.Flock.Clipboard",
    default_service = "de.philipp.Flock.Clipboard",
    default_path = "/de/philipp/Flock/Clipboard"
)]
trait GnomeClipboard {
    fn set(&self, mime: &str, data: &[u8]) -> zbus::Result<()>;

    #[zbus(signal)]
    fn changed(&self, mime: String, data: Vec<u8>) -> zbus::Result<()>;
}

/// User-session bridge connecting the GNOME Shell extension (session D-Bus) to flock daemon IPC.
pub async fn run_clipboard_bridge(ipc_socket: PathBuf, max_bytes: usize) -> Result<()> {
    let dbus = zbus::Connection::session().await?;
    let proxy = GnomeClipboardProxy::new(&dbus).await?;
    let echo = Arc::new(EchoGuard::default());

    info!(socket = %ipc_socket.display(), "flock clipboard bridge started");

    loop {
        if let Err(err) = bridge_once(&ipc_socket, &proxy, &echo, max_bytes).await {
            warn!(%err, "clipboard bridge disconnected, retrying in 2s");
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    }
}

async fn bridge_once(
    ipc_socket: &PathBuf,
    proxy: &GnomeClipboardProxy<'_>,
    echo: &Arc<EchoGuard>,
    max_bytes: usize,
) -> Result<()> {
    let mut sub_stream = UnixStream::connect(ipc_socket).await?;
    write_json(&mut sub_stream, &IpcRequest::SubscribeClipboard).await?;

    let mut dbus_changes = proxy.receive_changed().await?;

    let ipc_socket_pub = ipc_socket.clone();
    let echo_pub = echo.clone();
    let mut push_task = tokio::spawn(async move {
        while let Some(signal) = dbus_changes.next().await {
            let Ok(args) = signal.args() else {
                continue;
            };
            if args.data.is_empty() || args.data.len() > max_bytes {
                continue;
            }
            let hash = sha256_hex(&args.data);
            if echo_pub.is_recent(&hash) {
                debug!(hash = %&hash[..8], "ignoring GNOME echo after remote set");
                continue;
            }
            echo_pub.record(&hash);
            let meta = ClipboardMeta {
                origin: String::new(),
                sha256: hash,
                mime: args.mime,
                size: args.data.len(),
            };
            if let Err(err) = publish_over_ipc(&ipc_socket_pub, &meta, &args.data).await {
                warn!(%err, "failed to forward local clipboard to daemon");
                break;
            }
        }
    });

    let recv_res: Result<()> = loop {
        tokio::select! {
            _ = &mut push_task => {
                break Err(anyhow::anyhow!("D-Bus clipboard stream ended"));
            }
            resp = read_json::<_, IpcResponse>(&mut sub_stream) => {
                match resp? {
                    IpcResponse::RemoteClipboard(meta) => {
                        let data = read_frame(&mut sub_stream, max_bytes).await?;
                        echo.record(&meta.sha256);
                        if let Err(err) = proxy.set(&meta.mime, &data).await {
                            warn!(%err, mime = %meta.mime, "failed to set GNOME clipboard");
                        } else {
                            debug!(origin = %meta.origin, mime = %meta.mime, bytes = data.len(), "applied remote clipboard");
                        }
                    }
                    IpcResponse::Ok => {}
                    IpcResponse::Error(msg) => bail!("daemon IPC error: {msg}"),
                    IpcResponse::Status(_) | IpcResponse::Telemetry(_) => {}
                }
            }
        }
    };

    push_task.abort();
    recv_res
}

async fn publish_over_ipc(ipc_socket: &PathBuf, meta: &ClipboardMeta, data: &[u8]) -> Result<()> {
    let mut stream = UnixStream::connect(ipc_socket).await?;
    write_json(&mut stream, &IpcRequest::PublishClipboard(meta.clone())).await?;
    write_frame(&mut stream, data).await?;
    let _resp: IpcResponse = read_json(&mut stream).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use iroh::{Endpoint, address_lookup::MemoryLookup, endpoint::presets, protocol::Router};
    use crate::config::PeerConfig;

    #[test]
    fn echo_guard_deduplicates_recent_hashes() {
        let guard = EchoGuard::default();
        let hash = sha256_hex(b"hello world");
        assert!(!guard.is_recent(&hash));
        guard.record(&hash);
        assert!(guard.is_recent(&hash));
        assert!(!guard.is_recent(&sha256_hex(b"other")));
    }

    #[tokio::test]
    async fn clipboard_syncs_between_peers_over_iroh() -> Result<()> {
        let lookup_a = MemoryLookup::new();
        let lookup_b = MemoryLookup::new();

        let ep_a = Endpoint::builder(presets::Minimal)
            .address_lookup(lookup_a.clone())
            .bind()
            .await?;
        let ep_b = Endpoint::builder(presets::Minimal)
            .address_lookup(lookup_b.clone())
            .bind()
            .await?;

        lookup_a.add_endpoint_info(ep_b.addr());
        lookup_b.add_endpoint_info(ep_a.addr());

        let peers_a = Arc::new(PeerManager::new(
            ep_a.clone(),
            &[PeerConfig {
                name: "b".into(),
                id: ep_b.id().to_string(),
            }],
            Duration::from_millis(200),
            Duration::from_secs(2),
            Duration::from_secs(10),
        )?);
        let peers_b = Arc::new(PeerManager::new(
            ep_b.clone(),
            &[PeerConfig {
                name: "a".into(),
                id: ep_a.id().to_string(),
            }],
            Duration::from_millis(200),
            Duration::from_secs(2),
            Duration::from_secs(10),
        )?);

        let hub_a = Arc::new(ClipboardHub::new(peers_a.clone(), 1024 * 1024));
        let hub_b = Arc::new(ClipboardHub::new(peers_b.clone(), 1024 * 1024));
        let mut rx_b = hub_b.subscribe();

        let router_b = Router::builder(ep_b.clone())
            .accept(CLIPBOARD_ALPN, ClipboardHandler::new(peers_b, hub_b))
            .spawn();

        let payload = Bytes::from_static(b"copied on desktop");
        hub_a.publish_local(
            ClipboardMeta {
                origin: String::new(),
                sha256: sha256_hex(&payload),
                mime: "text/plain;charset=utf-8".into(),
                size: payload.len(),
            },
            payload.clone(),
        );

        let (meta, data) = tokio::time::timeout(Duration::from_secs(5), rx_b.recv()).await??;
        assert_eq!(meta.origin, "a");
        assert_eq!(meta.mime, "text/plain;charset=utf-8");
        assert_eq!(data, payload);

        router_b.shutdown().await?;
        Ok(())
    }
}
