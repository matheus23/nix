use std::{fs, net::SocketAddr, os::unix::fs::PermissionsExt, path::{Path, PathBuf}, sync::Arc};

use anyhow::Result;
use bytes::Bytes;
use tokio::{
    net::{UnixListener, UnixStream},
    sync::broadcast,
};
use tracing::{debug, info};

use crate::{
    clipboard::ClipboardHub,
    nix_cache::CacheStats,
    peers::PeerManager,
    protocol::{
        ActiveTunnel, DaemonStatus, HostPortsSnapshot, IpcRequest, IpcResponse,
        MAX_TELEMETRY_FRAME, read_frame, read_json, read_json_max, write_frame, write_json,
    },
    telemetry::TelemetryHub,
    tunnels::TunnelManager,
};

pub async fn run_ipc_server(
    socket_path: PathBuf,
    cache_listen_addr: SocketAddr,
    peers: Arc<PeerManager>,
    cache_stats: Arc<CacheStats>,
    clipboard: Arc<ClipboardHub>,
    telemetry: Arc<TelemetryHub>,
    tunnels: Arc<TunnelManager>,
) -> Result<()> {
    if let Some(parent) = socket_path.parent() {
        fs::create_dir_all(parent)?;
    }
    if socket_path.exists() {
        let _ = fs::remove_file(&socket_path);
    }

    let listener = UnixListener::bind(&socket_path)?;
    fs::set_permissions(&socket_path, fs::Permissions::from_mode(0o660))?;
    info!(socket = %socket_path.display(), "flock IPC server listening");

    loop {
        let (stream, _) = listener.accept().await?;
        let peers = peers.clone();
        let cache_stats = cache_stats.clone();
        let clipboard = clipboard.clone();
        let telemetry = telemetry.clone();
        let tunnels = tunnels.clone();
        tokio::spawn(async move {
            if let Err(err) = handle_ipc_client(
                stream,
                cache_listen_addr,
                peers,
                cache_stats,
                clipboard,
                telemetry,
                tunnels,
            )
            .await
            {
                debug!(%err, "IPC client disconnected");
            }
        });
    }
}

async fn handle_ipc_client(
    mut stream: UnixStream,
    cache_listen_addr: SocketAddr,
    peers: Arc<PeerManager>,
    cache_stats: Arc<CacheStats>,
    clipboard: Arc<ClipboardHub>,
    telemetry: Arc<TelemetryHub>,
    tunnels: Arc<TunnelManager>,
) -> Result<()> {
    let req: IpcRequest = read_json(&mut stream).await?;
    match req {
        IpcRequest::Status => {
            let status = DaemonStatus {
                endpoint_id: peers.local_id().to_string(),
                cache_listen_addr: cache_listen_addr.to_string(),
                peers: peers.status_snapshot(),
                cache: cache_stats.snapshot(),
                clipboard_subscribers: clipboard.subscriber_count(),
            };
            write_json(&mut stream, &IpcResponse::Status(status)).await?;
        }
        IpcRequest::PublishClipboard(meta) => {
            let data = read_frame(&mut stream, clipboard.max_bytes()).await?;
            clipboard.publish_local(meta, Bytes::from(data));
            write_json(&mut stream, &IpcResponse::Ok).await?;
        }
        IpcRequest::SubscribeClipboard => {
            let mut rx = clipboard.subscribe();
            loop {
                match rx.recv().await {
                    Ok((meta, data)) => {
                        write_json(&mut stream, &IpcResponse::RemoteClipboard(meta)).await?;
                        write_frame(&mut stream, &data).await?;
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        }
        IpcRequest::SubscribeTelemetry => {
            let (tx, mut rx) = tokio::sync::mpsc::channel(64);
            telemetry.spawn_fleet_stream(tx);
            while let Some(msg) = rx.recv().await {
                if write_json(&mut stream, &IpcResponse::Telemetry(msg))
                    .await
                    .is_err()
                {
                    break;
                }
            }
        }
        IpcRequest::ListTunnels => {
            write_json(&mut stream, &IpcResponse::Tunnels(tunnels.list())).await?;
        }
        IpcRequest::StartTunnel { peer, port } => match tunnels.start_tunnel(&peer, port).await {
            Ok(tunnel) => {
                write_json(&mut stream, &IpcResponse::TunnelStarted(tunnel)).await?;
            }
            Err(err) => {
                write_json(&mut stream, &IpcResponse::Error(err.to_string())).await?;
            }
        },
        IpcRequest::StopTunnel { port } => match tunnels.stop_tunnel(port) {
            Ok(()) => {
                write_json(&mut stream, &IpcResponse::Ok).await?;
            }
            Err(err) => {
                write_json(&mut stream, &IpcResponse::Error(err.to_string())).await?;
            }
        },
        IpcRequest::ListPorts => {
            let snapshot = telemetry.fleet_ports_snapshot().await;
            write_json(&mut stream, &IpcResponse::Ports(snapshot)).await?;
        }
    }
    Ok(())
}

pub async fn query_status(socket_path: &Path) -> Result<DaemonStatus> {
    let mut stream = UnixStream::connect(socket_path).await?;
    write_json(&mut stream, &IpcRequest::Status).await?;
    match read_json::<_, IpcResponse>(&mut stream).await? {
        IpcResponse::Status(status) => Ok(status),
        IpcResponse::Error(msg) => anyhow::bail!("daemon returned error: {msg}"),
        other => anyhow::bail!("unexpected IPC response: {other:?}"),
    }
}

pub async fn query_ports(socket_path: &Path) -> Result<Vec<HostPortsSnapshot>> {
    let mut stream = UnixStream::connect(socket_path).await?;
    write_json(&mut stream, &IpcRequest::ListPorts).await?;
    match read_json_max::<_, IpcResponse>(&mut stream, MAX_TELEMETRY_FRAME).await? {
        IpcResponse::Ports(ports) => Ok(ports),
        IpcResponse::Error(msg) => anyhow::bail!("{msg}"),
        other => anyhow::bail!("unexpected IPC response: {other:?}"),
    }
}

pub async fn query_tunnels(socket_path: &Path) -> Result<Vec<ActiveTunnel>> {
    let mut stream = UnixStream::connect(socket_path).await?;
    write_json(&mut stream, &IpcRequest::ListTunnels).await?;
    match read_json::<_, IpcResponse>(&mut stream).await? {
        IpcResponse::Tunnels(list) => Ok(list),
        IpcResponse::Error(msg) => anyhow::bail!("{msg}"),
        other => anyhow::bail!("unexpected IPC response: {other:?}"),
    }
}

pub async fn start_tunnel(socket_path: &Path, peer: String, port: u16) -> Result<ActiveTunnel> {
    let mut stream = UnixStream::connect(socket_path).await?;
    write_json(&mut stream, &IpcRequest::StartTunnel { peer, port }).await?;
    match read_json::<_, IpcResponse>(&mut stream).await? {
        IpcResponse::TunnelStarted(t) => Ok(t),
        IpcResponse::Error(msg) => anyhow::bail!("{msg}"),
        other => anyhow::bail!("unexpected IPC response: {other:?}"),
    }
}

pub async fn stop_tunnel(socket_path: &Path, port: u16) -> Result<()> {
    let mut stream = UnixStream::connect(socket_path).await?;
    write_json(&mut stream, &IpcRequest::StopTunnel { port }).await?;
    match read_json::<_, IpcResponse>(&mut stream).await? {
        IpcResponse::Ok => Ok(()),
        IpcResponse::Error(msg) => anyhow::bail!("{msg}"),
        other => anyhow::bail!("unexpected IPC response: {other:?}"),
    }
}
