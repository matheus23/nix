mod clipboard;
mod config;
mod ipc;
mod nix_cache;
mod peers;
mod ports;
mod protocol;
mod qlog_capture;
mod telemetry;
mod tunnels;

use std::{fs, path::PathBuf, process::Command as ProcessCommand, sync::Arc};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use iroh::{
    Endpoint,
    endpoint::{QuicTransportConfig, presets},
    protocol::Router,
};
use iroh_mdns_sd::{DiscoveryEvent, MdnsAddressLookup};
use n0_future::StreamExt;
use tracing::{info, warn};

use crate::{
    clipboard::{ClipboardHandler, ClipboardHub},
    config::{
        Config, DEFAULT_CONFIG_PATH, DEFAULT_ENDPOINT_ID_PATH, DEFAULT_IPC_SOCKET,
        DEFAULT_MAX_CLIPBOARD_BYTES, load_or_create_secret_key, write_endpoint_id,
    },
    nix_cache::{CacheStats, NixCacheHandler},
    peers::PeerManager,
    ports::PortRegistry,
    protocol::{CLIPBOARD_ALPN, NIX_CACHE_ALPN, PORT_FORWARD_ALPN, TELEMETRY_ALPN},
    telemetry::{TelemetryHandler, TelemetryHub},
    tunnels::{PortForwardHandler, TunnelManager},
};

#[derive(Parser)]
#[command(
    name = "flock",
    about = "Flock — multi-machine monitor, port tunnels, clipboard & Nix cache sync (run with no args to open the UI)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run the system daemon (iroh endpoint, mDNS-SD, Nix cache proxy, clipboard hub, port tunnels).
    Daemon {
        #[arg(short, long, default_value = DEFAULT_CONFIG_PATH)]
        config: PathBuf,
    },
    /// Run the user-session clipboard bridge (GNOME Shell D-Bus <-> flock daemon).
    Clipboard {
        #[arg(short, long, default_value = DEFAULT_IPC_SOCKET)]
        socket: PathBuf,
        #[arg(long, default_value_t = DEFAULT_MAX_CLIPBOARD_BYTES)]
        max_bytes: usize,
    },
    /// Print this machine's iroh EndpointId.
    Id {
        #[arg(short, long, default_value = DEFAULT_CONFIG_PATH)]
        config: PathBuf,
    },
    /// Show live daemon status, peers, and cache statistics.
    Status {
        #[arg(short, long, default_value = DEFAULT_IPC_SOCKET)]
        socket: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// List discovered listening ports across this machine and connected peers.
    Ports {
        #[arg(short, long, default_value = DEFAULT_IPC_SOCKET)]
        socket: PathBuf,
        /// Include system/infrastructure ports (sshd, harmonia, etc.).
        #[arg(short, long)]
        all: bool,
        #[arg(long)]
        json: bool,
    },
    /// Start a 1:1 local port tunnel to a peer (e.g. `flock forward philipps-desktop:5174`).
    Forward {
        /// Target in `<peer>:<port>` form.
        target: String,
        #[arg(short, long, default_value = DEFAULT_IPC_SOCKET)]
        socket: PathBuf,
    },
    /// Start a 1:1 tunnel (if remote) and open `http://127.0.0.1:<port>` in your browser.
    Open {
        /// Target in `<peer>:<port>` form (or just `<port>` for localhost).
        target: String,
        #[arg(short, long, default_value = DEFAULT_IPC_SOCKET)]
        socket: PathBuf,
    },
    /// List active local 1:1 port tunnels.
    Tunnels {
        #[arg(short, long, default_value = DEFAULT_IPC_SOCKET)]
        socket: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Stop an active local port tunnel by port number.
    Stop {
        port: u16,
        #[arg(short, long, default_value = DEFAULT_IPC_SOCKET)]
        socket: PathBuf,
    },
}

fn parse_peer_port(target: &str) -> Result<(Option<String>, u16)> {
    if let Some((peer, port_str)) = target.rsplit_once(':') {
        let port: u16 = port_str
            .parse()
            .with_context(|| format!("invalid port in '{target}'"))?;
        let peer = peer.trim();
        if peer.is_empty() || peer.eq_ignore_ascii_case("localhost") || peer == "127.0.0.1" {
            Ok((None, port))
        } else {
            Ok((Some(peer.to_string()), port))
        }
    } else if let Ok(port) = target.parse::<u16>() {
        Ok((None, port))
    } else {
        bail!("expected `<peer>:<port>` (e.g. `philipps-desktop:5174`), got '{target}'");
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "flock=info".into()),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Command::Daemon { config } => run_daemon(config).await,
        Command::Clipboard { socket, max_bytes } => {
            clipboard::run_clipboard_bridge(socket, max_bytes).await
        }
        Command::Id { config } => {
            let cfg = Config::load(&config).unwrap_or_default();
            let id_path = if cfg.endpoint_id_path.exists() {
                cfg.endpoint_id_path
            } else {
                PathBuf::from(DEFAULT_ENDPOINT_ID_PATH)
            };
            if id_path.exists() {
                print!("{}", fs::read_to_string(&id_path)?);
            } else {
                let key = load_or_create_secret_key(&cfg.secret_key_path)?;
                println!("{}", key.public());
            }
            Ok(())
        }
        Command::Status { socket, json } => {
            let status = ipc::query_status(&socket)
                .await
                .with_context(|| format!("connecting to flock daemon at {}", socket.display()))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&status)?);
                return Ok(());
            }
            println!("Endpoint ID:    {}", status.endpoint_id);
            println!("Nix cache:      http://{}", status.cache_listen_addr);
            println!("Clipboard apps: {}", status.clipboard_subscribers);
            println!(
                "Cache stats:    {} reqs ({} hits, {} misses, {} errors, {} bytes)",
                status.cache.requests,
                status.cache.hits,
                status.cache.misses,
                status.cache.peer_errors,
                status.cache.bytes_served
            );
            if status.peers.is_empty() {
                println!("Peers:          (none configured)");
            } else {
                println!("Peers:");
                for p in status.peers {
                    let lan = if p.mdns_lan { "LAN(mDNS)" } else { "remote" };
                    let state = if p.connected_cache {
                        "connected"
                    } else if p.in_backoff {
                        "backoff"
                    } else {
                        "idle"
                    };
                    println!("  - {:<18} {}  [{} / {}]", p.name, p.id, lan, state);
                }
            }
            Ok(())
        }
        Command::Ports { socket, all, json } => {
            let hosts = ipc::query_ports(&socket)
                .await
                .with_context(|| format!("connecting to flock daemon at {}", socket.display()))?;
            let tunnels = ipc::query_tunnels(&socket).await.unwrap_or_default();
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "hosts": hosts,
                        "tunnels": tunnels,
                    }))?
                );
                return Ok(());
            }
            for host in hosts {
                let tag = if host.is_local {
                    "local"
                } else if host.online {
                    "online"
                } else {
                    "offline"
                };
                println!("=== {} ({}) ===", host.host_name, tag);
                let visible: Vec<_> = host
                    .ports
                    .iter()
                    .filter(|p| all || !p.is_system)
                    .collect();
                if visible.is_empty() {
                    println!("  (no listening ports)");
                    continue;
                }
                for p in visible {
                    let title = p
                        .http
                        .as_ref()
                        .and_then(|h| h.title.as_deref())
                        .map(|t| format!("\"{t}\" "))
                        .unwrap_or_default();
                    let kind = if p.http.is_some() { "http" } else { "tcp " };
                    let tunneled = tunnels
                        .iter()
                        .any(|t| t.port == p.port && t.peer_id == host.endpoint_id);
                    let tunnel_badge = if tunneled { " [TUNNELED]" } else { "" };
                    let cwd = p
                        .cwd
                        .as_deref()
                        .map(|c| format!("  {c}"))
                        .unwrap_or_default();
                    println!(
                        "  :{:<5} {}  {}{} (pid {}){}{}",
                        p.port, kind, title, p.comm, p.pid, cwd, tunnel_badge
                    );
                }
            }
            if !tunnels.is_empty() {
                println!("=== Active Tunnels ===");
                for t in tunnels {
                    println!(
                        "  {} -> {}:{}  ({} active, {} total conns)",
                        t.local_addr, t.peer_name, t.port, t.active_conns, t.total_conns
                    );
                }
            }
            Ok(())
        }
        Command::Forward { target, socket } => {
            let (peer, port) = parse_peer_port(&target)?;
            let Some(peer) = peer else {
                bail!("forward requires a remote peer, e.g. `flock forward philipps-desktop:{port}`");
            };
            let t = ipc::start_tunnel(&socket, peer, port).await?;
            println!("Tunnel active: {} -> {}:{}", t.local_addr, t.peer_name, t.port);
            Ok(())
        }
        Command::Open { target, socket } => {
            let (peer, port) = parse_peer_port(&target)?;
            if let Some(peer) = peer {
                let t = ipc::start_tunnel(&socket, peer, port).await?;
                println!("Tunnel active: {} -> {}:{}", t.local_addr, t.peer_name, t.port);
            }
            let url = format!("http://127.0.0.1:{port}");
            let status = ProcessCommand::new("xdg-open")
                .arg(&url)
                .status()
                .with_context(|| format!("launching xdg-open {url}"))?;
            if !status.success() {
                bail!("xdg-open exited with {status}");
            }
            Ok(())
        }
        Command::Tunnels { socket, json } => {
            let tunnels = ipc::query_tunnels(&socket)
                .await
                .with_context(|| format!("connecting to flock daemon at {}", socket.display()))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&tunnels)?);
                return Ok(());
            }
            if tunnels.is_empty() {
                println!("No active tunnels.");
            } else {
                for t in tunnels {
                    println!(
                        "{} -> {}:{}  (active={}, total={}, tx={}B, rx={}B)",
                        t.local_addr,
                        t.peer_name,
                        t.port,
                        t.active_conns,
                        t.total_conns,
                        t.bytes_tx,
                        t.bytes_rx
                    );
                }
            }
            Ok(())
        }
        Command::Stop { port, socket } => {
            ipc::stop_tunnel(&socket, port).await?;
            println!("Stopped tunnel on port {port}.");
            Ok(())
        }
    }
}

async fn run_daemon(config_path: PathBuf) -> Result<()> {
    let cfg = Config::load(&config_path)?;
    let secret_key = load_or_create_secret_key(&cfg.secret_key_path)?;

    let mut builder = Endpoint::builder(presets::N0).secret_key(secret_key);
    if let Some(qlog_factory) = qlog_capture::HexaneQlogFactory::from_env("daemon") {
        let transport = QuicTransportConfig::builder()
            .qlog_factory(qlog_factory)
            .build();
        builder = builder.transport_config(transport);
    }
    let endpoint = builder.bind().await?;
    let endpoint_id = endpoint.id();
    write_endpoint_id(&cfg.endpoint_id_path, endpoint_id)?;

    let mdns = MdnsAddressLookup::builder()
        .service_name(&cfg.mdns_service_name)
        .build(endpoint_id)?;
    let mut mdns_events = mdns.subscribe().await;
    endpoint
        .address_lookup()
        .context("endpoint address lookup unavailable")?
        .add(mdns);

    info!(
        id = %endpoint_id,
        mdns_service = %cfg.mdns_service_name,
        peers = cfg.peers.len(),
        "flock daemon started"
    );

    let peers = Arc::new(PeerManager::new(
        endpoint.clone(),
        &cfg.peers,
        cfg.connect_timeout(),
        cfg.clipboard_connect_timeout(),
        cfg.backoff(),
    )?);

    let cache_stats = Arc::new(CacheStats::default());
    let ports = Arc::new(PortRegistry::new());
    let tunnels = Arc::new(TunnelManager::new(peers.clone(), ports.clone()));
    let clipboard_hub = Arc::new(ClipboardHub::new(peers.clone(), cfg.max_clipboard_bytes));
    let telemetry_hub = Arc::new(TelemetryHub::new(
        peers.clone(),
        cache_stats.clone(),
        ports.clone(),
        tunnels.clone(),
    ));
    telemetry_hub.spawn_collector();

    let router = Router::builder(endpoint.clone())
        .accept(
            NIX_CACHE_ALPN,
            NixCacheHandler::new(peers.clone(), cfg.harmonia_addr),
        )
        .accept(
            CLIPBOARD_ALPN,
            ClipboardHandler::new(peers.clone(), clipboard_hub.clone()),
        )
        .accept(
            TELEMETRY_ALPN,
            TelemetryHandler::new(peers.clone(), telemetry_hub.clone()),
        )
        .accept(
            PORT_FORWARD_ALPN,
            PortForwardHandler::new(peers.clone(), tunnels.clone()),
        )
        .spawn();

    // Feed live mDNS-SD discovery events into PeerManager so LAN peers are preferred
    // and unreachable backoff clears immediately when a peer wakes up.
    let peers_mdns = peers.clone();
    tokio::spawn(async move {
        while let Some(event) = mdns_events.next().await {
            match event {
                DiscoveryEvent::Discovered { endpoint_info, .. } => {
                    peers_mdns.on_mdns_discovered(endpoint_info.endpoint_id);
                }
                DiscoveryEvent::Expired { endpoint_id } => {
                    peers_mdns.on_mdns_expired(endpoint_id);
                }
                _ => {}
            }
        }
    });

    let proxy_task = tokio::spawn(nix_cache::run_http_proxy(
        cfg.cache_listen_addr,
        peers.clone(),
        cache_stats.clone(),
    ));
    let ipc_task = tokio::spawn(ipc::run_ipc_server(
        cfg.ipc_socket.clone(),
        cfg.cache_listen_addr,
        peers.clone(),
        cache_stats.clone(),
        clipboard_hub.clone(),
        telemetry_hub.clone(),
        tunnels.clone(),
    ));

    let mut sigterm =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    tokio::select! {
        _ = tokio::signal::ctrl_c() => info!("received SIGINT, shutting down"),
        _ = sigterm.recv() => info!("received SIGTERM, shutting down"),
        res = proxy_task => warn!(?res, "nix cache proxy exited"),
        res = ipc_task => warn!(?res, "IPC server exited"),
    }

    tunnels.shutdown_all();
    router.shutdown().await?;
    Ok(())
}
