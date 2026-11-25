mod clipboard;
mod config;
mod ipc;
mod nix_cache;
mod peers;
mod protocol;
mod telemetry;

use std::{fs, path::PathBuf, sync::Arc};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use iroh::{Endpoint, endpoint::presets, protocol::Router};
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
    protocol::{CLIPBOARD_ALPN, NIX_CACHE_ALPN, TELEMETRY_ALPN},
    telemetry::{TelemetryHandler, TelemetryHub},
};

#[derive(Parser)]
#[command(
    name = "flock",
    about = "Flock — multi-machine monitor, clipboard & Nix cache sync (run with no args to open the UI)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run the system daemon (iroh endpoint, mDNS-SD, Nix cache proxy, clipboard hub).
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
    }
}

async fn run_daemon(config_path: PathBuf) -> Result<()> {
    let cfg = Config::load(&config_path)?;
    let secret_key = load_or_create_secret_key(&cfg.secret_key_path)?;

    let endpoint = Endpoint::builder(presets::N0)
        .secret_key(secret_key)
        .bind()
        .await?;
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
    let clipboard_hub = Arc::new(ClipboardHub::new(peers.clone(), cfg.max_clipboard_bytes));
    let telemetry_hub = Arc::new(TelemetryHub::new(peers.clone(), cache_stats.clone()));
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
    ));

    let mut sigterm =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    tokio::select! {
        _ = tokio::signal::ctrl_c() => info!("received SIGINT, shutting down"),
        _ = sigterm.recv() => info!("received SIGTERM, shutting down"),
        res = proxy_task => warn!(?res, "nix cache proxy exited"),
        res = ipc_task => warn!(?res, "IPC server exited"),
    }

    router.shutdown().await?;
    Ok(())
}
