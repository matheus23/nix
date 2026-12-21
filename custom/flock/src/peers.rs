use std::{
    collections::HashMap,
    sync::RwLock,
    time::{Duration, Instant},
};

use anyhow::{Result, anyhow};
use iroh::{Endpoint, EndpointId, endpoint::Connection};
use tracing::{debug, info};

use crate::{
    config::PeerConfig,
    protocol::{NIX_CACHE_ALPN, PORT_FORWARD_ALPN, PeerStatus},
};

pub struct PeerManager {
    endpoint: Endpoint,
    allowed: HashMap<EndpointId, String>,
    order: Vec<EndpointId>,
    mdns_seen: RwLock<HashMap<EndpointId, Instant>>,
    backoff_until: RwLock<HashMap<EndpointId, Instant>>,
    conns: RwLock<HashMap<(EndpointId, &'static [u8]), Connection>>,
    cache_connect_timeout: Duration,
    clipboard_connect_timeout: Duration,
    backoff: Duration,
}

impl PeerManager {
    pub fn new(
        endpoint: Endpoint,
        peer_configs: &[PeerConfig],
        cache_connect_timeout: Duration,
        clipboard_connect_timeout: Duration,
        backoff: Duration,
    ) -> Result<Self> {
        let local_id = endpoint.id();
        let mut allowed = HashMap::new();
        let mut order = Vec::new();
        for p in peer_configs {
            let id = p.endpoint_id()?;
            if id == local_id {
                continue;
            }
            if allowed.insert(id, p.name.clone()).is_none() {
                order.push(id);
            }
        }
        Ok(Self {
            endpoint,
            allowed,
            order,
            mdns_seen: RwLock::new(HashMap::new()),
            backoff_until: RwLock::new(HashMap::new()),
            conns: RwLock::new(HashMap::new()),
            cache_connect_timeout,
            clipboard_connect_timeout,
            backoff,
        })
    }

    pub fn local_id(&self) -> EndpointId {
        self.endpoint.id()
    }

    pub fn is_allowed(&self, id: &EndpointId) -> bool {
        self.allowed.contains_key(id)
    }

    pub fn is_mdns_lan(&self, id: &EndpointId) -> bool {
        self.mdns_seen.read().unwrap().contains_key(id)
    }

    pub fn peer_name(&self, id: &EndpointId) -> String {
        self.allowed
            .get(id)
            .cloned()
            .unwrap_or_else(|| id.fmt_short().to_string())
    }

    /// Resolves a peer by configured name (case-insensitive) or EndpointId (full or prefix).
    pub fn resolve_peer(&self, query: &str) -> Option<(EndpointId, String)> {
        let q = query.trim();
        if q.is_empty() {
            return None;
        }
        // 1. Exact case-insensitive name match
        for (&id, name) in &self.allowed {
            if name.eq_ignore_ascii_case(q) {
                return Some((id, name.clone()));
            }
        }
        // 2. Exact full EndpointId match
        if let Ok(parsed) = q.parse::<EndpointId>()
            && let Some(name) = self.allowed.get(&parsed)
        {
            return Some((parsed, name.clone()));
        }
        // 3. Unique EndpointId prefix match
        let matches: Vec<(EndpointId, String)> = self
            .allowed
            .iter()
            .filter(|(id, _)| id.to_string().starts_with(q))
            .map(|(&id, name)| (id, name.clone()))
            .collect();
        if matches.len() == 1 {
            return matches.into_iter().next();
        }
        None
    }

    pub fn on_mdns_discovered(&self, id: EndpointId) {
        if !self.is_allowed(&id) {
            return;
        }
        info!(peer = %self.peer_name(&id), id = %id.fmt_short(), "mDNS discovered peer on LAN");
        self.mdns_seen
            .write()
            .unwrap()
            .insert(id, Instant::now());
        // Peer just showed up on LAN; drop any unreachable backoff immediately.
        self.backoff_until.write().unwrap().remove(&id);
    }

    pub fn on_mdns_expired(&self, id: EndpointId) {
        if self.mdns_seen.write().unwrap().remove(&id).is_some() {
            debug!(peer = %self.peer_name(&id), id = %id.fmt_short(), "mDNS peer expired");
        }
    }

    /// Returns configured peers with mDNS-discovered LAN peers first.
    pub fn ordered_peers(&self) -> Vec<EndpointId> {
        let mdns = self.mdns_seen.read().unwrap();
        let mut lan = Vec::new();
        let mut other = Vec::new();
        for &id in &self.order {
            if mdns.contains_key(&id) {
                lan.push(id);
            } else {
                other.push(id);
            }
        }
        lan.extend(other);
        lan
    }

    /// Connect with strict fast-fail timeout and short backoff for Nix cache queries.
    pub async fn connect_cache(&self, peer: EndpointId) -> Result<Connection> {
        self.connect_inner(peer, NIX_CACHE_ALPN, self.cache_connect_timeout, true)
            .await
    }

    /// Connect for clipboard pushes (slightly longer timeout so off-LAN relay works).
    pub async fn connect_clipboard(
        &self,
        peer: EndpointId,
        alpn: &'static [u8],
    ) -> Result<Connection> {
        self.connect_inner(peer, alpn, self.clipboard_connect_timeout, false)
            .await
    }

    /// Connect for 1:1 port forwarding tunnels (generous timeout so relay fallback works).
    pub async fn connect_tunnel(&self, peer: EndpointId) -> Result<Connection> {
        self.connect_inner(
            peer,
            PORT_FORWARD_ALPN,
            self.clipboard_connect_timeout.max(Duration::from_secs(4)),
            false,
        )
        .await
    }

    async fn connect_inner(
        &self,
        peer: EndpointId,
        alpn: &'static [u8],
        timeout: Duration,
        use_backoff: bool,
    ) -> Result<Connection> {
        if let Some(conn) = self.conns.read().unwrap().get(&(peer, alpn)).cloned() {
            if conn.close_reason().is_none() {
                return Ok(conn);
            }
        }

        if use_backoff
            && let Some(&until) = self.backoff_until.read().unwrap().get(&peer)
            && Instant::now() < until
        {
            return Err(anyhow!("peer {} in unreachable backoff", self.peer_name(&peer)));
        }

        match tokio::time::timeout(timeout, self.endpoint.connect(peer, alpn)).await {
            Ok(Ok(conn)) => {
                self.conns
                    .write()
                    .unwrap()
                    .insert((peer, alpn), conn.clone());
                self.backoff_until.write().unwrap().remove(&peer);
                Ok(conn)
            }
            Ok(Err(err)) => {
                if use_backoff {
                    self.mark_unreachable(peer);
                }
                Err(anyhow!("connect to {} failed: {err}", self.peer_name(&peer)))
            }
            Err(_) => {
                if use_backoff {
                    self.mark_unreachable(peer);
                }
                Err(anyhow!(
                    "connect to {} timed out after {}ms",
                    self.peer_name(&peer),
                    timeout.as_millis()
                ))
            }
        }
    }

    pub fn invalidate(&self, peer: EndpointId, alpn: &'static [u8]) {
        self.conns.write().unwrap().remove(&(peer, alpn));
    }

    pub fn mark_unreachable(&self, peer: EndpointId) {
        self.backoff_until
            .write()
            .unwrap()
            .insert(peer, Instant::now() + self.backoff);
    }

    pub fn status_snapshot(&self) -> Vec<PeerStatus> {
        let mdns = self.mdns_seen.read().unwrap();
        let backoff = self.backoff_until.read().unwrap();
        let conns = self.conns.read().unwrap();
        let now = Instant::now();

        self.order
            .iter()
            .map(|&id| {
                let connected_cache = conns
                    .get(&(id, NIX_CACHE_ALPN))
                    .is_some_and(|c| c.close_reason().is_none());
                let in_backoff = backoff.get(&id).is_some_and(|&until| now < until);
                PeerStatus {
                    name: self.peer_name(&id),
                    id: id.to_string(),
                    mdns_lan: mdns.contains_key(&id),
                    connected_cache,
                    in_backoff,
                }
            })
            .collect()
    }
}
