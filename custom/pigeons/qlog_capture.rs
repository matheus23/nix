use std::{
    collections::BTreeMap,
    env, fs,
    net::SocketAddr,
    path::PathBuf,
    sync::Arc,
    time::Instant,
};

use iroh::endpoint::{QlogConfig, QlogFactory, Side};
use noq_proto::ConnectionId;
use qlog_hexane::{QlogHexaneWriter, TraceMeta, WriterConfig};

#[derive(Debug)]
pub(crate) struct HexaneQlogFactory {
    db_path: PathBuf,
    base_meta: TraceMeta,
    max_db_bytes: Option<u64>,
    zstd_level: Option<i32>,
    chunk_events: u32,
}

impl HexaneQlogFactory {
    /// Returns `Some` when `PIGEONS_QLOG_DB` is set in the environment.
    pub(crate) fn from_env(default_role: &str) -> Option<Arc<dyn QlogFactory>> {
        let db_path = env::var_os("PIGEONS_QLOG_DB").filter(|v| !v.is_empty())?;
        let db_path = PathBuf::from(db_path);

        let host = env::var("PIGEONS_QLOG_HOST")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(|| {
                fs::read_to_string("/etc/hostname")
                    .ok()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
            });

        let pigeons_name = option_env!("PIGEONS_BUILD_FLAVOR").unwrap_or("pigeons");

        let flavor = env::var("PIGEONS_QLOG_FLAVOR")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| pigeons_name.to_owned());

        let role = env::var("PIGEONS_QLOG_ROLE")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| default_role.to_owned());

        let max_db_bytes = env::var("PIGEONS_QLOG_MAX_MB")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .map(|mb| mb.saturating_mul(1024 * 1024))
            .or(Some(500 * 1024 * 1024));

        let zstd_level = match env::var("PIGEONS_QLOG_ZSTD_LEVEL")
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
        {
            Some(0) => None,
            Some(lvl) => Some(lvl),
            None => Some(9),
        };

        let chunk_events = env::var("PIGEONS_QLOG_CHUNK_EVENTS")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(16384);

        let mut extra = BTreeMap::new();
        extra.insert("pigeons_name".to_owned(), pigeons_name.to_owned());
        extra.insert(
            "pigeons_version".to_owned(),
            env!("CARGO_PKG_VERSION").to_owned(),
        );
        if let Some(commit) = option_env!("PIGEONS_BUILD_PIGEONS_COMMIT") {
            extra.insert("pigeons_commit".to_owned(), commit.to_owned());
        }
        if let Ok(raw) = env::var("PIGEONS_QLOG_META") {
            for pair in raw.split(',').filter(|s| !s.is_empty()) {
                if let Some((k, v)) = pair.split_once('=') {
                    extra.insert(k.trim().to_owned(), v.trim().to_owned());
                }
            }
        }

        let base_meta = TraceMeta {
            cid: None,
            side: None,
            host,
            flavor: Some(flavor.clone()),
            role: Some(role.clone()),
            iroh_version: option_env!("PIGEONS_BUILD_IROH_VERSION").map(str::to_owned),
            iroh_commit: option_env!("PIGEONS_BUILD_IROH_COMMIT").map(str::to_owned),
            noq_version: option_env!("PIGEONS_BUILD_NOQ_VERSION").map(str::to_owned),
            noq_commit: option_env!("PIGEONS_BUILD_NOQ_COMMIT").map(str::to_owned),
            extra,
        };

        tracing::info!(
            db = %db_path.display(),
            flavor = %flavor,
            role = %role,
            "qlog-hexane capture enabled"
        );

        Some(Arc::new(Self {
            db_path,
            base_meta,
            max_db_bytes,
            zstd_level,
            chunk_events,
        }))
    }
}

impl QlogFactory for HexaneQlogFactory {
    fn for_connection(
        &self,
        side: Side,
        #[cfg(iroh_lab)] _remote: Option<SocketAddr>,
        #[cfg(not(iroh_lab))] _remote: SocketAddr,
        initial_dst_cid: ConnectionId,
        _now: Instant,
    ) -> Option<QlogConfig> {
        let mut meta = self.base_meta.clone();
        meta.cid = Some(initial_dst_cid.to_string());
        meta.side = Some(format!("{side:?}").to_lowercase());

        let mut cfg = WriterConfig::new(&self.db_path);
        cfg.meta = meta;
        cfg.embed_meta_in_header = true;
        cfg.chunk_events = self.chunk_events;
        cfg.zstd_level = self.zstd_level;
        cfg.max_db_bytes = self.max_db_bytes;

        let writer = QlogHexaneWriter::spawn(cfg);
        let mut qlog_cfg = QlogConfig::new(Box::new(writer));
        qlog_cfg.title(Some(format!(
            "{} {} ({:?})",
            self.base_meta.flavor.as_deref().unwrap_or("pigeons"),
            self.base_meta.role.as_deref().unwrap_or("unknown"),
            side
        )));
        Some(qlog_cfg)
    }
}
