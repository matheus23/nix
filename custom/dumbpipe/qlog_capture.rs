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

fn env_non_empty(primary: &str, fallback: Option<&str>) -> Option<String> {
    if let Ok(val) = env::var(primary) {
        if !val.is_empty() {
            return Some(val);
        }
    }
    if let Some(fb) = fallback {
        if let Ok(val) = env::var(fb) {
            if !val.is_empty() {
                return Some(val);
            }
        }
    }
    None
}

#[derive(Debug)]
pub(crate) struct HexaneQlogFactory {
    db_path: PathBuf,
    base_meta: TraceMeta,
    max_db_bytes: Option<u64>,
    zstd_level: Option<i32>,
    chunk_events: u32,
}

impl HexaneQlogFactory {
    /// Returns `Some` when `DUMBPIPE_QLOG_DB` (or fallback `PIGEONS_QLOG_DB`) is set.
    /// Setting `DUMBPIPE_QLOG_DB=""` explicitly disables capture even if `PIGEONS_QLOG_DB` is set.
    pub(crate) fn from_env(default_role: &str) -> Option<Arc<dyn QlogFactory>> {
        let db_path = match env::var_os("DUMBPIPE_QLOG_DB") {
            Some(v) if v.is_empty() => return None,
            Some(v) => PathBuf::from(v),
            None => PathBuf::from(env::var_os("PIGEONS_QLOG_DB").filter(|v| !v.is_empty())?),
        };

        let host = env_non_empty("DUMBPIPE_QLOG_HOST", Some("PIGEONS_QLOG_HOST")).or_else(|| {
            fs::read_to_string("/etc/hostname")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        });

        let dumbpipe_name = option_env!("DUMBPIPE_BUILD_FLAVOR").unwrap_or("dumbpipe-lab");

        let flavor = env_non_empty("DUMBPIPE_QLOG_FLAVOR", None)
            .unwrap_or_else(|| dumbpipe_name.to_owned());

        let role = env_non_empty("DUMBPIPE_QLOG_ROLE", None)
            .unwrap_or_else(|| default_role.to_owned());

        let max_db_bytes = env_non_empty("DUMBPIPE_QLOG_MAX_MB", Some("PIGEONS_QLOG_MAX_MB"))
            .and_then(|s| s.parse::<u64>().ok())
            .map(|mb| mb.saturating_mul(1024 * 1024))
            .or(Some(500 * 1024 * 1024));

        let zstd_level = match env_non_empty(
            "DUMBPIPE_QLOG_ZSTD_LEVEL",
            Some("PIGEONS_QLOG_ZSTD_LEVEL"),
        )
        .and_then(|s| s.parse::<i32>().ok())
        {
            Some(0) => None,
            Some(lvl) => Some(lvl),
            None => Some(9),
        };

        let chunk_events = env_non_empty(
            "DUMBPIPE_QLOG_CHUNK_EVENTS",
            Some("PIGEONS_QLOG_CHUNK_EVENTS"),
        )
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(16384);

        let mut extra = BTreeMap::new();
        extra.insert("dumbpipe_name".to_owned(), dumbpipe_name.to_owned());
        extra.insert(
            "dumbpipe_version".to_owned(),
            env!("CARGO_PKG_VERSION").to_owned(),
        );
        if let Some(commit) = option_env!("DUMBPIPE_BUILD_DUMBPIPE_COMMIT") {
            extra.insert("dumbpipe_commit".to_owned(), commit.to_owned());
        }
        if let Ok(raw) = env::var("DUMBPIPE_QLOG_META") {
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
            iroh_version: option_env!("DUMBPIPE_BUILD_IROH_VERSION").map(str::to_owned),
            iroh_commit: option_env!("DUMBPIPE_BUILD_IROH_COMMIT").map(str::to_owned),
            noq_version: option_env!("DUMBPIPE_BUILD_NOQ_VERSION").map(str::to_owned),
            noq_commit: option_env!("DUMBPIPE_BUILD_NOQ_COMMIT").map(str::to_owned),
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
            self.base_meta.flavor.as_deref().unwrap_or("dumbpipe-lab"),
            self.base_meta.role.as_deref().unwrap_or("unknown"),
            side
        )));
        Some(qlog_cfg)
    }
}
