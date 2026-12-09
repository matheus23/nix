//! Background in-memory Btrfs CoW index worker with adaptive live `sync()`,
//! cooperative query cancellation, query caching, and native `pkexec` actions.
//!
//! Keeps `BtrfsIndex` off the GPUI UI thread, cancels any in-flight query immediately when the
//! user clicks somewhere else, serves revisited directories instantly from cache, and syncs
//! incrementally via `min_transid` without blocking UI navigation.

use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use btrfs_space_index::{
    BtrfsIndex, CancelToken, DEFAULT_PROXY_SOCKET, DiskSummary, ExploreView, FsHealth, GhostItem,
    InspectView, QueryError, SnapshotRow, WhatIfResult,
};

#[path = "storage/cache.rs"]
pub(super) mod cache;

use cache::{AutoRefresh, QueryCache};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageSubView {
    Explorer,
    Ghosts,
    Snapshots,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StorageStatus {
    Idle,
    Building,
    Ready,
    Error(String),
}

/// Privileged Btrfs/Snapper action executed via GNOME's polkit dialog (`pkexec`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrivilegedAction {
    /// Dry-run plan (`flock-snap-scrub --dry-run [--skip-live] -- <path>`).
    PreviewScrub { path: String, skip_live: bool },
    /// Remove one or more paths from snapshots ONLY, keeping live files intact (`--skip-live --apply --yes`).
    ScrubSnapshotsOnly { paths: Vec<String> },
    /// Remove from all snapshots AND live (`--apply --yes`).
    ScrubEverywhere { path: String },
    /// Delete selected Snapper snapshots (`snapper -c <config> delete <nums...>`).
    DeleteSnapshots { config: String, nums: Vec<u64> },
}

impl PrivilegedAction {
    pub fn title(&self) -> String {
        match self {
            Self::PreviewScrub {
                skip_live: true, ..
            } => "Preview Snapshot-Only Scrub (dry-run)".to_string(),
            Self::PreviewScrub {
                skip_live: false, ..
            } => "Preview Scrub Plan (dry-run)".to_string(),
            Self::ScrubSnapshotsOnly { paths } if paths.len() > 1 => {
                format!("Scrub {} Items from Snapshots", paths.len())
            }
            Self::ScrubSnapshotsOnly { .. } => "Scrub from Snapshots".to_string(),
            Self::ScrubEverywhere { .. } => "Scrub from Snapshots + Live".to_string(),
            Self::DeleteSnapshots { .. } => "Delete Selected Snapshots".to_string(),
        }
    }

    pub fn is_mutating(&self) -> bool {
        !matches!(self, Self::PreviewScrub { .. })
    }

    pub fn program_and_args(&self, proxy_socket: Option<&Path>) -> (&'static str, Vec<String>) {
        match self {
            Self::PreviewScrub { path, skip_live } => {
                let mut args = vec!["--dry-run".to_string()];
                if *skip_live {
                    args.push("--skip-live".to_string());
                }
                if let Some(sock) = proxy_socket {
                    args.push("--socket".to_string());
                    args.push(sock.display().to_string());
                }
                args.push("--".to_string());
                args.push(path.clone());
                ("flock-snap-scrub", args)
            }
            Self::ScrubSnapshotsOnly { paths } => {
                let mut args = vec!["--skip-live".to_string()];
                if let Some(sock) = proxy_socket {
                    args.push("--socket".to_string());
                    args.push(sock.display().to_string());
                }
                args.push("--".to_string());
                args.extend(paths.iter().cloned());
                ("flock-snap-scrub", args)
            }
            Self::ScrubEverywhere { path } => {
                let mut args = Vec::new();
                if let Some(sock) = proxy_socket {
                    args.push("--socket".to_string());
                    args.push(sock.display().to_string());
                }
                args.push("--".to_string());
                args.push(path.clone());
                ("flock-snap-scrub", args)
            }
            Self::DeleteSnapshots { config, nums } => {
                let mut args = vec![
                    "-c".to_string(),
                    config.clone(),
                    "delete".to_string(),
                ];
                for n in nums {
                    args.push(n.to_string());
                }
                ("snapper", args)
            }
        }
    }

    /// Shell-escaped preview of the exact command that `pkexec` will run.
    pub fn display_command(&self) -> String {
        let (prog, args) = self.program_and_args(None);
        let mut out = format!("pkexec {prog}");
        for arg in args {
            out.push(' ');
            if arg.is_empty()
                || arg
                    .bytes()
                    .any(|b| !matches!(b, b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'/' | b'-' | b'_' | b'.' | b':'))
            {
                out.push('\'');
                out.push_str(&arg.replace('\'', "'\\''"));
                out.push('\'');
            } else {
                out.push_str(&arg);
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
pub enum ActionFeedback {
    CommandOutput {
        title: String,
        stdout: String,
        ok: bool,
    },
    Info(String),
    Error(String),
}

#[derive(Debug, Clone)]
pub struct StorageSnapshot {
    pub revision: u64,
    pub status: StorageStatus,
    pub proxy_socket: PathBuf,
    pub health: FsHealth,
    pub build_time_ms: f64,
    pub last_sync_ms: f64,
    pub sync_interval_ms: u64,
    pub active_subvols: usize,
    pub family_count: usize,
    pub unique_extents: usize,
    pub indexed_data_bytes: u64,
    pub summary: Option<DiskSummary>,
    pub snapshot_configs: Vec<String>,
    pub total_snapshots: usize,

    // Explorer state
    pub explore_path: Option<String>,
    pub explore_view: Option<ExploreView>,
    pub explore_error: Option<String>,
    pub explore_loading: bool,
    pub selected_path: Option<String>,
    pub inspect_view: Option<InspectView>,
    pub inspect_error: Option<String>,
    pub inspect_loading: bool,

    // Ghosts state
    pub ghost_config_filter: Option<String>,
    pub ghosts: Vec<GhostItem>,
    pub ghosts_loading: bool,

    // Snapshots state
    pub snap_config: String,
    pub snap_rows: Vec<SnapshotRow>,
    pub selected_snap_nums: Vec<u64>,
    pub what_if: Option<WhatIfResult>,
    pub snaps_loading: bool,

    // Safe actions feedback
    pub action_busy: bool,
    pub action_status_msg: Option<String>,
    pub action_feedback: Option<ActionFeedback>,
}

impl StorageSnapshot {
    pub fn is_busy(&self) -> bool {
        matches!(self.status, StorageStatus::Building)
            || self.explore_loading
            || self.inspect_loading
            || self.ghosts_loading
            || self.snaps_loading
            || self.action_busy
    }
}

impl Default for StorageSnapshot {
    fn default() -> Self {
        Self {
            revision: 0,
            status: StorageStatus::Idle,
            proxy_socket: PathBuf::from(DEFAULT_PROXY_SOCKET),
            health: FsHealth::default(),
            build_time_ms: 0.0,
            last_sync_ms: 0.0,
            sync_interval_ms: 1000,
            active_subvols: 0,
            family_count: 0,
            unique_extents: 0,
            indexed_data_bytes: 0,
            summary: None,
            snapshot_configs: Vec::new(),
            total_snapshots: 0,
            explore_path: None,
            explore_view: None,
            explore_error: None,
            explore_loading: false,
            selected_path: None,
            inspect_view: None,
            inspect_error: None,
            inspect_loading: false,
            ghost_config_filter: None,
            ghosts: Vec::new(),
            ghosts_loading: false,
            snap_config: String::new(),
            snap_rows: Vec::new(),
            selected_snap_nums: Vec::new(),
            what_if: None,
            snaps_loading: false,
            action_busy: false,
            action_status_msg: None,
            action_feedback: None,
        }
    }
}

pub enum StorageCmd {
    ForceRebuild,
    SyncNow,
    SetActive(bool),
    SetSubView(StorageSubView),
    Explore(Option<String>),
    Inspect(String),
    SetGhostFilter(Option<String>),
    SetSnapConfig(String),
    ToggleSnapSelection(u64),
    SelectSnapNums(Vec<u64>),
    RunPrivileged(PrivilegedAction),
    TrashLivePath(String),
    ClearActionFeedback,
}

#[derive(Clone)]
pub struct StorageHandle {
    pub state: Arc<Mutex<StorageSnapshot>>,
    cancel_gen: Arc<AtomicU64>,
    tx: mpsc::Sender<StorageCmd>,
}

impl StorageHandle {
    pub fn spawn(proxy_socket: PathBuf) -> Self {
        let mut init = StorageSnapshot::default();
        init.proxy_socket = proxy_socket.clone();
        let state = Arc::new(Mutex::new(init));
        let cancel_gen = Arc::new(AtomicU64::new(1));
        let (tx, rx) = mpsc::channel::<StorageCmd>();
        let worker_state = state.clone();
        let worker_cancel = cancel_gen.clone();
        let worker_tx = tx.clone();

        thread::Builder::new()
            .name("flock-storage".into())
            .spawn(move || run_worker(proxy_socket, worker_state, worker_cancel, worker_tx, rx))
            .expect("failed to spawn flock-storage thread");

        Self {
            state,
            cancel_gen,
            tx,
        }
    }

    pub fn send(&self, cmd: StorageCmd) {
        // Optimistically update UI state & bump cooperative cancel token BEFORE waking the worker,
        // so any in-flight query aborts immediately and spinners appear on the very next frame!
        match &cmd {
            StorageCmd::Explore(path) => {
                self.cancel_gen.fetch_add(1, Ordering::Release);
                if let Ok(mut g) = self.state.lock() {
                    g.explore_path = path.clone();
                    g.explore_loading = matches!(g.status, StorageStatus::Ready);
                    g.explore_error = None;
                    g.selected_path = None;
                    g.inspect_view = None;
                    g.inspect_error = None;
                    g.inspect_loading = false;
                    g.action_feedback = None;
                    g.revision += 1;
                }
            }
            StorageCmd::Inspect(path) => {
                self.cancel_gen.fetch_add(1, Ordering::Release);
                if let Ok(mut g) = self.state.lock() {
                    g.selected_path = Some(path.clone());
                    g.inspect_loading = matches!(g.status, StorageStatus::Ready);
                    g.inspect_error = None;
                    g.action_feedback = None;
                    g.revision += 1;
                }
            }
            StorageCmd::SetSubView(sv) => {
                self.cancel_gen.fetch_add(1, Ordering::Release);
                if let Ok(mut g) = self.state.lock()
                    && matches!(g.status, StorageStatus::Ready)
                {
                    match sv {
                        StorageSubView::Explorer => {
                            if g.explore_view.is_none() {
                                g.explore_loading = true;
                            }
                        }
                        StorageSubView::Ghosts => {
                            g.ghosts_loading = true;
                        }
                        StorageSubView::Snapshots => {
                            g.snaps_loading = true;
                        }
                    }
                    g.revision += 1;
                }
            }
            StorageCmd::SetGhostFilter(cfg) => {
                self.cancel_gen.fetch_add(1, Ordering::Release);
                if let Ok(mut g) = self.state.lock() {
                    g.ghost_config_filter = cfg.clone();
                    g.ghosts_loading = matches!(g.status, StorageStatus::Ready);
                    g.revision += 1;
                }
            }
            StorageCmd::SetSnapConfig(cfg) => {
                self.cancel_gen.fetch_add(1, Ordering::Release);
                if let Ok(mut g) = self.state.lock() {
                    g.snap_config = cfg.clone();
                    g.selected_snap_nums.clear();
                    g.what_if = None;
                    g.snaps_loading = matches!(g.status, StorageStatus::Ready);
                    g.revision += 1;
                }
            }
            StorageCmd::ToggleSnapSelection(_)
            | StorageCmd::SelectSnapNums(_)
            | StorageCmd::ForceRebuild
            | StorageCmd::SyncNow => {
                self.cancel_gen.fetch_add(1, Ordering::Release);
            }
            StorageCmd::SetActive(_)
            | StorageCmd::RunPrivileged(_)
            | StorageCmd::TrashLivePath(_)
            | StorageCmd::ClearActionFeedback => {}
        }
        let _ = self.tx.send(cmd);
    }

    pub fn revision(&self) -> u64 {
        self.state.lock().map(|s| s.revision).unwrap_or(0)
    }

    pub fn is_busy(&self) -> bool {
        self.state.lock().map(|s| s.is_busy()).unwrap_or(false)
    }

    pub fn snapshot(&self) -> StorageSnapshot {
        self.state.lock().unwrap().clone()
    }
}

pub(crate) struct WorkerViewState {
    is_active_tab: bool,
    sub_view: StorageSubView,
    pub(crate) explore_path: Option<String>,
    pub(crate) selected_path: Option<String>,
    ghost_config_filter: Option<String>,
    snap_config: String,
    selected_snap_nums: Vec<u64>,
    sync_interval: Duration,
    auto_refresh: AutoRefresh,
}

impl Default for WorkerViewState {
    fn default() -> Self {
        Self {
            is_active_tab: false,
            sub_view: StorageSubView::Explorer,
            explore_path: None,
            selected_path: None,
            ghost_config_filter: None,
            snap_config: String::new(),
            selected_snap_nums: Vec::new(),
            sync_interval: Duration::from_secs(1),
            auto_refresh: AutoRefresh::new(Instant::now()),
        }
    }
}

fn report_sync_error(
    error: std::io::Error,
    vs: &mut WorkerViewState,
    cache: &mut QueryCache,
    state: &Mutex<StorageSnapshot>,
) {
    cache.invalidate();
    vs.auto_refresh.invalidate();
    vs.sync_interval = Duration::from_secs(5);
    if let Ok(mut snapshot) = state.lock() {
        snapshot.sync_interval_ms = 5000;
        snapshot.action_feedback = Some(ActionFeedback::Error(format!("Live sync failed: {error}")));
        snapshot.revision += 1;
    }
}

fn run_worker(
    proxy_socket: PathBuf,
    state: Arc<Mutex<StorageSnapshot>>,
    cancel_gen: Arc<AtomicU64>,
    self_tx: mpsc::Sender<StorageCmd>,
    rx: mpsc::Receiver<StorageCmd>,
) {
    let mut index: Option<BtrfsIndex> = None;
    let mut vs = WorkerViewState::default();
    let mut cache = QueryCache::default();

    loop {
        let cmd_opt = if index.is_some() {
            // Poll at `vs.sync_interval` (1s normally, 5s when Storage tab is hidden).
            let wait = if vs.is_active_tab {
                vs.sync_interval
            } else {
                vs.sync_interval.max(Duration::from_secs(5))
            };
            match rx.recv_timeout(wait) {
                Ok(c) => Some(c),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match rx.recv() {
                Ok(c) => Some(c),
                Err(_) => break,
            }
        };

        if let Some(first_cmd) = cmd_opt {
            // Drain any burst of queued commands before executing queries so rapid clicks
            // jump straight to the latest destination!
            let mut cmds = vec![first_cmd];
            while let Ok(c) = rx.try_recv() {
                cmds.push(c);
            }

            let mut need_build = false;
            let mut need_sync_now = false;
            let mut refresh_summary = false;
            let mut refresh_explore = false;
            let mut refresh_inspect = false;
            let mut refresh_ghosts = false;
            let mut refresh_snaps = false;
            let mut refresh_whatif = false;

            for cmd in cmds {
                match cmd {
                    StorageCmd::ForceRebuild => {
                        need_build = true;
                    }
                    StorageCmd::SyncNow => {
                        need_sync_now = true;
                    }
                    StorageCmd::SetActive(active) => {
                        vs.is_active_tab = active;
                        if active && index.is_none() {
                            need_build = true;
                        } else if active && index.is_some() {
                            refresh_summary = true;
                            match vs.sub_view {
                                StorageSubView::Explorer => {
                                    refresh_explore = true;
                                    refresh_inspect = vs.selected_path.is_some();
                                }
                                StorageSubView::Ghosts => {
                                    refresh_ghosts = true;
                                    refresh_inspect = vs.selected_path.is_some();
                                }
                                StorageSubView::Snapshots => {
                                    refresh_snaps = true;
                                    refresh_whatif = !vs.selected_snap_nums.is_empty();
                                }
                            }
                        }
                    }
                    StorageCmd::SetSubView(sv) => {
                        if vs.sub_view != sv {
                            vs.sub_view = sv;
                            if index.is_some() {
                                match sv {
                                    StorageSubView::Explorer => {
                                        refresh_explore = true;
                                    }
                                    StorageSubView::Ghosts => {
                                        refresh_ghosts = true;
                                    }
                                    StorageSubView::Snapshots => {
                                        refresh_snaps = true;
                                        refresh_whatif = !vs.selected_snap_nums.is_empty();
                                    }
                                }
                            }
                        }
                    }
                    StorageCmd::Explore(path) => {
                        vs.explore_path = path;
                        vs.selected_path = None;
                        refresh_explore = true;
                        refresh_inspect = false;
                    }
                    StorageCmd::Inspect(path) => {
                        vs.selected_path = Some(path);
                        refresh_inspect = true;
                    }
                    StorageCmd::SetGhostFilter(cfg) => {
                        vs.ghost_config_filter = cfg;
                        refresh_ghosts = true;
                    }
                    StorageCmd::SetSnapConfig(cfg) => {
                        if vs.snap_config != cfg {
                            vs.snap_config = cfg;
                            vs.selected_snap_nums.clear();
                            refresh_snaps = true;
                            refresh_whatif = true;
                        } else if let Ok(mut g) = state.lock() {
                            g.snaps_loading = false;
                            g.revision += 1;
                        }
                    }
                    StorageCmd::ToggleSnapSelection(num) => {
                        if let Some(pos) = vs.selected_snap_nums.iter().position(|&n| n == num) {
                            vs.selected_snap_nums.remove(pos);
                        } else {
                            vs.selected_snap_nums.push(num);
                            vs.selected_snap_nums.sort_unstable();
                        }
                        refresh_whatif = true;
                        if let Ok(mut g) = state.lock() {
                            g.selected_snap_nums = vs.selected_snap_nums.clone();
                            g.revision += 1;
                        }
                    }
                    StorageCmd::SelectSnapNums(mut nums) => {
                        nums.sort_unstable();
                        nums.dedup();
                        vs.selected_snap_nums = nums;
                        refresh_whatif = true;
                        if let Ok(mut g) = state.lock() {
                            g.selected_snap_nums = vs.selected_snap_nums.clone();
                            g.revision += 1;
                        }
                    }
                    StorageCmd::RunPrivileged(action) => {
                        spawn_privileged_action(
                            action,
                            proxy_socket.clone(),
                            state.clone(),
                            self_tx.clone(),
                        );
                    }
                    StorageCmd::TrashLivePath(path) => {
                        spawn_trash_live(path, state.clone(), self_tx.clone());
                    }
                    StorageCmd::ClearActionFeedback => {
                        if let Ok(mut g) = state.lock() {
                            g.action_feedback = None;
                            g.revision += 1;
                        }
                    }
                }
            }

            if need_build {
                if let Ok(mut g) = state.lock() {
                    g.status = StorageStatus::Building;
                    g.explore_loading = false;
                    g.inspect_loading = false;
                    g.ghosts_loading = false;
                    g.snaps_loading = false;
                    g.revision += 1;
                }
                match BtrfsIndex::build(&proxy_socket, false) {
                    Ok(idx) => {
                        let cfgs = idx.snapshot_configs();
                        if vs.snap_config.is_empty() || !cfgs.contains(&vs.snap_config) {
                            vs.snap_config = cfgs
                                .iter()
                                .find(|c| c.as_str() == "home")
                                .or_else(|| cfgs.first())
                                .cloned()
                                .unwrap_or_default();
                        }
                        vs.sync_interval = Duration::from_secs(1);
                        vs.auto_refresh = AutoRefresh::new(Instant::now());
                        cache = QueryCache::default();
                        publish_full_state(&idx, &vs, &mut cache, &state);
                        index = Some(idx);
                    }
                    Err(e) => {
                        if let Ok(mut g) = state.lock() {
                            g.status = StorageStatus::Error(format!(
                                "{e} (is btrfs-ro-proxyd.service running at {}?)",
                                proxy_socket.display()
                            ));
                            g.revision += 1;
                        }
                    }
                }
                continue;
            }

            let mut synced_now = false;
            if need_sync_now && let Some(idx) = &mut index {
                match idx.sync(false) {
                    Ok(sync_stats) => {
                        cache.note_sync_changes(&sync_stats.changed_families);
                        let sync_ms = sync_stats.duration.as_secs_f64() * 1000.0;
                        let cfgs = idx.snapshot_configs();
                        if let Ok(mut g) = state.lock() {
                            g.health = idx.health.clone();
                            g.last_sync_ms = sync_ms;
                            g.active_subvols = idx.active_subvol_count();
                            g.family_count = idx.families.len();
                            g.unique_extents = idx.extents.len();
                            g.indexed_data_bytes = idx.total_indexed_data_bytes();
                            g.snapshot_configs = cfgs;
                            g.total_snapshots =
                                idx.families.iter().map(|f| f.snapshot_slots.len()).sum();
                        }
                        synced_now = true;
                        refresh_summary = true;
                        refresh_explore = vs.sub_view == StorageSubView::Explorer;
                        refresh_inspect = vs.selected_path.is_some();
                        refresh_ghosts = vs.sub_view == StorageSubView::Ghosts;
                        refresh_snaps = vs.sub_view == StorageSubView::Snapshots;
                        refresh_whatif = refresh_snaps && !vs.selected_snap_nums.is_empty();
                    }
                    Err(error) => report_sync_error(error, &mut vs, &mut cache, &state),
                }
            }

            if let Some(idx) = &index {
                let token = CancelToken::new(
                    cancel_gen.clone(),
                    cancel_gen.load(Ordering::Acquire),
                );
                apply_incremental_queries(
                    idx,
                    &vs,
                    &mut cache,
                    &state,
                    &token,
                    refresh_summary,
                    refresh_explore,
                    refresh_inspect,
                    refresh_ghosts,
                    refresh_snaps,
                    refresh_whatif,
                );
                if synced_now {
                    vs.auto_refresh.finished(Instant::now(), token.is_cancelled());
                }
            }
            continue;
        }

        // Timeout tick: run continuous incremental `sync()` (~2-3 ms)!
        let Some(idx) = &mut index else {
            continue;
        };
        let prev_data_used = idx.health.data_used;
        let prev_unalloc = idx.health.device_unallocated;
        match idx.sync(false) {
            Ok(sync_stats) => {
                let sync_ms = sync_stats.duration.as_secs_f64() * 1000.0;
                vs.sync_interval = if sync_ms <= 20.0 {
                    Duration::from_secs(1)
                } else if sync_ms <= 80.0 {
                    Duration::from_secs(3)
                } else {
                    Duration::from_secs(5)
                };

                let tree_changed = cache.note_sync_changes(&sync_stats.changed_families);
                if tree_changed {
                    vs.auto_refresh.invalidate();
                }
                let health_changed = idx.health.data_used != prev_data_used
                    || idx.health.device_unallocated != prev_unalloc;

                if tree_changed || health_changed {
                    let cfgs = idx.snapshot_configs();
                    if vs.snap_config.is_empty() || !cfgs.contains(&vs.snap_config) {
                        vs.snap_config = cfgs
                            .iter()
                            .find(|c| c.as_str() == "home")
                            .or_else(|| cfgs.first())
                            .cloned()
                            .unwrap_or_default();
                    }
                    {
                        let mut g = state.lock().unwrap();
                        g.health = idx.health.clone();
                        g.last_sync_ms = sync_ms;
                        g.sync_interval_ms = vs.sync_interval.as_millis() as u64;
                        g.active_subvols = idx.active_subvol_count();
                        g.family_count = idx.families.len();
                        g.unique_extents = idx.extents.len();
                        g.indexed_data_bytes = idx.total_indexed_data_bytes();
                        g.snapshot_configs = cfgs;
                        g.total_snapshots =
                            idx.families.iter().map(|f| f.snapshot_slots.len()).sum();
                        g.revision += 1;
                    }

                } else if let Ok(mut g) = state.lock() {
                    let significant = (g.last_sync_ms - sync_ms).abs() >= 1.0
                        || g.sync_interval_ms != vs.sync_interval.as_millis() as u64;
                    g.last_sync_ms = sync_ms;
                    g.sync_interval_ms = vs.sync_interval.as_millis() as u64;
                    if significant {
                        g.revision += 1;
                    }
                }

                // Changes inside the throttle window remain pending on quiet sync ticks.
                if vs.auto_refresh.ready(Instant::now(), vs.is_active_tab) {
                    let token =
                        CancelToken::new(cancel_gen.clone(), cancel_gen.load(Ordering::Acquire));
                    apply_incremental_queries(
                        idx,
                        &vs,
                        &mut cache,
                        &state,
                        &token,
                        true,
                        vs.sub_view == StorageSubView::Explorer,
                        vs.selected_path.is_some()
                            && matches!(vs.sub_view, StorageSubView::Explorer | StorageSubView::Ghosts),
                        vs.sub_view == StorageSubView::Ghosts,
                        vs.sub_view == StorageSubView::Snapshots,
                        vs.sub_view == StorageSubView::Snapshots && !vs.selected_snap_nums.is_empty(),
                    );
                    vs.auto_refresh.finished(Instant::now(), token.is_cancelled());
                }
            }
            Err(error) => report_sync_error(error, &mut vs, &mut cache, &state),
        }
    }
}

fn publish_full_state(
    idx: &BtrfsIndex,
    vs: &WorkerViewState,
    cache: &mut QueryCache,
    state: &Arc<Mutex<StorageSnapshot>>,
) {
    let summary = idx.summary();
    let explore_res = idx.explore(vs.explore_path.as_deref());
    let ghosts = idx.ghosts(vs.ghost_config_filter.as_deref(), 60);
    let snap_rows = if vs.snap_config.is_empty() {
        Vec::new()
    } else {
        idx.snapshots_cliff(&vs.snap_config)
    };
    let cfgs = idx.snapshot_configs();
    let total_snaps: usize = idx.families.iter().map(|f| f.snapshot_slots.len()).sum();

    let (explore_view, explore_error) = match explore_res {
        Ok(v) => {
            cache.insert_explore(vs.explore_path.clone(), v.clone());
            (Some(v), None)
        }
        Err(e) => (None, Some(e)),
    };
    let (inspect_view, inspect_error) = match &vs.selected_path {
        Some(p) => {
            match idx.inspect(p) {
                Ok(v) => {
                    cache.insert_inspect(p.clone(), v.clone());
                    (Some(v), None)
                }
                Err(e) => (None, Some(e)),
            }
        }
        None => (None, None),
    };
    let what_if = if !vs.snap_config.is_empty() && !vs.selected_snap_nums.is_empty() {
        Some(idx.what_if_snapshots(&vs.snap_config, &vs.selected_snap_nums))
    } else {
        None
    };

    let mut g = state.lock().unwrap();
    g.status = StorageStatus::Ready;
    g.health = idx.health.clone();
    g.build_time_ms = idx.build_stats.total_duration.as_secs_f64() * 1000.0;
    g.sync_interval_ms = vs.sync_interval.as_millis() as u64;
    g.active_subvols = idx.active_subvol_count();
    g.family_count = idx.families.len();
    g.unique_extents = idx.extents.len();
    g.indexed_data_bytes = idx.total_indexed_data_bytes();
    g.summary = Some(summary);
    g.snapshot_configs = cfgs;
    g.total_snapshots = total_snaps;
    g.explore_path = vs.explore_path.clone();
    g.explore_view = explore_view;
    g.explore_error = explore_error;
    g.explore_loading = false;
    g.selected_path = vs.selected_path.clone();
    g.inspect_view = inspect_view;
    g.inspect_error = inspect_error;
    g.inspect_loading = false;
    g.ghost_config_filter = vs.ghost_config_filter.clone();
    g.ghosts = ghosts;
    g.ghosts_loading = false;
    g.snap_config = vs.snap_config.clone();
    g.snap_rows = snap_rows;
    g.selected_snap_nums = vs.selected_snap_nums.clone();
    g.what_if = what_if;
    g.snaps_loading = false;
    g.revision += 1;
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_incremental_queries(
    idx: &BtrfsIndex,
    vs: &WorkerViewState,
    cache: &mut QueryCache,
    state: &Arc<Mutex<StorageSnapshot>>,
    cancel: &CancelToken,
    refresh_summary: bool,
    refresh_explore: bool,
    refresh_inspect: bool,
    refresh_ghosts: bool,
    refresh_snaps: bool,
    refresh_whatif: bool,
) {
    if cancel.is_cancelled() {
        return;
    }

    // Explore can show the previous rows while it refreshes a stale cache entry.
    if refresh_explore {
        let cached = cache.explore(&vs.explore_path);
        if let Some((view, true)) = cached {
            if !cancel.is_cancelled() {
                let mut g = state.lock().unwrap();
                g.explore_view = Some(view.clone());
                g.explore_error = None;
                g.explore_loading = false;
                g.revision += 1;
            }
        } else {
            if let Some((view, false)) = cached
                && !cancel.is_cancelled()
            {
                let mut g = state.lock().unwrap();
                g.explore_view = Some(view.clone());
                g.explore_error = None;
                g.revision += 1;
            }
            match idx.explore_cancellable(vs.explore_path.as_deref(), cancel) {
                Ok(v) => {
                    cache.insert_explore(vs.explore_path.clone(), v.clone());
                    if !cancel.is_cancelled() {
                        let mut g = state.lock().unwrap();
                        g.explore_view = Some(v);
                        g.explore_error = None;
                        g.explore_loading = false;
                        g.revision += 1;
                    }
                }
                Err(QueryError::Cancelled) => return,
                Err(QueryError::Message(e)) => {
                    if !cancel.is_cancelled() {
                        let mut g = state.lock().unwrap();
                        g.explore_error = Some(e);
                        g.explore_loading = false;
                        g.revision += 1;
                    }
                }
            }
        }
    }

    if cancel.is_cancelled() {
        return;
    }

    // 2. Inspect (second highest interactivity — publishes as soon as ready!)
    if refresh_inspect
        && let Some(sel) = &vs.selected_path
    {
        if let Some(c_view) = cache.inspect(sel) {
            if !cancel.is_cancelled() {
                let mut g = state.lock().unwrap();
                g.inspect_view = Some(c_view.clone());
                g.inspect_error = None;
                g.inspect_loading = false;
                g.revision += 1;
            }
        } else {
            match idx.inspect_cancellable(sel, cancel) {
                Ok(v) => {
                    cache.insert_inspect(sel.clone(), v.clone());
                    if !cancel.is_cancelled() {
                        let mut g = state.lock().unwrap();
                        g.inspect_view = Some(v);
                        g.inspect_error = None;
                        g.inspect_loading = false;
                        g.revision += 1;
                    }
                }
                Err(QueryError::Cancelled) => return,
                Err(QueryError::Message(e)) => {
                    if !cancel.is_cancelled() {
                        let mut g = state.lock().unwrap();
                        g.inspect_error = Some(e);
                        g.inspect_loading = false;
                        g.revision += 1;
                    }
                }
            }
        }
    }

    if cancel.is_cancelled() {
        return;
    }

    // 3. Ghosts
    if refresh_ghosts {
        match idx.ghosts_cancellable(vs.ghost_config_filter.as_deref(), 60, cancel) {
            Ok(gh) => {
                if !cancel.is_cancelled() {
                    let mut g = state.lock().unwrap();
                    g.ghosts = gh;
                    g.ghosts_loading = false;
                    g.revision += 1;
                }
            }
            Err(QueryError::Cancelled) => return,
            Err(_) => {
                if let Ok(mut g) = state.lock() {
                    g.ghosts_loading = false;
                    g.revision += 1;
                }
            }
        }
    }

    if cancel.is_cancelled() {
        return;
    }

    // 4. Snapshots Cliff
    if refresh_snaps {
        if vs.snap_config.is_empty() {
            if !cancel.is_cancelled() {
                let mut g = state.lock().unwrap();
                g.snap_rows.clear();
                g.snaps_loading = false;
                g.revision += 1;
            }
        } else {
            match idx.snapshots_cliff_cancellable(&vs.snap_config, cancel) {
                Ok(sr) => {
                    if !cancel.is_cancelled() {
                        let mut g = state.lock().unwrap();
                        g.snap_rows = sr;
                        g.snaps_loading = false;
                        g.revision += 1;
                    }
                }
                Err(QueryError::Cancelled) => return,
                Err(_) => {
                    if let Ok(mut g) = state.lock() {
                        g.snaps_loading = false;
                        g.revision += 1;
                    }
                }
            }
        }
    }

    if cancel.is_cancelled() {
        return;
    }

    // 5. What-If Pruner
    if refresh_whatif {
        if vs.snap_config.is_empty() || vs.selected_snap_nums.is_empty() {
            if !cancel.is_cancelled() {
                let mut g = state.lock().unwrap();
                g.what_if = None;
                g.revision += 1;
            }
        } else {
            match idx.what_if_snapshots_cancellable(&vs.snap_config, &vs.selected_snap_nums, cancel)
            {
                Ok(wi) => {
                    if !cancel.is_cancelled() {
                        let mut g = state.lock().unwrap();
                        g.what_if = Some(wi);
                        g.revision += 1;
                    }
                }
                Err(QueryError::Cancelled) => return,
                Err(_) => {}
            }
        }
    }

    if cancel.is_cancelled() {
        return;
    }

    // 6. Top disk header summary
    if refresh_summary
        && let Ok(s) = idx.summary_cancellable(cancel)
        && !cancel.is_cancelled()
    {
        let mut g = state.lock().unwrap();
        g.summary = Some(s);
        g.revision += 1;
    }
}

/// Resolve an executable to an absolute path so `pkexec` (which sanitizes `PATH` to system dirs)
/// can locate sibling helpers (`$out/libexec/flock-snap-scrub`) and system binaries (`snapper`).
fn resolve_executable(name: &str) -> PathBuf {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join(name);
        if sibling.is_file() {
            return sibling;
        }
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let cand = dir.join(name);
            if cand.is_file() {
                return std::fs::canonicalize(&cand).unwrap_or(cand);
            }
        }
    }
    if let Ok(user) = std::env::var("USER") {
        let p = Path::new("/etc/profiles/per-user")
            .join(user)
            .join("bin")
            .join(name);
        if p.is_file() {
            return std::fs::canonicalize(&p).unwrap_or(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = Path::new(&home).join(".nix-profile/bin").join(name);
        if p.is_file() {
            return std::fs::canonicalize(&p).unwrap_or(p);
        }
    }
    let sys = Path::new("/run/current-system/sw/bin").join(name);
    if sys.is_file() {
        return sys;
    }
    PathBuf::from(name)
}

fn spawn_privileged_action(
    action: PrivilegedAction,
    proxy_socket: PathBuf,
    state: Arc<Mutex<StorageSnapshot>>,
    tx: mpsc::Sender<StorageCmd>,
) {
    let title = action.title();
    let display_cmd = action.display_command();
    let is_mutating = action.is_mutating();
    let sock_arg = if proxy_socket != Path::new(DEFAULT_PROXY_SOCKET) {
        Some(proxy_socket.as_path())
    } else {
        None
    };
    let (prog, args) = action.program_and_args(sock_arg);

    if let Ok(mut g) = state.lock() {
        g.action_busy = true;
        g.action_status_msg = Some(format!("{title}…"));
        g.action_feedback = None;
        g.revision += 1;
    }

    thread::spawn(move || {
        let resolved_prog = resolve_executable(prog);
        let pkexec_bin = if Path::new("/run/wrappers/bin/pkexec").is_file() {
            PathBuf::from("/run/wrappers/bin/pkexec")
        } else {
            resolve_executable("pkexec")
        };

        let spawn_res = Command::new(&pkexec_bin)
            .arg(&resolved_prog)
            .args(&args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn();

        let (feedback, succeeded) = match spawn_res {
            Ok(mut child) => {
                let stdout = child.stdout.take();
                let stderr = child.stderr.take();

                // Drain stderr concurrently so the pipe can never deadlock.
                let err_handle = thread::spawn(move || {
                    let mut buf = String::new();
                    if let Some(mut s) = stderr {
                        let _ = s.read_to_string(&mut buf);
                    }
                    buf
                });

                let mut output_lines: Vec<String> = Vec::new();
                if let Some(out_pipe) = stdout {
                    for line in BufReader::new(out_pipe).lines().map_while(Result::ok) {
                        if let Some(rest) = line.strip_prefix("PROGRESS ") {
                            let step = rest.split_whitespace().next().unwrap_or("");
                            if let Ok(mut g) = state.lock() {
                                g.action_status_msg = Some(format!("Scrubbing {step} snapshots…"));
                                g.revision += 1;
                            }
                        } else if line.starts_with("SYNCING ") {
                            if let Ok(mut g) = state.lock() {
                                g.action_status_msg = Some("Syncing disk…".to_string());
                                g.revision += 1;
                            }
                        } else if line.starts_with("DONE ") {
                            // Internal end marker; summary already emitted above.
                        } else {
                            output_lines.push(line);
                        }
                    }
                }

                let err_text = err_handle.join().unwrap_or_default();
                match child.wait() {
                    Ok(status) => {
                        let code = status.code();
                        let mut text = output_lines.join("\n");
                        if !err_text.trim().is_empty() {
                            if !text.is_empty() {
                                text.push('\n');
                            }
                            text.push_str(err_text.trim());
                        }
                        if code == Some(126)
                            || (code == Some(127) && err_text.to_lowercase().contains("dismiss"))
                        {
                            (
                                ActionFeedback::Info("Authentication cancelled.".to_string()),
                                false,
                            )
                        } else {
                            if text.trim().is_empty() {
                                text = if status.success() {
                                    "Completed successfully.".to_string()
                                } else {
                                    format!("Exited with status {status}")
                                };
                            }
                            (
                                ActionFeedback::CommandOutput {
                                    title,
                                    stdout: text,
                                    ok: status.success(),
                                },
                                status.success(),
                            )
                        }
                    }
                    Err(e) => (
                        ActionFeedback::Error(format!("Failed waiting for {prog}: {e}")),
                        false,
                    ),
                }
            }
            Err(e) => (
                ActionFeedback::Error(format!(
                    "Failed to launch {} ({display_cmd}): {e}",
                    pkexec_bin.display()
                )),
                false,
            ),
        };

        if let Ok(mut g) = state.lock() {
            g.action_busy = false;
            g.action_status_msg = None;
            g.action_feedback = Some(feedback);
            g.revision += 1;
        }
        if succeeded && is_mutating {
            let _ = tx.send(StorageCmd::SyncNow);
        }
    });
}

fn spawn_trash_live(
    path: String,
    state: Arc<Mutex<StorageSnapshot>>,
    tx: mpsc::Sender<StorageCmd>,
) {
    let home = std::env::var("HOME").unwrap_or_default();
    if home.is_empty() || !(path.starts_with(&format!("{home}/"))) {
        if let Ok(mut g) = state.lock() {
            g.action_feedback = Some(ActionFeedback::Error(
                "Move to Trash is only allowed for paths inside $HOME".to_string(),
            ));
            g.revision += 1;
        }
        return;
    }
    if let Ok(mut g) = state.lock() {
        g.action_busy = true;
        g.action_status_msg = Some(format!("Moving {path} to Trash…"));
        g.action_feedback = None;
        g.revision += 1;
    }
    thread::spawn(move || {
        let res = Command::new("gio").arg("trash").arg(&path).output();
        let feedback = match res {
            Ok(o) if o.status.success() => ActionFeedback::Info(format!("Moved to Trash: {path}")),
            Ok(o) => ActionFeedback::Error(format!(
                "gio trash failed: {}",
                String::from_utf8_lossy(&o.stderr).trim()
            )),
            Err(e) => ActionFeedback::Error(format!("failed to run gio trash: {e}")),
        };
        if let Ok(mut g) = state.lock() {
            g.action_busy = false;
            g.action_status_msg = None;
            g.action_feedback = Some(feedback);
            g.revision += 1;
        }
        let _ = tx.send(StorageCmd::SyncNow);
    });
}
