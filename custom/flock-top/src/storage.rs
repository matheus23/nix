//! Background in-memory Btrfs CoW index worker with adaptive live `sync()` for `flock-top`.
//!
//! Keeps `BtrfsIndex` off the GPUI UI thread, wakes immediately on user navigation/selection
//! commands, and continuously syncs via `min_transid` every ~1 s (backing off automatically
//! to 3–5 s if `sync()` ever slows down during heavy disk churn).

use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::Duration;

use btrfs_space_index::{
    BtrfsIndex, DEFAULT_PROXY_SOCKET, DiskSummary, ExploreView, FsHealth, GhostItem, InspectView,
    SnapshotRow, WhatIfResult,
};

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

#[derive(Debug, Clone)]
pub enum ActionFeedback {
    PreviewOutput {
        path: String,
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
    pub selected_path: Option<String>,
    pub inspect_view: Option<InspectView>,
    pub inspect_error: Option<String>,

    // Ghosts state
    pub ghost_config_filter: Option<String>,
    pub ghosts: Vec<GhostItem>,

    // Snapshots state
    pub snap_config: String,
    pub snap_rows: Vec<SnapshotRow>,
    pub selected_snap_nums: Vec<u64>,
    pub what_if: Option<WhatIfResult>,

    // Safe actions feedback
    pub action_busy: bool,
    pub action_feedback: Option<ActionFeedback>,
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
            selected_path: None,
            inspect_view: None,
            inspect_error: None,
            ghost_config_filter: None,
            ghosts: Vec::new(),
            snap_config: String::new(),
            snap_rows: Vec::new(),
            selected_snap_nums: Vec::new(),
            what_if: None,
            action_busy: false,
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
    PreviewScrub(String),
    TrashLivePath(String),
    ClearActionFeedback,
}

#[derive(Clone)]
pub struct StorageHandle {
    pub state: Arc<Mutex<StorageSnapshot>>,
    tx: mpsc::Sender<StorageCmd>,
}

impl StorageHandle {
    pub fn spawn(proxy_socket: PathBuf) -> Self {
        let mut init = StorageSnapshot::default();
        init.proxy_socket = proxy_socket.clone();
        let state = Arc::new(Mutex::new(init));
        let (tx, rx) = mpsc::channel::<StorageCmd>();
        let worker_state = state.clone();
        let worker_tx = tx.clone();

        thread::Builder::new()
            .name("flock-storage".into())
            .spawn(move || run_worker(proxy_socket, worker_state, worker_tx, rx))
            .expect("failed to spawn flock-storage thread");

        Self { state, tx }
    }

    pub fn send(&self, cmd: StorageCmd) {
        let _ = self.tx.send(cmd);
    }

    pub fn revision(&self) -> u64 {
        self.state.lock().map(|s| s.revision).unwrap_or(0)
    }

    pub fn snapshot(&self) -> StorageSnapshot {
        self.state.lock().unwrap().clone()
    }
}

struct WorkerViewState {
    is_active_tab: bool,
    sub_view: StorageSubView,
    explore_path: Option<String>,
    selected_path: Option<String>,
    ghost_config_filter: Option<String>,
    snap_config: String,
    selected_snap_nums: Vec<u64>,
    sync_interval: Duration,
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
        }
    }
}

fn run_worker(
    proxy_socket: PathBuf,
    state: Arc<Mutex<StorageSnapshot>>,
    self_tx: mpsc::Sender<StorageCmd>,
    rx: mpsc::Receiver<StorageCmd>,
) {
    let mut index: Option<BtrfsIndex> = None;
    let mut vs = WorkerViewState::default();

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
            // Drain any burst of queued commands before executing queries.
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
                        if let Ok(mut g) = state.lock() {
                            g.explore_path = vs.explore_path.clone();
                            g.selected_path = None;
                            g.inspect_view = None;
                            g.inspect_error = None;
                            g.action_feedback = None;
                            g.revision += 1;
                        }
                    }
                    StorageCmd::Inspect(path) => {
                        vs.selected_path = Some(path.clone());
                        refresh_inspect = true;
                        if let Ok(mut g) = state.lock() {
                            g.selected_path = Some(path);
                            g.action_feedback = None;
                            g.revision += 1;
                        }
                    }
                    StorageCmd::SetGhostFilter(cfg) => {
                        vs.ghost_config_filter = cfg.clone();
                        refresh_ghosts = true;
                        if let Ok(mut g) = state.lock() {
                            g.ghost_config_filter = cfg;
                            g.revision += 1;
                        }
                    }
                    StorageCmd::SetSnapConfig(cfg) => {
                        if vs.snap_config != cfg {
                            vs.snap_config = cfg.clone();
                            vs.selected_snap_nums.clear();
                            refresh_snaps = true;
                            refresh_whatif = true;
                            if let Ok(mut g) = state.lock() {
                                g.snap_config = cfg;
                                g.selected_snap_nums.clear();
                                g.what_if = None;
                                g.revision += 1;
                            }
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
                    StorageCmd::PreviewScrub(path) => {
                        spawn_preview_scrub(path, state.clone());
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
                        publish_full_state(&idx, &vs, &state);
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

            if need_sync_now && index.is_some() {
                if let Some(idx) = &mut index
                    && let Ok(sync_stats) = idx.sync(false)
                {
                    let sync_ms = sync_stats.duration.as_secs_f64() * 1000.0;
                    if let Ok(mut g) = state.lock() {
                        g.health = idx.health.clone();
                        g.last_sync_ms = sync_ms;
                        g.active_subvols = idx.active_subvol_count();
                        g.family_count = idx.families.len();
                        g.unique_extents = idx.extents.len();
                        g.indexed_data_bytes = idx.total_indexed_data_bytes();
                    }
                    refresh_summary = true;
                    refresh_explore = vs.sub_view == StorageSubView::Explorer;
                    refresh_inspect = vs.selected_path.is_some();
                    refresh_ghosts = vs.sub_view == StorageSubView::Ghosts;
                    refresh_snaps = vs.sub_view == StorageSubView::Snapshots;
                    refresh_whatif =
                        vs.sub_view == StorageSubView::Snapshots && !vs.selected_snap_nums.is_empty();
                }
            }

            if let Some(idx) = &index {
                apply_incremental_queries(
                    idx,
                    &vs,
                    &state,
                    refresh_summary,
                    refresh_explore,
                    refresh_inspect,
                    refresh_ghosts,
                    refresh_snaps,
                    refresh_whatif,
                );
            }
            continue;
        }

        // Timeout tick: run continuous incremental `sync()`!
        let Some(idx) = &mut index else {
            continue;
        };
        let prev_data_used = idx.health.data_used;
        let prev_unalloc = idx.health.device_unallocated;
        match idx.sync(false) {
            Ok(sync_stats) => {
                let sync_ms = sync_stats.duration.as_secs_f64() * 1000.0;
                // Adaptive cadence: 1 s when fast (<= 20 ms), 3 s moderate, 5 s heavy churn.
                vs.sync_interval = if sync_ms <= 20.0 {
                    Duration::from_secs(1)
                } else if sync_ms <= 80.0 {
                    Duration::from_secs(3)
                } else {
                    Duration::from_secs(5)
                };

                let changed = sync_stats.subvols_updated > 0
                    || sync_stats.subvols_added > 0
                    || sync_stats.subvols_removed > 0
                    || idx.health.data_used != prev_data_used
                    || idx.health.device_unallocated != prev_unalloc;

                if changed {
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
                    }
                    if vs.is_active_tab {
                        apply_incremental_queries(
                            idx,
                            &vs,
                            &state,
                            true,
                            vs.sub_view == StorageSubView::Explorer,
                            vs.selected_path.is_some()
                                && matches!(
                                    vs.sub_view,
                                    StorageSubView::Explorer | StorageSubView::Ghosts
                                ),
                            vs.sub_view == StorageSubView::Ghosts,
                            vs.sub_view == StorageSubView::Snapshots,
                            vs.sub_view == StorageSubView::Snapshots
                                && !vs.selected_snap_nums.is_empty(),
                        );
                    } else if let Ok(mut g) = state.lock() {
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
            }
            Err(e) => {
                // Transient sync error (e.g. proxy restarted): back off gently.
                vs.sync_interval = Duration::from_secs(5);
                if let Ok(mut g) = state.lock() {
                    g.sync_interval_ms = 5000;
                    g.action_feedback = Some(ActionFeedback::Error(format!("Live sync failed: {e}")));
                    g.revision += 1;
                }
            }
        }
    }
}

fn publish_full_state(
    idx: &BtrfsIndex,
    vs: &WorkerViewState,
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
        Ok(v) => (Some(v), None),
        Err(e) => (None, Some(e)),
    };
    let (inspect_view, inspect_error) = match &vs.selected_path {
        Some(p) => match idx.inspect(p) {
            Ok(v) => (Some(v), None),
            Err(e) => (None, Some(e)),
        },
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
    g.selected_path = vs.selected_path.clone();
    g.inspect_view = inspect_view;
    g.inspect_error = inspect_error;
    g.ghost_config_filter = vs.ghost_config_filter.clone();
    g.ghosts = ghosts;
    g.snap_config = vs.snap_config.clone();
    g.snap_rows = snap_rows;
    g.selected_snap_nums = vs.selected_snap_nums.clone();
    g.what_if = what_if;
    g.revision += 1;
}

#[allow(clippy::too_many_arguments)]
fn apply_incremental_queries(
    idx: &BtrfsIndex,
    vs: &WorkerViewState,
    state: &Arc<Mutex<StorageSnapshot>>,
    refresh_summary: bool,
    refresh_explore: bool,
    refresh_inspect: bool,
    refresh_ghosts: bool,
    refresh_snaps: bool,
    refresh_whatif: bool,
) {
    let summary = refresh_summary.then(|| idx.summary());
    let explore_res = refresh_explore.then(|| idx.explore(vs.explore_path.as_deref()));
    let inspect_res = refresh_inspect
        .then(|| vs.selected_path.as_deref().map(|p| idx.inspect(p)))
        .flatten();
    let ghosts = refresh_ghosts.then(|| idx.ghosts(vs.ghost_config_filter.as_deref(), 60));
    let snap_rows = refresh_snaps.then(|| {
        if vs.snap_config.is_empty() {
            Vec::new()
        } else {
            idx.snapshots_cliff(&vs.snap_config)
        }
    });
    let what_if = refresh_whatif.then(|| {
        if vs.snap_config.is_empty() || vs.selected_snap_nums.is_empty() {
            None
        } else {
            Some(idx.what_if_snapshots(&vs.snap_config, &vs.selected_snap_nums))
        }
    });

    if summary.is_none()
        && explore_res.is_none()
        && inspect_res.is_none()
        && ghosts.is_none()
        && snap_rows.is_none()
        && what_if.is_none()
    {
        return;
    }

    let mut g = state.lock().unwrap();
    if let Some(s) = summary {
        g.summary = Some(s);
    }
    if let Some(res) = explore_res {
        match res {
            Ok(v) => {
                g.explore_view = Some(v);
                g.explore_error = None;
            }
            Err(e) => {
                g.explore_error = Some(e);
            }
        }
    }
    if let Some(res) = inspect_res {
        match res {
            Ok(v) => {
                g.inspect_view = Some(v);
                g.inspect_error = None;
            }
            Err(e) => {
                g.inspect_error = Some(e);
            }
        }
    }
    if let Some(gh) = ghosts {
        g.ghosts = gh;
    }
    if let Some(sr) = snap_rows {
        g.snap_rows = sr;
    }
    if let Some(wi) = what_if {
        g.what_if = wi;
    }
    g.revision += 1;
}

fn spawn_preview_scrub(path: String, state: Arc<Mutex<StorageSnapshot>>) {
    if let Ok(mut g) = state.lock() {
        g.action_busy = true;
        g.action_feedback = Some(ActionFeedback::Info(format!(
            "Running dry-run preview: btrfs-snap-scrub {path} …"
        )));
        g.revision += 1;
    }
    thread::spawn(move || {
        let out = Command::new("btrfs-snap-scrub").arg(&path).output();
        let feedback = match out {
            Ok(o) => {
                let mut text = String::from_utf8_lossy(&o.stdout).into_owned();
                let err = String::from_utf8_lossy(&o.stderr);
                if !err.trim().is_empty() {
                    if !text.is_empty() {
                        text.push('\n');
                    }
                    text.push_str(err.trim());
                }
                if text.trim().is_empty() {
                    text = "(no output)".to_string();
                }
                ActionFeedback::PreviewOutput {
                    path,
                    stdout: text,
                    ok: o.status.success(),
                }
            }
            Err(e) => ActionFeedback::Error(format!("failed to run btrfs-snap-scrub: {e}")),
        };
        if let Ok(mut g) = state.lock() {
            g.action_busy = false;
            g.action_feedback = Some(feedback);
            g.revision += 1;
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
        g.action_feedback = Some(ActionFeedback::Info(format!("Moving {path} to Trash…")));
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
            g.action_feedback = Some(feedback);
            g.revision += 1;
        }
        // Trigger immediate sync + refresh after trashing.
        let _ = tx.send(StorageCmd::SyncNow);
    });
}
