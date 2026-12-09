//! Exact UI query primitives over the compact flat-arena CoW Btrfs index:
//!   - `summary()`   : 4-bucket full-disk physical breakdown + kernel cross-check
//!   - `explore()`   : Unified Live + Snapshot tree listing (dense tag arrays + reachability masks)
//!   - `inspect()`   : Detailed path breakdown + Snapshot Lifespan strip + external refs
//!   - `ghosts()`    : Rolled-up Ghost hit-list (dense `u32` ancestor cache + hardlink-aware reclaim)
//!   - `snapshots()` : Per-snapshot Exclusive + Cumulative Cliff curve + What-If pruner

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread;

use crate::bitset::LocalBits;
use crate::family::{FamilyTree, INVALID_IDX, NESTED_SUBVOL_BIT};
use crate::fxhash::{FxHashMap, FxHashSet};
use crate::index::{BtrfsIndex, SnapperMeta};

const ALL_LOCAL_BITS: LocalBits = LocalBits {
    lo: u64::MAX,
    hi: u64::MAX,
};

/// Subtrees with <= this many inodes stay in L1-friendly sparse HashMap mode instead of
/// allocating multi-megabyte dense `ino_tags`/`dir_tags` arrays per worker thread.
const SPARSE_INODE_THRESHOLD: usize = 2048;

/// Lightweight cooperative cancellation token shared between UI/worker and query loops.
#[derive(Clone, Debug)]
pub struct CancelToken {
    counter: Option<Arc<AtomicU64>>,
    expected: u64,
}

impl CancelToken {
    pub fn never() -> Self {
        Self {
            counter: None,
            expected: 0,
        }
    }

    pub fn new(counter: Arc<AtomicU64>, expected: u64) -> Self {
        Self {
            counter: Some(counter),
            expected,
        }
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.counter
            .as_ref()
            .is_some_and(|c| c.load(Ordering::Relaxed) != self.expected)
    }
}

/// Error returned by cancellable query methods.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QueryError {
    Cancelled,
    Message(String),
}

impl QueryError {
    pub fn into_message(self) -> String {
        match self {
            Self::Cancelled => "query cancelled".to_string(),
            Self::Message(m) => m,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct DiskSummary {
    pub total_indexed_data_bytes: u64,
    pub kernel_data_used_bytes: u64,
    pub unique_extents: usize,
    pub live_only_bytes: u64,
    pub shared_live_snap_bytes: u64,
    pub ghost_bytes: u64,
    pub unsnapshotted_bytes: u64,
    pub families: Vec<FamilySummary>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct FamilySummary {
    pub family_id: u16,
    pub name: String,
    pub snapshot_count: usize,
    pub total_bytes: u64,
    pub live_only_bytes: u64,
    pub shared_snap_bytes: u64,
    pub ghost_bytes: u64,
    pub unsnapshotted_bytes: u64,
    pub shared_elsewhere_bytes: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SpaceBreakdown {
    pub total_bytes: u64,
    pub live_only_bytes: u64,
    pub shared_snap_bytes: u64,
    pub ghost_bytes: u64,
    pub unsnapshotted_bytes: u64,
    pub shared_elsewhere_bytes: u64,
    pub reclaim_scrub_bytes: u64,
    pub reclaim_live_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct ExploreRow {
    pub name: String,
    pub full_path: String,
    pub is_dir: bool,
    pub is_ghost: bool,
    pub is_unsnapshotted_subvol: bool,
    pub snapshot_count: u32,
    pub space: SpaceBreakdown,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExploreView {
    pub path: String,
    pub family_name: String,
    pub rows: Vec<ExploreRow>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct SnapshotTick {
    pub slot: usize,
    pub root_id: u64,
    pub snapper_num: Option<u64>,
    pub date: String,
    pub shared_with_live_bytes: u64,
    pub ghost_only_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExternalRef {
    pub path: String,
    pub is_live: bool,
    pub shared_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InspectView {
    pub path: String,
    pub family_name: String,
    pub is_dir: bool,
    pub is_ghost: bool,
    pub is_unsnapshotted_subvol: bool,
    pub snapshot_count: u32,
    pub space: SpaceBreakdown,
    pub lifespan: Vec<SnapshotTick>,
    pub external_refs: Vec<ExternalRef>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct GhostItem {
    pub path: String,
    pub family_name: String,
    pub is_dir: bool,
    pub reclaim_bytes: u64,
    pub total_ghost_bytes: u64,
    pub snapshot_count: u32,
    pub oldest_snap_num: Option<u64>,
    pub newest_snap_num: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct SnapshotRow {
    pub slot: usize,
    pub root_id: u64,
    pub snapper: Option<SnapperMeta>,
    pub exclusive_bytes: u64,
    pub cumulative_pruned_bytes: u64,
    pub cliff_delta_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WhatIfResult {
    pub selected_count: usize,
    pub total_reclaimed_bytes: u64,
    pub individual_exclusive_sum: u64,
    pub shared_among_selected_bytes: u64,
    pub top_freed_ghosts: Vec<(String, u64)>,
}

/// Resolved target inside the compact index (using dense `inode_idx: u32` + reachability masks).
#[derive(Clone, Debug)]
pub enum ResolvedTarget {
    FamilyRoot(u16),
    Child {
        fam_id: u16,
        parent_inodes: Vec<u32>,
        name_bytes: Vec<u8>,
        /// `(inode_idx, reach_mask)` pairs reachable at this path across live/snapshots.
        inodes: Vec<(u32, LocalBits)>,
        edges_local: LocalBits,
    },
}

/// Reusable hybrid sparse/dense scratchpad for fast `explore()` / `inspect()` queries.
/// Small subtrees stay in reusable `FxHashMap`s (zero large allocations); large subtrees
/// promote automatically to generation-tagged dense `Vec<u32>` arrays for O(1) lookup.
struct DenseScratch {
    num_fams: usize,
    is_dense: bool,
    sparse_fam: u16,
    sparse_inos: FxHashMap<u32, LocalBits>,
    sparse_dirs: FxHashMap<u32, LocalBits>,
    ino_tags: Vec<Vec<u32>>,
    dir_tags: Vec<Vec<u32>>,
    full_fam_tag: Vec<u32>,
    touched_fams: Vec<u16>,
    collected_inodes: Vec<(u16, u32)>,
    /// Default reachability mask for inodes in the current child subtree (dense mode).
    subtree_reach: LocalBits,
    /// Sparse per-inode reachability overrides when an inode is reached in a subset of `subtree_reach`.
    ino_reach_override: FxHashMap<(u16, u32), LocalBits>,
    /// Sparse per-dir reachability overrides for interior directories.
    dir_reach_override: FxHashMap<(u16, u32), LocalBits>,
    root_entry_parents: Vec<u32>,
    root_entry_fam: u16,
    root_entry_name: Vec<u8>,
    /// Child root inodes proven to have no sibling edge under `root_entry_parents` with another name.
    root_entry_exclusive_inodes: Vec<u32>,
    ext_slots_cache: FxHashMap<(u16, u32), LocalBits>,
    ext_seen_bits: Vec<u64>,
    touched_exts: Vec<u32>,
    cur_gen: u32,
}

impl DenseScratch {
    fn new(num_fams: usize, num_ext_ids: usize) -> Self {
        Self {
            num_fams,
            is_dense: false,
            sparse_fam: u16::MAX,
            sparse_inos: FxHashMap::default(),
            sparse_dirs: FxHashMap::default(),
            ino_tags: (0..num_fams).map(|_| Vec::new()).collect(),
            dir_tags: (0..num_fams).map(|_| Vec::new()).collect(),
            full_fam_tag: vec![0u32; num_fams],
            touched_fams: Vec::new(),
            collected_inodes: Vec::new(),
            subtree_reach: ALL_LOCAL_BITS,
            ino_reach_override: FxHashMap::default(),
            dir_reach_override: FxHashMap::default(),
            root_entry_parents: Vec::new(),
            root_entry_fam: u16::MAX,
            root_entry_name: Vec::new(),
            root_entry_exclusive_inodes: Vec::new(),
            ext_slots_cache: FxHashMap::default(),
            ext_seen_bits: vec![0u64; num_ext_ids.div_ceil(64)],
            touched_exts: Vec::new(),
            cur_gen: 0,
        }
    }

    fn begin_subtree(&mut self) {
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            for v in &mut self.ino_tags {
                v.fill(0);
            }
            for v in &mut self.dir_tags {
                v.fill(0);
            }
            self.full_fam_tag.fill(0);
            self.cur_gen = 1;
        }
        self.is_dense = false;
        self.sparse_fam = u16::MAX;
        self.sparse_inos.clear();
        self.sparse_dirs.clear();
        self.touched_fams.clear();
        self.collected_inodes.clear();
        self.subtree_reach = ALL_LOCAL_BITS;
        self.ino_reach_override.clear();
        self.dir_reach_override.clear();
        self.root_entry_parents.clear();
        self.root_entry_fam = u16::MAX;
        self.root_entry_name.clear();
        self.root_entry_exclusive_inodes.clear();
        self.ext_slots_cache.clear();
        for &eid in &self.touched_exts {
            self.ext_seen_bits[(eid as usize) >> 6] = 0;
        }
        self.touched_exts.clear();
    }

    #[inline]
    fn ensure_fam_tags(&mut self, fam_id: u16, num_inodes: usize) {
        let f = fam_id as usize;
        if self.ino_tags[f].len() < num_inodes {
            self.ino_tags[f].resize(num_inodes, 0);
        }
        if self.dir_tags[f].len() < num_inodes {
            self.dir_tags[f].resize(num_inodes, 0);
        }
    }

    fn promote_to_dense(&mut self, fam_id: u16, num_inodes: usize) {
        if self.is_dense {
            return;
        }
        self.ensure_fam_tags(fam_id, num_inodes);
        let f = fam_id as usize;
        let tag_gen = self.cur_gen;
        let default_reach = self.subtree_reach;
        for (idx, reach) in self.sparse_inos.drain() {
            self.ino_tags[f][idx as usize] = tag_gen;
            if reach != default_reach {
                self.ino_reach_override.insert((fam_id, idx), reach);
            }
        }
        for (idx, reach) in self.sparse_dirs.drain() {
            self.dir_tags[f][idx as usize] = tag_gen;
            if reach != default_reach {
                self.dir_reach_override.insert((fam_id, idx), reach);
            }
        }
        self.is_dense = true;
    }

    #[inline]
    fn is_full_family(&self, fam_id: u16) -> bool {
        (fam_id as usize) < self.num_fams && self.full_fam_tag[fam_id as usize] == self.cur_gen
    }

    #[inline]
    fn contains_inode(&self, fam_id: u16, idx: u32) -> bool {
        let f = fam_id as usize;
        if self.full_fam_tag[f] == self.cur_gen {
            return true;
        }
        if !self.is_dense {
            return fam_id == self.sparse_fam && self.sparse_inos.contains_key(&idx);
        }
        let tags = &self.ino_tags[f];
        (idx as usize) < tags.len() && tags[idx as usize] == self.cur_gen
    }

    #[inline]
    fn inode_reach(&self, fam_id: u16, idx: u32) -> LocalBits {
        let f = fam_id as usize;
        if self.full_fam_tag[f] == self.cur_gen {
            return ALL_LOCAL_BITS;
        }
        if !self.is_dense {
            return if fam_id == self.sparse_fam {
                self.sparse_inos
                    .get(&idx)
                    .copied()
                    .unwrap_or(LocalBits::EMPTY)
            } else {
                LocalBits::EMPTY
            };
        }
        let tags = &self.ino_tags[f];
        if (idx as usize) >= tags.len() || tags[idx as usize] != self.cur_gen {
            return LocalBits::EMPTY;
        }
        if !self.ino_reach_override.is_empty()
            && let Some(&m) = self.ino_reach_override.get(&(fam_id, idx))
        {
            return m;
        }
        self.subtree_reach
    }

    #[inline]
    fn dir_reach(&self, fam_id: u16, idx: u32) -> LocalBits {
        let f = fam_id as usize;
        if self.full_fam_tag[f] == self.cur_gen {
            return ALL_LOCAL_BITS;
        }
        if !self.is_dense {
            return if fam_id == self.sparse_fam {
                self.sparse_dirs
                    .get(&idx)
                    .copied()
                    .unwrap_or(LocalBits::EMPTY)
            } else {
                LocalBits::EMPTY
            };
        }
        let tags = &self.dir_tags[f];
        if (idx as usize) >= tags.len() || tags[idx as usize] != self.cur_gen {
            return LocalBits::EMPTY;
        }
        if !self.dir_reach_override.is_empty()
            && let Some(&m) = self.dir_reach_override.get(&(fam_id, idx))
        {
            return m;
        }
        self.subtree_reach
    }

    #[inline]
    fn is_root_entry_edge(&self, fam_id: u16, parent_idx: u32, name_bytes: &[u8]) -> bool {
        fam_id == self.root_entry_fam
            && name_bytes == self.root_entry_name.as_slice()
            && self.root_entry_parents.contains(&parent_idx)
    }

    #[inline]
    fn is_exclusive_root_inode(&self, fam_id: u16, parent_idx: u32, inode_idx: u32) -> bool {
        fam_id == self.root_entry_fam
            && !self.root_entry_exclusive_inodes.is_empty()
            && self.root_entry_parents.contains(&parent_idx)
            && self.root_entry_exclusive_inodes.contains(&inode_idx)
    }

    #[inline]
    fn mark_ext(&mut self, eid: u32) {
        let i = eid as usize;
        let w = i >> 6;
        let bit = 1u64 << (i & 63);
        if (self.ext_seen_bits[w] & bit) == 0 {
            self.ext_seen_bits[w] |= bit;
            self.touched_exts.push(eid);
        }
    }
}

/// Precomputed per-family role masks for fast extent classification.
struct FamRoleMasks {
    live: Vec<LocalBits>,
    snap: Vec<LocalBits>,
    is_unsnap_live: Vec<bool>,
}

impl FamRoleMasks {
    fn from_index(idx: &BtrfsIndex) -> Self {
        let n = idx.families.len();
        let mut live = Vec::with_capacity(n);
        let mut snap = Vec::with_capacity(n);
        let mut is_unsnap_live = Vec::with_capacity(n);
        for fam in &idx.families {
            live.push(fam.live_mask);
            snap.push(fam.snap_mask);
            is_unsnap_live.push(fam.has_live() && fam.snapshot_slots.is_empty());
        }
        Self {
            live,
            snap,
            is_unsnap_live,
        }
    }
}

impl BtrfsIndex {
    // -----------------------------------------------------------------------
    // 1. Summary (full-disk 4-bucket breakdown + per-family rollup)
    // -----------------------------------------------------------------------

    pub fn summary(&self) -> DiskSummary {
        self.summary_cancellable(&CancelToken::never())
            .expect("uncancellable summary")
    }

    pub fn summary_cancellable(&self, cancel: &CancelToken) -> Result<DiskSummary, QueryError> {
        let mut s = DiskSummary {
            kernel_data_used_bytes: self.health.data_used,
            unique_extents: self.extents.len(),
            ..Default::default()
        };

        let roles = FamRoleMasks::from_index(self);
        let mut fam_acc: Vec<SpaceBreakdown> = vec![SpaceBreakdown::default(); self.families.len()];
        let mut overflow_fams: Vec<u16> = Vec::new();

        for ext_id in 0..self.extents.num_ids() {
            if (ext_id & 8191) == 0 && cancel.is_cancelled() {
                return Err(QueryError::Cancelled);
            }
            let sec = self.extents.sectors[ext_id];
            if sec == 0 {
                continue;
            }
            let sz = (sec as u64) << 12;
            s.total_indexed_data_bytes += sz;

            let mut has_live = false;
            let mut has_snap = false;
            let mut has_snap_live = false;
            let mut has_unsnap_live = false;
            let mut touched_fams: [u16; 8] = [u16::MAX; 8];
            let mut n_fams = 0usize;
            overflow_fams.clear();

            self.extents.for_each_ref(ext_id as u32, |family, _, lb| {
                let f = family as usize;
                if lb.intersects(roles.live[f]) {
                    has_live = true;
                    if roles.is_unsnap_live[f] {
                        has_unsnap_live = true;
                    } else {
                        has_snap_live = true;
                    }
                }
                if lb.intersects(roles.snap[f]) {
                    has_snap = true;
                }
                if !touched_fams[..n_fams].contains(&family) && !overflow_fams.contains(&family) {
                    if n_fams < touched_fams.len() {
                        touched_fams[n_fams] = family;
                        n_fams += 1;
                    } else {
                        overflow_fams.push(family);
                    }
                }
            });

            if !has_live && has_snap {
                s.ghost_bytes += sz;
            } else if has_live && has_snap {
                s.shared_live_snap_bytes += sz;
            } else if has_unsnap_live && !has_snap && !has_snap_live {
                s.unsnapshotted_bytes += sz;
            } else {
                s.live_only_bytes += sz;
            }

            let total_fams = n_fams + overflow_fams.len();
            for &fid in touched_fams[..n_fams].iter().chain(overflow_fams.iter()) {
                let acc = &mut fam_acc[fid as usize];
                acc.total_bytes += sz;
                if total_fams > 1 {
                    acc.shared_elsewhere_bytes += sz;
                } else if !has_live && has_snap {
                    acc.ghost_bytes += sz;
                } else if has_live && has_snap {
                    acc.shared_snap_bytes += sz;
                } else if has_unsnap_live && !has_snap && !has_snap_live {
                    acc.unsnapshotted_bytes += sz;
                } else {
                    acc.live_only_bytes += sz;
                }
            }
        }

        for (i, fam) in self.families.iter().enumerate() {
            if fam.is_empty() {
                continue;
            }
            let acc = &fam_acc[i];
            if acc.total_bytes == 0
                && fam.snapshot_slots.is_empty()
                && fam.name.starts_with("<toplevel")
            {
                continue;
            }
            s.families.push(FamilySummary {
                family_id: fam.family_id,
                name: fam.name.clone(),
                snapshot_count: fam.snapshot_slots.len(),
                total_bytes: acc.total_bytes,
                live_only_bytes: acc.live_only_bytes,
                shared_snap_bytes: acc.shared_snap_bytes,
                ghost_bytes: acc.ghost_bytes,
                unsnapshotted_bytes: acc.unsnapshotted_bytes,
                shared_elsewhere_bytes: acc.shared_elsewhere_bytes,
            });
        }
        s.families.sort_by(|a, b| b.total_bytes.cmp(&a.total_bytes));
        Ok(s)
    }

    // -----------------------------------------------------------------------
    // 2. Explorer (`ls [path]`) — Hybrid Sparse/Dense Tag Arrays + Cancellation
    // -----------------------------------------------------------------------

    pub fn explore(&self, path: Option<&str>) -> Result<ExploreView, String> {
        self.explore_cancellable(path, &CancelToken::never())
            .map_err(QueryError::into_message)
    }

    pub fn explore_cancellable(
        &self,
        path: Option<&str>,
        cancel: &CancelToken,
    ) -> Result<ExploreView, QueryError> {
        if cancel.is_cancelled() {
            return Err(QueryError::Cancelled);
        }
        let roles = FamRoleMasks::from_index(self);
        let mut scratch = DenseScratch::new(self.families.len(), self.extents.num_ids());

        let Some(raw_path) = path.map(str::trim).filter(|p| !p.is_empty() && *p != "all") else {
            let mut rows = Vec::new();
            for fam in &self.families {
                if cancel.is_cancelled() {
                    return Err(QueryError::Cancelled);
                }
                if fam.is_empty() {
                    continue;
                }
                if fam.name.starts_with("<toplevel") && fam.file_ext_ids.is_empty() {
                    continue;
                }
                if self.is_snapshots_container_family(fam.family_id) {
                    continue;
                }
                scratch.begin_subtree();
                self.collect_family_into_dense(fam.family_id, &mut scratch);
                let space = self.compute_subtree_breakdown_dense(&mut scratch, &roles, cancel)?;
                if space.total_bytes == 0 && fam.snapshot_slots.is_empty() {
                    continue;
                }
                rows.push(ExploreRow {
                    name: fam.name.clone(),
                    full_path: fam.name.clone(),
                    is_dir: true,
                    is_ghost: !fam.has_live(),
                    is_unsnapshotted_subvol: fam.snapshot_slots.is_empty() && fam.has_live(),
                    snapshot_count: fam.snapshot_slots.len() as u32,
                    space,
                });
            }
            rows.sort_by(|a, b| b.space.total_bytes.cmp(&a.space.total_bytes));
            return Ok(ExploreView {
                path: "All Subvolumes".to_string(),
                family_name: "all".to_string(),
                rows,
            });
        };

        let norm = normalize_path(raw_path);
        let resolved = self.resolve_path(&norm).map_err(QueryError::Message)?;
        let (fam_id, dir_inodes, base_path) = match resolved {
            ResolvedTarget::FamilyRoot(fid) => {
                let fam = &self.families[fid as usize];
                let all_active = fam.live_mask.or(fam.snap_mask);
                let roots = if fam.root_idx != INVALID_IDX {
                    vec![(fam.root_idx, all_active)]
                } else {
                    Vec::new()
                };
                (fid, roots, fam.name.clone())
            }
            ResolvedTarget::Child { fam_id, inodes, .. } => (fam_id, inodes, norm.clone()),
        };

        let fam = &self.families[fam_id as usize];
        let parent_indices: Vec<u32> = dir_inodes.iter().map(|&(d, _)| d).collect();
        // Group children by raw name bytes, intersecting each parent's reachability mask!
        // Also track any child inode referenced under >1 distinct name across `dir_inodes`
        // (regardless of `d_reach`) so single-name root children can take the O(1) fast path.
        struct ChildAgg {
            inodes: Vec<(u32, LocalBits)>,
            nested_live_roots: Vec<u64>,
            has_any_nested: bool,
            edge_local: LocalBits,
        }
        let mut by_name: BTreeMap<Vec<u8>, ChildAgg> = BTreeMap::new();
        let mut target_first_name: FxHashMap<u32, &[u8]> = FxHashMap::default();
        let mut multi_name_targets: FxHashSet<u32> = FxHashSet::default();
        for &(d_idx, d_reach) in &dir_inodes {
            fam.for_each_dir_edge(d_idx, |e| {
                if (e.target & NESTED_SUBVOL_BIT) == 0 {
                    match target_first_name.get(&e.target) {
                        None => {
                            target_first_name.insert(e.target, e.name_bytes);
                        }
                        Some(&prev) if prev != e.name_bytes => {
                            multi_name_targets.insert(e.target);
                        }
                        Some(_) => {}
                    }
                }
                if e.name_bytes == b".snapshots" {
                    return;
                }
                let overlap = d_reach.and(e.slots);
                if overlap.is_empty() {
                    return;
                }
                let entry = by_name
                    .entry(e.name_bytes.to_vec())
                    .or_insert_with(|| ChildAgg {
                        inodes: Vec::new(),
                        nested_live_roots: Vec::new(),
                        has_any_nested: false,
                        edge_local: LocalBits::EMPTY,
                    });
                entry.edge_local = entry.edge_local.or(overlap);
                if let Some(rid) = fam.nested_root_id(e.target) {
                    entry.has_any_nested = true;
                    // Only follow a nested subvol into its live family when live actually mounts it here.
                    if overlap.intersects(fam.live_mask) && !entry.nested_live_roots.contains(&rid)
                    {
                        entry.nested_live_roots.push(rid);
                    }
                } else if let Some(slot) = entry.inodes.iter_mut().find(|x| x.0 == e.target) {
                    slot.1 = slot.1.or(overlap);
                } else {
                    entry.inodes.push((e.target, overlap));
                }
            });
        }
        drop(target_first_name);

        let entries: Vec<(Vec<u8>, ChildAgg)> = by_name.into_iter().collect();
        let multi_ref = &multi_name_targets;

        let eval_entry = |entry: &(Vec<u8>, ChildAgg),
                          scratch: &mut DenseScratch|
         -> Result<Option<ExploreRow>, QueryError> {
            if cancel.is_cancelled() {
                return Err(QueryError::Cancelled);
            }
            let (name_bytes, agg) = entry;
            let name = String::from_utf8_lossy(name_bytes).into_owned();
            let full_path = join_display_path(&base_path, &name);

            let mut live_nested_fam: Option<u16> = None;
            let mut only_snapshot_subvol = agg.has_any_nested && agg.inodes.is_empty();
            for &rid in &agg.nested_live_roots {
                if let Some(&slot) = self.root_id_to_slot.get(&rid)
                    && let Some(sv) = &self.subvols[slot]
                    && !sv.is_snapshot
                    && !self.is_snapshots_container_family(sv.family_id)
                {
                    live_nested_fam = Some(sv.family_id);
                    only_snapshot_subvol = false;
                }
            }
            if only_snapshot_subvol {
                return Ok(None);
            }

            scratch.begin_subtree();
            if let Some(nfid) = live_nested_fam {
                if agg.inodes.is_empty() {
                    self.collect_family_into_dense(nfid, scratch);
                } else {
                    self.collect_child_into_dense(
                        fam_id,
                        &parent_indices,
                        name_bytes,
                        &agg.inodes,
                        Some(multi_ref),
                        scratch,
                        cancel,
                    )?;
                    self.collect_family_into_dense(nfid, scratch);
                }
            } else {
                self.collect_child_into_dense(
                    fam_id,
                    &parent_indices,
                    name_bytes,
                    &agg.inodes,
                    Some(multi_ref),
                    scratch,
                    cancel,
                )?;
            }

            let space = self.compute_subtree_breakdown_dense(scratch, &roles, cancel)?;
            let is_ghost =
                live_nested_fam.is_none() && !agg.edge_local.intersects(fam.live_mask);
            if space.total_bytes == 0 && is_ghost {
                return Ok(None);
            }

            let is_dir =
                live_nested_fam.is_some() || agg.inodes.iter().any(|&(c, _)| fam.is_dir(c));
            let is_unsnap_subvol = live_nested_fam.is_some_and(|nfid| {
                self.families[nfid as usize].snapshot_slots.is_empty()
                    && self.families[nfid as usize].has_live()
            });
            let snap_count = if let Some(nfid) = live_nested_fam {
                let nested_snaps = self.families[nfid as usize].snapshot_slots.len() as u32;
                if nested_snaps > 0 {
                    nested_snaps
                } else {
                    agg.edge_local.and(fam.snap_mask).count()
                }
            } else {
                agg.edge_local.and(fam.snap_mask).count()
            };

            Ok(Some(ExploreRow {
                name,
                full_path,
                is_dir,
                is_ghost,
                is_unsnapshotted_subvol: is_unsnap_subvol,
                snapshot_count: snap_count,
                space,
            }))
        };

        let mut rows: Vec<ExploreRow> = if entries.len() >= 4 {
            let num_threads = thread::available_parallelism()
                .map(|n| n.get().clamp(2, 8))
                .unwrap_or(4)
                .min(entries.len());
            let next_i = AtomicUsize::new(0);
            let next_i_ref = &next_i;
            let entries_ref = &entries;
            let eval_ref = &eval_entry;
            let n_fams = self.families.len();
            let n_exts = self.extents.num_ids();
            let per_thread: Vec<Result<Vec<ExploreRow>, QueryError>> = thread::scope(|scope| {
                let mut handles = Vec::with_capacity(num_threads);
                for _ in 0..num_threads {
                    handles.push(scope.spawn(move || {
                        let mut local_scratch = DenseScratch::new(n_fams, n_exts);
                        let mut out = Vec::new();
                        loop {
                            if cancel.is_cancelled() {
                                return Err(QueryError::Cancelled);
                            }
                            let i = next_i_ref.fetch_add(1, Ordering::Relaxed);
                            if i >= entries_ref.len() {
                                break;
                            }
                            if let Some(row) = eval_ref(&entries_ref[i], &mut local_scratch)? {
                                out.push(row);
                            }
                        }
                        Ok(out)
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut merged = Vec::new();
            for chunk in per_thread {
                merged.extend(chunk?);
            }
            merged
        } else {
            let mut out = Vec::new();
            for e in &entries {
                if let Some(row) = eval_entry(e, &mut scratch)? {
                    out.push(row);
                }
            }
            out
        };

        // Include any separately-mounted live families directly beneath `base_path`.
        for other in &self.families {
            if cancel.is_cancelled() {
                return Err(QueryError::Cancelled);
            }
            if other.family_id == fam_id || !other.has_live() {
                continue;
            }
            if self.is_snapshots_container_family(other.family_id) {
                continue;
            }
            let Some(rel) = strip_mount_prefix(&other.name, &base_path) else {
                continue;
            };
            if rel.is_empty() || rel.contains('/') {
                continue;
            }
            if rows.iter().any(|r| r.name == rel) {
                continue;
            }
            scratch.begin_subtree();
            self.collect_family_into_dense(other.family_id, &mut scratch);
            let space = self.compute_subtree_breakdown_dense(&mut scratch, &roles, cancel)?;
            if space.total_bytes == 0 {
                continue;
            }
            rows.push(ExploreRow {
                name: rel.to_string(),
                full_path: other.name.clone(),
                is_dir: true,
                is_ghost: false,
                is_unsnapshotted_subvol: other.snapshot_slots.is_empty(),
                snapshot_count: other.snapshot_slots.len() as u32,
                space,
            });
        }

        rows.sort_by(|a, b| b.space.total_bytes.cmp(&a.space.total_bytes));
        Ok(ExploreView {
            path: base_path,
            family_name: fam.name.clone(),
            rows,
        })
    }

    // -----------------------------------------------------------------------
    // 3. Inspector (`inspect <path>`) — O(1) Fast Path + Deferred Path Formatting
    // -----------------------------------------------------------------------

    pub fn inspect(&self, raw_path: &str) -> Result<InspectView, String> {
        self.inspect_cancellable(raw_path, &CancelToken::never())
            .map_err(QueryError::into_message)
    }

    pub fn inspect_cancellable(
        &self,
        raw_path: &str,
        cancel: &CancelToken,
    ) -> Result<InspectView, QueryError> {
        if cancel.is_cancelled() {
            return Err(QueryError::Cancelled);
        }
        let norm = normalize_path(raw_path);
        let resolved = self.resolve_path(&norm).map_err(QueryError::Message)?;
        let roles = FamRoleMasks::from_index(self);
        let mut scratch = DenseScratch::new(self.families.len(), self.extents.num_ids());
        scratch.begin_subtree();

        let (
            fam_id,
            lifespan_fam_id,
            is_dir,
            is_ghost,
            is_unsnap_subvol,
            snap_count,
            display_path,
        ) = match resolved {
            ResolvedTarget::FamilyRoot(fid) => {
                let fam = &self.families[fid as usize];
                self.collect_family_into_dense(fid, &mut scratch);
                let mut lifespan_fam_id = fid;
                let mut snap_count = fam.snapshot_slots.len() as u32;
                let is_unsnap = fam.snapshot_slots.is_empty() && fam.has_live();
                // A live nested subvolume (e.g. a directory recently converted into an
                // unsnapshotted subvolume) may also have historical regular-directory entries
                // at the same path inside its enclosing parent family's older snapshots.
                // Merge those in so Inspect agrees with Explore and Ghosts and surfaces
                // their snapshot lifespan for snapshot-only scrubbing.
                if let Some((pfid, parent_inodes, name_bytes, inodes, edges_local)) =
                    self.resolve_enclosing_child(&norm, fid)
                {
                    self.collect_child_into_dense(
                        pfid,
                        &parent_inodes,
                        &name_bytes,
                        &inodes,
                        None,
                        &mut scratch,
                        cancel,
                    )?;
                    if snap_count == 0 {
                        let pfam = &self.families[pfid as usize];
                        let parent_snaps = edges_local.and(pfam.snap_mask).count();
                        if parent_snaps > 0 {
                            lifespan_fam_id = pfid;
                            snap_count = parent_snaps;
                        }
                    }
                }
                (
                    fid,
                    lifespan_fam_id,
                    true,
                    !fam.has_live(),
                    is_unsnap,
                    snap_count,
                    fam.name.clone(),
                )
            }
            ResolvedTarget::Child {
                fam_id,
                parent_inodes,
                name_bytes,
                inodes,
                edges_local,
            } => {
                let fam = &self.families[fam_id as usize];
                self.collect_child_into_dense(
                    fam_id,
                    &parent_inodes,
                    &name_bytes,
                    &inodes,
                    None,
                    &mut scratch,
                    cancel,
                )?;
                let is_dir = inodes.iter().any(|&(c, _)| fam.is_dir(c));
                let is_ghost = !edges_local.intersects(fam.live_mask);
                let snap_count = edges_local.and(fam.snap_mask).count();
                (fam_id, fam_id, is_dir, is_ghost, false, snap_count, norm)
            }
        };

        let space = self.compute_subtree_breakdown_dense(&mut scratch, &roles, cancel)?;
        let fam = &self.families[fam_id as usize];
        let lifespan_fam = &self.families[lifespan_fam_id as usize];

        let mut lifespan: Vec<SnapshotTick> = lifespan_fam
            .snapshot_slots
            .iter()
            .map(|&slot| {
                let sv = self.subvols[slot].as_ref().unwrap();
                SnapshotTick {
                    slot,
                    root_id: sv.root_id,
                    snapper_num: sv.snapper.as_ref().map(|m| m.num),
                    date: sv
                        .snapper
                        .as_ref()
                        .map(|m| m.date.clone())
                        .unwrap_or_default(),
                    shared_with_live_bytes: 0,
                    ghost_only_bytes: 0,
                }
            })
            .collect();
        let lifespan_locals: Vec<Option<u8>> = lifespan_fam
            .snapshot_slots
            .iter()
            .map(|&slot| lifespan_fam.local_slot_of(slot))
            .collect();

        // Aggregate external refs by compact integer IDs first; only reconstruct display paths
        // for the top candidates at the very end!
        let mut ext_ref_inodes: FxHashMap<(u16, u32, bool), u64> = FxHashMap::default();
        let mut ext_edge_cache: FxHashMap<(u16, u32), Vec<(u32, Box<[u8]>, LocalBits)>> =
            FxHashMap::default();
        let mut ext_edge_bytes: FxHashMap<(u16, u32, Box<[u8]>, bool), u64> = FxHashMap::default();
        let mut lifespan_buckets: FxHashMap<(LocalBits, bool), u64> = FxHashMap::default();

        for (ei, &ext_id) in scratch.touched_exts.iter().enumerate() {
            if (ei & 4095) == 0 && cancel.is_cancelled() {
                return Err(QueryError::Cancelled);
            }
            let sz = self.extents.bytes(ext_id);
            if sz == 0 {
                continue;
            }
            // Single pass over extent refs: verify inside-subtree reachability, check live
            // anywhere, and detect whether any external ref needs recording.
            let mut inside_fam_union = LocalBits::EMPTY;
            let mut any_inside = false;
            let mut is_live_anywhere = false;
            let mut maybe_external = false;
            self.extents.for_each_ref(ext_id, |rfam, ino, lb| {
                let f = rfam as usize;
                if lb.intersects(roles.live[f]) {
                    is_live_anywhere = true;
                }
                let reach = scratch.inode_reach(rfam, ino);
                if reach.is_empty() {
                    maybe_external = true;
                    return;
                }
                let inside_bits = lb.and(reach);
                if !inside_bits.is_empty() {
                    any_inside = true;
                    if rfam == lifespan_fam_id {
                        inside_fam_union = inside_fam_union.or(inside_bits);
                    }
                }
                if !maybe_external && !scratch.is_full_family(rfam) {
                    let rfam_ref = &self.families[f];
                    let single_interior = match rfam_ref.primary_parent(ino) {
                        Some((p0, false)) => lb.is_subset_of(scratch.dir_reach(rfam, p0)),
                        _ => false,
                    };
                    if !single_interior {
                        maybe_external = true;
                    }
                }
            });
            if !any_inside {
                continue;
            }

            if !inside_fam_union.is_empty() && !lifespan.is_empty() {
                *lifespan_buckets
                    .entry((inside_fam_union, is_live_anywhere))
                    .or_insert(0) += sz;
            }

            if maybe_external {
                self.extents.for_each_ref(ext_id, |rfam, ino, r_local| {
                    let rfam_ref = &self.families[rfam as usize];
                    if !scratch.contains_inode(rfam, ino) {
                        let live = r_local.intersects(rfam_ref.live_mask);
                        *ext_ref_inodes.entry((rfam, ino, live)).or_insert(0) += sz;
                    } else if !scratch.is_full_family(rfam) {
                        let single_interior = match rfam_ref.primary_parent(ino) {
                            Some((p0, false)) => r_local.is_subset_of(scratch.dir_reach(rfam, p0)),
                            _ => false,
                        };
                        if !single_interior {
                            let cached = ext_edge_cache.entry((rfam, ino)).or_insert_with(|| {
                                self.collect_external_edges_raw(&scratch, rfam, ino)
                            });
                            for (p_idx, name_bytes, outside_slots) in cached.iter() {
                                let overlap = outside_slots.and(r_local);
                                if !overlap.is_empty() {
                                    let live = overlap.intersects(rfam_ref.live_mask);
                                    *ext_edge_bytes
                                        .entry((rfam, *p_idx, name_bytes.clone(), live))
                                        .or_insert(0) += sz;
                                }
                            }
                        }
                    }
                });
            }
        }

        for ((bits, is_live), bytes) in lifespan_buckets {
            for (tick, &loc_opt) in lifespan.iter_mut().zip(lifespan_locals.iter()) {
                if let Some(loc) = loc_opt
                    && bits.has(loc)
                {
                    if is_live {
                        tick.shared_with_live_bytes += bytes;
                    } else {
                        tick.ghost_only_bytes += bytes;
                    }
                }
            }
        }

        let mut ext_ref_by_path: FxHashMap<(String, bool), u64> = FxHashMap::default();
        let mut ranked_inodes: Vec<((u16, u32, bool), u64)> = ext_ref_inodes.into_iter().collect();
        ranked_inodes.sort_by(|a, b| b.1.cmp(&a.1));
        ranked_inodes.truncate(24);
        for ((rfam, ino, live), bytes) in ranked_inodes {
            let p = self.reconstruct_inode_path(rfam, ino);
            *ext_ref_by_path.entry((p, live)).or_insert(0) += bytes;
        }

        let mut ranked_edges: Vec<((u16, u32, Box<[u8]>, bool), u64)> =
            ext_edge_bytes.into_iter().collect();
        ranked_edges.sort_by(|a, b| b.1.cmp(&a.1));
        ranked_edges.truncate(24);
        for ((rfam, p_idx, name_bytes, live), bytes) in ranked_edges {
            let parent_path = self.reconstruct_inode_path(rfam, p_idx);
            let full = join_display_path(&parent_path, &String::from_utf8_lossy(&name_bytes));
            *ext_ref_by_path.entry((full, live)).or_insert(0) += bytes;
        }

        let mut external_refs: Vec<ExternalRef> = ext_ref_by_path
            .into_iter()
            .map(|((path, is_live), shared_bytes)| ExternalRef {
                path,
                is_live,
                shared_bytes,
            })
            .collect();
        external_refs.sort_by(|a, b| b.shared_bytes.cmp(&a.shared_bytes));
        external_refs.truncate(15);

        Ok(InspectView {
            path: display_path,
            family_name: fam.name.clone(),
            is_dir,
            is_ghost,
            is_unsnapshotted_subvol: is_unsnap_subvol,
            snapshot_count: snap_count,
            space,
            lifespan,
            external_refs,
        })
    }

    // -----------------------------------------------------------------------
    // 4. Ghosts Hit-List (`ghosts`) — Dense Ancestor Cache + Hardlink Reclaim
    // -----------------------------------------------------------------------

    pub fn ghosts(&self, config_filter: Option<&str>, limit: usize) -> Vec<GhostItem> {
        self.ghosts_cancellable(config_filter, limit, &CancelToken::never())
            .expect("uncancellable ghosts")
    }

    pub fn ghosts_cancellable(
        &self,
        config_filter: Option<&str>,
        limit: usize,
        cancel: &CancelToken,
    ) -> Result<Vec<GhostItem>, QueryError> {
        if cancel.is_cancelled() {
            return Err(QueryError::Cancelled);
        }
        struct Acc {
            fam_id: u16,
            ancestor_idx: u32,
            is_dir: bool,
            reclaim_bytes: u64,
            total_ghost_bytes: u64,
            snap_local: LocalBits,
        }

        let roles = FamRoleMasks::from_index(self);
        let filter_local: Option<Vec<LocalBits>> = config_filter.map(|cfg| {
            let mut v = vec![LocalBits::EMPTY; self.families.len()];
            for sv in self.subvols.iter().flatten() {
                if sv.is_snapshot
                    && let Some(sm) = &sv.snapper
                    && sm.config == cfg
                {
                    let f = sv.family_id as usize;
                    if let Some(loc) = self.families[f].local_slot_of(sv.slot) {
                        v[f].set(loc);
                    }
                }
            }
            v
        });

        let mut anc_cache: Vec<Vec<u32>> = self
            .families
            .iter()
            .map(|f| {
                if f.snapshot_slots.is_empty() {
                    Vec::new()
                } else {
                    vec![INVALID_IDX; f.num_inodes()]
                }
            })
            .collect();
        let mut by_ancestor: FxHashMap<(u16, u32), Acc> = FxHashMap::default();
        let mut overflow_targets: Vec<(u16, u32, bool, LocalBits)> = Vec::new();

        for ext_id in 0..self.extents.num_ids() {
            if (ext_id & 8191) == 0 && cancel.is_cancelled() {
                return Err(QueryError::Cancelled);
            }
            let sec = self.extents.sectors[ext_id];
            if sec == 0 {
                continue;
            }
            let mut has_snap = false;
            let mut matches_filter = filter_local.is_none();

            let flow = self.extents.try_for_each_ref(ext_id as u32, |family, _, lb| {
                let f = family as usize;
                if lb.intersects(roles.live[f]) {
                    return ControlFlow::Break(());
                }
                if lb.intersects(roles.snap[f]) {
                    has_snap = true;
                    if let Some(fl) = &filter_local
                        && lb.intersects(fl[f])
                    {
                        matches_filter = true;
                    }
                }
                ControlFlow::Continue(())
            });
            if flow.is_break() || !has_snap || !matches_filter {
                continue;
            }

            let sz = (sec as u64) << 12;
            let mut targets: [(u16, u32, bool, LocalBits); 8] =
                [(0, 0, false, LocalBits::EMPTY); 8];
            let mut n_targets = 0usize;
            overflow_targets.clear();

            let mut add_target =
                |family: u16, anc_idx: u32, anc_is_dir: bool, snap_m: LocalBits| {
                    if let Some(existing) = targets[..n_targets]
                        .iter_mut()
                        .find(|t| t.0 == family && t.1 == anc_idx)
                    {
                        existing.3 = existing.3.or(snap_m);
                    } else if let Some(existing) = overflow_targets
                        .iter_mut()
                        .find(|t| t.0 == family && t.1 == anc_idx)
                    {
                        existing.3 = existing.3.or(snap_m);
                    } else if n_targets < targets.len() {
                        targets[n_targets] = (family, anc_idx, anc_is_dir, snap_m);
                        n_targets += 1;
                    } else {
                        overflow_targets.push((family, anc_idx, anc_is_dir, snap_m));
                    }
                };

            self.extents.for_each_ref(ext_id as u32, |family, inode_idx, lb| {
                let snap_m = lb.and(roles.snap[family as usize]);
                if snap_m.is_empty() {
                    return;
                }
                let fam = &self.families[family as usize];
                match fam.primary_parent(inode_idx) {
                    // Fast path (99.9% of inodes): single parent -> dense memoized lookup.
                    Some((_, false)) | None => {
                        let (anc_idx, anc_is_dir) =
                            self.highest_ghost_ancestor_dense(family, inode_idx, &mut anc_cache);
                        add_target(family, anc_idx, anc_is_dir, snap_m);
                    }
                    // Multi-parent (hardlink / cross-snapshot rename): emit every active parent's
                    // ghost ancestor so hardlinked ghosts never over-credit reclaim to one dir!
                    Some((_, true)) => {
                        let mut any_parent_emitted = false;
                        fam.for_each_parent(inode_idx, |p| {
                            let mut active_slots = LocalBits::EMPTY;
                            fam.for_each_dir_edge(p, |e| {
                                if e.target == inode_idx {
                                    active_slots = active_slots.or(e.slots.and(snap_m));
                                }
                            });
                            if active_slots.is_empty() {
                                return;
                            }
                            any_parent_emitted = true;
                            if p == fam.root_idx || fam.inode_local_bits(p).intersects(fam.live_mask)
                            {
                                add_target(family, inode_idx, fam.is_dir(inode_idx), active_slots);
                            } else {
                                let (anc_idx, anc_is_dir) =
                                    self.highest_ghost_ancestor_dense(family, p, &mut anc_cache);
                                add_target(family, anc_idx, anc_is_dir, active_slots);
                            }
                        });
                        if !any_parent_emitted {
                            let (anc_idx, anc_is_dir) = self.highest_ghost_ancestor_dense(
                                family,
                                inode_idx,
                                &mut anc_cache,
                            );
                            add_target(family, anc_idx, anc_is_dir, snap_m);
                        }
                    }
                }
            });

            let exclusive_to_one = n_targets + overflow_targets.len() == 1;
            for &(fid, anc_idx, anc_is_dir, snap_m) in
                targets[..n_targets].iter().chain(overflow_targets.iter())
            {
                if let Some(fl) = &filter_local
                    && !snap_m.intersects(fl[fid as usize])
                {
                    continue;
                }
                let entry = by_ancestor.entry((fid, anc_idx)).or_insert_with(|| Acc {
                    fam_id: fid,
                    ancestor_idx: anc_idx,
                    is_dir: anc_is_dir,
                    reclaim_bytes: 0,
                    total_ghost_bytes: 0,
                    snap_local: LocalBits::EMPTY,
                });
                entry.total_ghost_bytes += sz;
                if exclusive_to_one {
                    entry.reclaim_bytes += sz;
                }
                entry.snap_local = entry.snap_local.or(snap_m);
            }
        }

        let mut ranked: Vec<Acc> = by_ancestor.into_values().collect();
        ranked.sort_by(|a, b| {
            b.reclaim_bytes
                .cmp(&a.reclaim_bytes)
                .then(b.total_ghost_bytes.cmp(&a.total_ghost_bytes))
        });
        ranked.truncate(limit);

        let items = ranked
            .into_iter()
            .map(|a| {
                let fam = &self.families[a.fam_id as usize];
                let mut oldest: Option<u64> = None;
                let mut newest: Option<u64> = None;
                for loc in a.snap_local.iter() {
                    if let Some(slot) = fam.global_slot_of(loc)
                        && let Some(sv) = &self.subvols[slot]
                        && let Some(sm) = &sv.snapper
                    {
                        oldest = Some(oldest.map_or(sm.num, |o| o.min(sm.num)));
                        newest = Some(newest.map_or(sm.num, |n| n.max(sm.num)));
                    }
                }
                GhostItem {
                    path: self.reconstruct_inode_path(a.fam_id, a.ancestor_idx),
                    family_name: fam.name.clone(),
                    is_dir: a.is_dir,
                    reclaim_bytes: a.reclaim_bytes,
                    total_ghost_bytes: a.total_ghost_bytes,
                    snapshot_count: a.snap_local.count(),
                    oldest_snap_num: oldest,
                    newest_snap_num: newest,
                }
            })
            .collect();
        Ok(items)
    }

    // -----------------------------------------------------------------------
    // 5. Snapshots Cliff Curve & Instant What-If Pruner
    // -----------------------------------------------------------------------

    pub fn snapshot_configs(&self) -> Vec<String> {
        let mut cfgs: Vec<String> = Vec::new();
        for sv in self.subvols.iter().flatten() {
            if sv.is_snapshot
                && let Some(sm) = &sv.snapper
                && !cfgs.contains(&sm.config)
            {
                cfgs.push(sm.config.clone());
            }
        }
        cfgs.sort();
        cfgs
    }

    pub fn snapshots_cliff(&self, config: &str) -> Vec<SnapshotRow> {
        self.snapshots_cliff_cancellable(config, &CancelToken::never())
            .expect("uncancellable snapshots_cliff")
    }

    pub fn snapshots_cliff_cancellable(
        &self,
        config: &str,
        cancel: &CancelToken,
    ) -> Result<Vec<SnapshotRow>, QueryError> {
        if cancel.is_cancelled() {
            return Err(QueryError::Cancelled);
        }
        let mut snap_slots: Vec<usize> = self
            .subvols
            .iter()
            .flatten()
            .filter(|sv| {
                sv.is_snapshot && sv.snapper.as_ref().is_some_and(|sm| sm.config == config)
            })
            .map(|sv| sv.slot)
            .collect();

        if snap_slots.is_empty() {
            return Ok(Vec::new());
        }

        snap_slots.sort_by_key(|&slot| {
            let sv = self.subvols[slot].as_ref().unwrap();
            (sv.otransid, sv.snapper.as_ref().map_or(0, |m| m.num))
        });

        let first_fam = self.subvols[snap_slots[0]].as_ref().unwrap().family_id;
        let single_family = snap_slots
            .iter()
            .all(|&s| self.subvols[s].as_ref().unwrap().family_id == first_fam);

        if single_family {
            let fam = &self.families[first_fam as usize];
            let mut config_local = LocalBits::EMPTY;
            for &s in &snap_slots {
                if let Some(loc) = fam.local_slot_of(s) {
                    config_local.set(loc);
                }
            }
            let target_live = fam.live_mask;
            let mut buckets_map: FxHashMap<LocalBits, u64> = FxHashMap::default();

            for ext_id in 0..self.extents.num_ids() {
                if (ext_id & 8191) == 0 && cancel.is_cancelled() {
                    return Err(QueryError::Cancelled);
                }
                let sec = self.extents.sectors[ext_id];
                if sec == 0 {
                    continue;
                }
                let mut local_union = LocalBits::EMPTY;
                let flow = self.extents.try_for_each_ref(ext_id as u32, |family, _, lb| {
                    if family != first_fam || lb.intersects(target_live) {
                        return ControlFlow::Break(());
                    }
                    local_union = local_union.or(lb);
                    ControlFlow::Continue(())
                });
                if flow.is_break() || !local_union.intersects(config_local) {
                    continue;
                }
                *buckets_map.entry(local_union).or_insert(0) += (sec as u64) << 12;
            }

            let buckets: Vec<(LocalBits, u64)> = buckets_map.into_iter().collect();
            let mut rows = Vec::with_capacity(snap_slots.len());
            let mut prefix_local = LocalBits::EMPTY;
            let mut prev_cum = 0u64;

            for &slot in &snap_slots {
                let Some(loc) = fam.local_slot_of(slot) else {
                    continue;
                };
                prefix_local.set(loc);
                let single = LocalBits::single(loc);
                let mut excl = 0u64;
                let mut cum = 0u64;
                for &(bits, bytes) in &buckets {
                    if bits == single {
                        excl += bytes;
                    }
                    if bits.is_subset_of(prefix_local) {
                        cum += bytes;
                    }
                }
                let sv = self.subvols[slot].as_ref().unwrap();
                rows.push(SnapshotRow {
                    slot,
                    root_id: sv.root_id,
                    snapper: sv.snapper.clone(),
                    exclusive_bytes: excl,
                    cumulative_pruned_bytes: cum,
                    cliff_delta_bytes: cum.saturating_sub(prev_cum),
                });
                prev_cum = cum;
            }
            return Ok(rows);
        }

        // Multi-family Snapper config fallback (e.g. original live subvol deleted & recreated):
        // track exact `(family_id, LocalBits)` buckets across all participating families.
        let mut config_per_fam = vec![LocalBits::EMPTY; self.families.len()];
        for &s in &snap_slots {
            let fid = self.subvols[s].as_ref().unwrap().family_id as usize;
            if let Some(loc) = self.families[fid].local_slot_of(s) {
                config_per_fam[fid].set(loc);
            }
        }
        let mut buckets_map: FxHashMap<Vec<(u16, LocalBits)>, u64> = FxHashMap::default();
        for ext_id in 0..self.extents.num_ids() {
            if (ext_id & 8191) == 0 && cancel.is_cancelled() {
                return Err(QueryError::Cancelled);
            }
            let sec = self.extents.sectors[ext_id];
            if sec == 0 {
                continue;
            }
            let mut per_fam: Vec<(u16, LocalBits)> = Vec::new();
            let flow = self.extents.try_for_each_ref(ext_id as u32, |family, _, lb| {
                let f = family as usize;
                if !lb.is_subset_of(config_per_fam[f]) {
                    return ControlFlow::Break(());
                }
                if let Some(entry) = per_fam.iter_mut().find(|x| x.0 == family) {
                    entry.1 = entry.1.or(lb);
                } else {
                    per_fam.push((family, lb));
                }
                ControlFlow::Continue(())
            });
            if flow.is_break() || per_fam.is_empty() {
                continue;
            }
            per_fam.sort_unstable_by_key(|&(f, _)| f);
            *buckets_map.entry(per_fam).or_insert(0) += (sec as u64) << 12;
        }
        let buckets: Vec<(Vec<(u16, LocalBits)>, u64)> = buckets_map.into_iter().collect();
        let mut prefix_per_fam = vec![LocalBits::EMPTY; self.families.len()];
        let mut rows = Vec::with_capacity(snap_slots.len());
        let mut prev_cum = 0u64;

        for &slot in &snap_slots {
            let sv = self.subvols[slot].as_ref().unwrap();
            let fid = sv.family_id;
            let Some(loc) = self.families[fid as usize].local_slot_of(slot) else {
                continue;
            };
            prefix_per_fam[fid as usize].set(loc);
            let single = LocalBits::single(loc);
            let mut excl = 0u64;
            let mut cum = 0u64;
            for (entries, bytes) in &buckets {
                if entries.len() == 1 && entries[0] == (fid, single) {
                    excl += *bytes;
                }
                if entries
                    .iter()
                    .all(|&(f, lb)| lb.is_subset_of(prefix_per_fam[f as usize]))
                {
                    cum += *bytes;
                }
            }
            rows.push(SnapshotRow {
                slot,
                root_id: sv.root_id,
                snapper: sv.snapper.clone(),
                exclusive_bytes: excl,
                cumulative_pruned_bytes: cum,
                cliff_delta_bytes: cum.saturating_sub(prev_cum),
            });
            prev_cum = cum;
        }
        Ok(rows)
    }

    pub fn what_if_snapshots(&self, config: &str, selected_nums: &[u64]) -> WhatIfResult {
        self.what_if_snapshots_cancellable(config, selected_nums, &CancelToken::never())
            .expect("uncancellable what_if_snapshots")
    }

    pub fn what_if_snapshots_cancellable(
        &self,
        config: &str,
        selected_nums: &[u64],
        cancel: &CancelToken,
    ) -> Result<WhatIfResult, QueryError> {
        if cancel.is_cancelled() {
            return Err(QueryError::Cancelled);
        }
        let mut selected_per_fam = vec![LocalBits::EMPTY; self.families.len()];
        let mut selected_count = 0usize;

        for sv in self.subvols.iter().flatten() {
            if sv.is_snapshot
                && let Some(sm) = &sv.snapper
                && sm.config == config
                && selected_nums.contains(&sm.num)
            {
                let fid = sv.family_id as usize;
                if let Some(loc) = self.families[fid].local_slot_of(sv.slot) {
                    selected_per_fam[fid].set(loc);
                    selected_count += 1;
                }
            }
        }
        if selected_count == 0 {
            return Ok(WhatIfResult {
                selected_count: 0,
                total_reclaimed_bytes: 0,
                individual_exclusive_sum: 0,
                shared_among_selected_bytes: 0,
                top_freed_ghosts: Vec::new(),
            });
        }

        let mut total_reclaimed = 0u64;
        let mut indiv_excl = 0u64;
        let mut anc_cache: Vec<Vec<u32>> = self
            .families
            .iter()
            .enumerate()
            .map(|(fi, f)| {
                if !selected_per_fam[fi].is_empty() {
                    vec![INVALID_IDX; f.num_inodes()]
                } else {
                    Vec::new()
                }
            })
            .collect();
        let mut freed_by_anc: FxHashMap<(u16, u32), u64> = FxHashMap::default();

        for ext_id in 0..self.extents.num_ids() {
            if (ext_id & 8191) == 0 && cancel.is_cancelled() {
                return Err(QueryError::Cancelled);
            }
            let sec = self.extents.sectors[ext_id];
            if sec == 0 {
                continue;
            }
            let mut first_ref: Option<(u16, u32)> = None;
            let mut single_slot: Option<(u16, LocalBits)> = None;
            let mut multiple_slots = false;
            let mut any_ref = false;

            let flow = self
                .extents
                .try_for_each_ref(ext_id as u32, |family, inode_idx, lb| {
                    if !lb.is_subset_of(selected_per_fam[family as usize]) {
                        return ControlFlow::Break(());
                    }
                    any_ref = true;
                    if first_ref.is_none() {
                        first_ref = Some((family, inode_idx));
                    }
                    if !multiple_slots {
                        match single_slot {
                            None => single_slot = Some((family, lb)),
                            Some((sf, prev)) if sf == family => {
                                single_slot = Some((sf, prev.or(lb)));
                            }
                            Some(_) => multiple_slots = true,
                        }
                    }
                    ControlFlow::Continue(())
                });
            if flow.is_break() || !any_ref {
                continue;
            }

            let sz = (sec as u64) << 12;
            total_reclaimed += sz;
            if !multiple_slots
                && let Some((_, bits)) = single_slot
                && bits.count() == 1
            {
                indiv_excl += sz;
            }
            if let Some((rfam, rino)) = first_ref {
                let (anc_idx, _) =
                    self.highest_ghost_ancestor_dense(rfam, rino, &mut anc_cache);
                *freed_by_anc.entry((rfam, anc_idx)).or_insert(0) += sz;
            }
        }

        let mut ranked: Vec<((u16, u32), u64)> = freed_by_anc.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1));
        ranked.truncate(12);
        let top: Vec<(String, u64)> = ranked
            .into_iter()
            .map(|((fid, anc_idx), sz)| (self.reconstruct_inode_path(fid, anc_idx), sz))
            .collect();

        Ok(WhatIfResult {
            selected_count,
            total_reclaimed_bytes: total_reclaimed,
            individual_exclusive_sum: indiv_excl,
            shared_among_selected_bytes: total_reclaimed.saturating_sub(indiv_excl),
            top_freed_ghosts: top,
        })
    }

    // -----------------------------------------------------------------------
    // Internal path resolution, dense subtree traversal & exact reflink math
    // -----------------------------------------------------------------------

    fn is_snapshots_container_family(&self, fam_id: u16) -> bool {
        let fam = &self.families[fam_id as usize];
        fam.name.ends_with("/.snapshots") || fam.name == "/.snapshots"
    }

    pub fn resolve_path(&self, norm_path: &str) -> Result<ResolvedTarget, String> {
        let mut best: Option<(usize, u16, String)> = None;
        for fam in &self.families {
            if fam.is_empty() || fam.name.starts_with("<toplevel") {
                continue;
            }
            if let Some(rel) = strip_mount_prefix(norm_path, &fam.name) {
                let len = fam.name.len();
                if best.as_ref().is_none_or(|(bl, _, _)| len > *bl) {
                    best = Some((len, fam.family_id, rel.to_string()));
                }
            }
        }

        let Some((_, fam_id, rel)) = best else {
            return Err(format!("path not inside any indexed subvolume: {norm_path}"));
        };
        if rel.is_empty() {
            return Ok(ResolvedTarget::FamilyRoot(fam_id));
        }

        let fam = &self.families[fam_id as usize];
        if fam.root_idx == INVALID_IDX {
            return Err(format!("empty family: {}", fam.name));
        }
        let all_active = fam.live_mask.or(fam.snap_mask);
        let components: Vec<&str> = rel.split('/').filter(|c| !c.is_empty()).collect();
        let mut cur_parents: Vec<(u32, LocalBits)> = vec![(fam.root_idx, all_active)];

        for (idx, comp) in components.iter().enumerate() {
            let comp_bytes = comp.as_bytes();
            let is_last = idx + 1 == components.len();
            let mut next_inodes: Vec<(u32, LocalBits)> = Vec::new();
            let mut next_nested: Vec<(u64, LocalBits)> = Vec::new();
            let mut edge_local = LocalBits::EMPTY;
            let mut matched_parents: Vec<u32> = Vec::new();

            for &(p, p_reach) in &cur_parents {
                fam.for_each_dir_edge(p, |e| {
                    if e.name_bytes != comp_bytes {
                        return;
                    }
                    let overlap = p_reach.and(e.slots);
                    if overlap.is_empty() {
                        return;
                    }
                    if !matched_parents.contains(&p) {
                        matched_parents.push(p);
                    }
                    edge_local = edge_local.or(overlap);
                    if let Some(rid) = fam.nested_root_id(e.target) {
                        if let Some(slot) = next_nested.iter_mut().find(|x| x.0 == rid) {
                            slot.1 = slot.1.or(overlap);
                        } else {
                            next_nested.push((rid, overlap));
                        }
                    } else if let Some(slot) = next_inodes.iter_mut().find(|x| x.0 == e.target) {
                        slot.1 = slot.1.or(overlap);
                    } else {
                        next_inodes.push((e.target, overlap));
                    }
                });
            }

            if next_inodes.is_empty() && next_nested.is_empty() {
                return Err(format!(
                    "path not found in live or any snapshot: {norm_path}"
                ));
            }

            if is_last {
                if !next_nested.is_empty() && next_inodes.is_empty() {
                    if let Some(&(rid, _)) = next_nested
                        .iter()
                        .find(|&&(_, m)| m.intersects(fam.live_mask))
                        && let Some(&slot) = self.root_id_to_slot.get(&rid)
                        && let Some(sv) = &self.subvols[slot]
                    {
                        return Ok(ResolvedTarget::FamilyRoot(sv.family_id));
                    }
                }
                return Ok(ResolvedTarget::Child {
                    fam_id,
                    parent_inodes: matched_parents,
                    name_bytes: comp_bytes.to_vec(),
                    inodes: next_inodes,
                    edges_local: edge_local,
                });
            }
            cur_parents = next_inodes;
        }

        Ok(ResolvedTarget::FamilyRoot(fam_id))
    }

    /// Look for historical regular-directory/file inodes at `norm_path` inside the longest
    /// strictly enclosing family (excluding `exclude_fam`). Returns `None` if no enclosing
    /// family has any non-nested-subvolume inodes at that path.
    fn resolve_enclosing_child(
        &self,
        norm_path: &str,
        exclude_fam: u16,
    ) -> Option<(u16, Vec<u32>, Vec<u8>, Vec<(u32, LocalBits)>, LocalBits)> {
        let mut best: Option<(usize, u16, String)> = None;
        for fam in &self.families {
            if fam.family_id == exclude_fam || fam.is_empty() || fam.name.starts_with("<toplevel") {
                continue;
            }
            if let Some(rel) = strip_mount_prefix(norm_path, &fam.name)
                && !rel.is_empty()
            {
                let len = fam.name.len();
                if best.as_ref().is_none_or(|(bl, _, _)| len > *bl) {
                    best = Some((len, fam.family_id, rel.to_string()));
                }
            }
        }
        let (_, pfid, rel) = best?;
        let pfam = &self.families[pfid as usize];
        if pfam.root_idx == INVALID_IDX {
            return None;
        }
        let all_active = pfam.live_mask.or(pfam.snap_mask);
        let components: Vec<&str> = rel.split('/').filter(|c| !c.is_empty()).collect();
        let mut cur_parents: Vec<(u32, LocalBits)> = vec![(pfam.root_idx, all_active)];

        for (idx, comp) in components.iter().enumerate() {
            let comp_bytes = comp.as_bytes();
            let is_last = idx + 1 == components.len();
            let mut next_inodes: Vec<(u32, LocalBits)> = Vec::new();
            let mut edge_local = LocalBits::EMPTY;
            let mut matched_parents: Vec<u32> = Vec::new();

            for &(p, p_reach) in &cur_parents {
                pfam.for_each_dir_edge(p, |e| {
                    if e.name_bytes != comp_bytes || pfam.nested_root_id(e.target).is_some() {
                        return;
                    }
                    let overlap = p_reach.and(e.slots);
                    if overlap.is_empty() {
                        return;
                    }
                    if !matched_parents.contains(&p) {
                        matched_parents.push(p);
                    }
                    edge_local = edge_local.or(overlap);
                    if let Some(slot) = next_inodes.iter_mut().find(|x| x.0 == e.target) {
                        slot.1 = slot.1.or(overlap);
                    } else {
                        next_inodes.push((e.target, overlap));
                    }
                });
            }

            if next_inodes.is_empty() {
                return None;
            }
            if is_last {
                return Some((
                    pfid,
                    matched_parents,
                    comp_bytes.to_vec(),
                    next_inodes,
                    edge_local,
                ));
            }
            cur_parents = next_inodes;
        }
        None
    }

    fn collect_family_into_dense(&self, fam_id: u16, scratch: &mut DenseScratch) {
        let f = fam_id as usize;
        if scratch.full_fam_tag[f] == scratch.cur_gen {
            return;
        }
        scratch.full_fam_tag[f] = scratch.cur_gen;
        scratch.touched_fams.push(fam_id);

        let fam = &self.families[f];
        // Follow only live nested subvolumes whose current `parent_root_id` is a live root of `fam`
        // (avoids pulling in moved or historical snapshot stubs).
        for &rid in &fam.nested_subvol_roots {
            if let Some(&slot) = self.root_id_to_slot.get(&rid)
                && let Some(sv) = &self.subvols[slot]
                && !sv.is_snapshot
                && !self.is_snapshots_container_family(sv.family_id)
            {
                let is_current_child = sv.parent_root_id.is_some_and(|pid| {
                    fam.live_slots
                        .iter()
                        .any(|&ls| self.subvols[ls].as_ref().is_some_and(|l| l.root_id == pid))
                });
                if is_current_child {
                    self.collect_family_into_dense(sv.family_id, scratch);
                }
            }
        }
    }

    fn collect_child_into_dense(
        &self,
        fam_id: u16,
        parent_inodes: &[u32],
        child_name_bytes: &[u8],
        root_inodes: &[(u32, LocalBits)],
        multi_name_targets: Option<&FxHashSet<u32>>,
        scratch: &mut DenseScratch,
        cancel: &CancelToken,
    ) -> Result<(), QueryError> {
        let fam = &self.families[fam_id as usize];
        scratch.sparse_fam = fam_id;
        scratch.root_entry_fam = fam_id;
        scratch.root_entry_parents.clear();
        scratch.root_entry_parents.extend_from_slice(parent_inodes);
        scratch.root_entry_name.clear();
        scratch.root_entry_name.extend_from_slice(child_name_bytes);
        scratch.root_entry_exclusive_inodes.clear();
        if let Some(multi) = multi_name_targets {
            for &(idx, _) in root_inodes {
                if !multi.contains(&idx) {
                    scratch.root_entry_exclusive_inodes.push(idx);
                }
            }
        }

        let default_reach = root_inodes
            .iter()
            .fold(LocalBits::EMPTY, |acc, &(_, m)| acc.or(m));
        scratch.subtree_reach = default_reach;

        let tag_gen = scratch.cur_gen;
        let f = fam_id as usize;
        let mut stack: Vec<(u32, LocalBits)> = Vec::new();
        for &(idx, reach) in root_inodes {
            if reach.is_empty() {
                continue;
            }
            if !scratch.is_dense {
                match scratch.sparse_inos.get_mut(&idx) {
                    None => {
                        scratch.sparse_inos.insert(idx, reach);
                        scratch.collected_inodes.push((fam_id, idx));
                        stack.push((idx, reach));
                    }
                    Some(prev) => {
                        let combined = prev.or(reach);
                        if combined != *prev {
                            *prev = combined;
                            stack.push((idx, combined));
                        }
                    }
                }
            } else if scratch.ino_tags[f][idx as usize] != tag_gen {
                scratch.ino_tags[f][idx as usize] = tag_gen;
                if reach != default_reach {
                    scratch.ino_reach_override.insert((fam_id, idx), reach);
                }
                scratch.collected_inodes.push((fam_id, idx));
                stack.push((idx, reach));
            } else {
                let prev = scratch.inode_reach(fam_id, idx);
                let combined = prev.or(reach);
                if combined != prev {
                    if combined == default_reach {
                        scratch.ino_reach_override.remove(&(fam_id, idx));
                    } else {
                        scratch.ino_reach_override.insert((fam_id, idx), combined);
                    }
                    stack.push((idx, combined));
                }
            }
        }

        let mut nested_to_collect: Vec<u16> = Vec::new();
        let mut pops: usize = 0;
        while let Some((cur, cur_reach)) = stack.pop() {
            pops += 1;
            if (pops & 4095) == 0 && cancel.is_cancelled() {
                return Err(QueryError::Cancelled);
            }
            if fam.dir_has_any_edges(cur) {
                if !scratch.is_dense {
                    scratch
                        .sparse_dirs
                        .entry(cur)
                        .and_modify(|m| *m = m.or(cur_reach))
                        .or_insert(cur_reach);
                } else if scratch.dir_tags[f][cur as usize] != tag_gen {
                    scratch.dir_tags[f][cur as usize] = tag_gen;
                    if cur_reach != default_reach {
                        scratch.dir_reach_override.insert((fam_id, cur), cur_reach);
                    }
                } else {
                    let prev_d = scratch.dir_reach(fam_id, cur);
                    let comb_d = prev_d.or(cur_reach);
                    if comb_d != prev_d {
                        if comb_d == default_reach {
                            scratch.dir_reach_override.remove(&(fam_id, cur));
                        } else {
                            scratch.dir_reach_override.insert((fam_id, cur), comb_d);
                        }
                    }
                }

                fam.for_each_dir_edge(cur, |e| {
                    if e.name_bytes == b".snapshots" {
                        return;
                    }
                    let child_reach = cur_reach.and(e.slots);
                    if child_reach.is_empty() {
                        return;
                    }
                    if let Some(rid) = fam.nested_root_id(e.target) {
                        // Only follow live nested subvolumes mounted at this path (not snapshot stubs).
                        if child_reach.intersects(fam.live_mask)
                            && let Some(&slot) = self.root_id_to_slot.get(&rid)
                            && let Some(sv) = &self.subvols[slot]
                            && !sv.is_snapshot
                            && !self.is_snapshots_container_family(sv.family_id)
                        {
                            nested_to_collect.push(sv.family_id);
                        }
                    } else if !scratch.is_dense {
                        match scratch.sparse_inos.get_mut(&e.target) {
                            None => {
                                scratch.sparse_inos.insert(e.target, child_reach);
                                scratch.collected_inodes.push((fam_id, e.target));
                                stack.push((e.target, child_reach));
                                if scratch.sparse_inos.len() > SPARSE_INODE_THRESHOLD {
                                    scratch.promote_to_dense(fam_id, fam.num_inodes());
                                }
                            }
                            Some(prev) => {
                                let combined = prev.or(child_reach);
                                if combined != *prev {
                                    *prev = combined;
                                    stack.push((e.target, combined));
                                }
                            }
                        }
                    } else if scratch.ino_tags[f][e.target as usize] != tag_gen {
                        scratch.ino_tags[f][e.target as usize] = tag_gen;
                        if child_reach != default_reach {
                            scratch
                                .ino_reach_override
                                .insert((fam_id, e.target), child_reach);
                        }
                        scratch.collected_inodes.push((fam_id, e.target));
                        stack.push((e.target, child_reach));
                    } else {
                        let prev = scratch.inode_reach(fam_id, e.target);
                        let combined = prev.or(child_reach);
                        if combined != prev {
                            if combined == default_reach {
                                scratch.ino_reach_override.remove(&(fam_id, e.target));
                            } else {
                                scratch
                                    .ino_reach_override
                                    .insert((fam_id, e.target), combined);
                            }
                            stack.push((e.target, combined));
                        }
                    }
                });
            }
        }
        for nfid in nested_to_collect {
            self.collect_family_into_dense(nfid, scratch);
        }
        Ok(())
    }

    fn compute_subtree_breakdown_dense(
        &self,
        scratch: &mut DenseScratch,
        roles: &FamRoleMasks,
        cancel: &CancelToken,
    ) -> Result<SpaceBreakdown, QueryError> {
        for i in 0..scratch.touched_fams.len() {
            if cancel.is_cancelled() {
                return Err(QueryError::Cancelled);
            }
            let fid = scratch.touched_fams[i];
            let fam = &self.families[fid as usize];
            for &eid in &fam.file_ext_ids {
                scratch.mark_ext(eid);
            }
            for extra in fam.extra_file_extents.values() {
                for &eid in extra {
                    scratch.mark_ext(eid);
                }
            }
        }
        for i in 0..scratch.collected_inodes.len() {
            if (i & 8191) == 0 && cancel.is_cancelled() {
                return Err(QueryError::Cancelled);
            }
            let (fid, ino_idx) = scratch.collected_inodes[i];
            let fam = &self.families[fid as usize];
            fam.for_each_file_ext(ino_idx, |eid| scratch.mark_ext(eid));
        }

        let mut bd = SpaceBreakdown::default();
        let mut large_ext_dir_cache: FxHashMap<(u16, u32), FxHashMap<u32, LocalBits>> =
            FxHashMap::default();

        for idx in 0..scratch.touched_exts.len() {
            if (idx & 4095) == 0 && cancel.is_cancelled() {
                return Err(QueryError::Cancelled);
            }
            let ext_id = scratch.touched_exts[idx];
            let sec = self.extents.sectors[ext_id as usize];
            if sec == 0 {
                continue;
            }

            let mut any_ref_inside = false;
            let mut all_refs_inside = true;
            let mut has_live = false;
            let mut has_snap = false;
            let mut has_snap_live = false;
            let mut has_unsnap_live = false;

            let _ = self.extents.try_for_each_ref(ext_id, |family, inode_idx, lb| {
                let ino_reach = scratch.inode_reach(family, inode_idx);
                if ino_reach.is_empty() {
                    all_refs_inside = false;
                    return if any_ref_inside {
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    };
                }
                let inside_bits = lb.and(ino_reach);
                if !inside_bits.is_empty() {
                    any_ref_inside = true;
                }
                if !lb.is_subset_of(ino_reach) {
                    all_refs_inside = false;
                    return if any_ref_inside {
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    };
                }

                let f = family as usize;
                if all_refs_inside && !scratch.is_full_family(family) {
                    let rfam = &self.families[f];
                    // Fast path (99.9% of inodes): single interior parent OR exclusive root entry.
                    let single_interior = match rfam.primary_parent(inode_idx) {
                        Some((p0, false)) => {
                            lb.is_subset_of(scratch.dir_reach(family, p0))
                                || scratch.is_exclusive_root_inode(family, p0, inode_idx)
                        }
                        _ => false,
                    };
                    if !single_interior {
                        let ext_local = if let Some(&cached) =
                            scratch.ext_slots_cache.get(&(family, inode_idx))
                        {
                            cached
                        } else {
                            let computed = self.external_local_slots_for_inode(
                                scratch,
                                family,
                                inode_idx,
                                &mut large_ext_dir_cache,
                            );
                            scratch.ext_slots_cache.insert((family, inode_idx), computed);
                            computed
                        };
                        if lb.intersects(ext_local) {
                            all_refs_inside = false;
                            return if any_ref_inside {
                                ControlFlow::Break(())
                            } else {
                                ControlFlow::Continue(())
                            };
                        }
                    }
                }
                if all_refs_inside {
                    if lb.intersects(roles.live[f]) {
                        has_live = true;
                        if roles.is_unsnap_live[f] {
                            has_unsnap_live = true;
                        } else {
                            has_snap_live = true;
                        }
                    }
                    if lb.intersects(roles.snap[f]) {
                        has_snap = true;
                    }
                }
                ControlFlow::Continue(())
            });

            if !any_ref_inside {
                // Stale reverse entry from `sync()` or non-overlapping snapshot.
                continue;
            }

            let sz = (sec as u64) << 12;
            bd.total_bytes += sz;

            if !all_refs_inside {
                bd.shared_elsewhere_bytes += sz;
                continue;
            }

            bd.reclaim_scrub_bytes += sz;

            if !has_live && has_snap {
                bd.ghost_bytes += sz;
            } else if has_live && has_snap {
                bd.shared_snap_bytes += sz;
            } else if has_unsnap_live && !has_snap && !has_snap_live {
                bd.unsnapshotted_bytes += sz;
                bd.reclaim_live_bytes += sz;
            } else {
                bd.live_only_bytes += sz;
                bd.reclaim_live_bytes += sz;
            }
        }

        Ok(bd)
    }

    fn external_local_slots_for_inode(
        &self,
        scratch: &DenseScratch,
        fam_id: u16,
        inode_idx: u32,
        large_ext_dir_cache: &mut FxHashMap<(u16, u32), FxHashMap<u32, LocalBits>>,
    ) -> LocalBits {
        let fam = &self.families[fam_id as usize];
        let mut ext = LocalBits::EMPTY;
        fam.for_each_parent(inode_idx, |p| {
            let interior_reach = scratch.dir_reach(fam_id, p);
            let pi = p as usize;
            let csr_len = if pi + 1 < fam.dir_offsets.len() {
                (fam.dir_offsets[pi + 1] - fam.dir_offsets[pi]) as usize
            } else {
                0
            };
            if csr_len <= 64 {
                fam.for_each_dir_edge(p, |e| {
                    if e.target == inode_idx && !scratch.is_root_entry_edge(fam_id, p, e.name_bytes)
                    {
                        let outside_slots = e.slots.and_not(interior_reach);
                        ext = ext.or(outside_slots);
                    }
                });
            } else {
                let map = large_ext_dir_cache.entry((fam_id, p)).or_insert_with(|| {
                    let mut m: FxHashMap<u32, LocalBits> =
                        FxHashMap::with_capacity_and_hasher(csr_len, Default::default());
                    fam.for_each_dir_edge(p, |e| {
                        if (e.target & NESTED_SUBVOL_BIT) == 0
                            && !scratch.is_root_entry_edge(fam_id, p, e.name_bytes)
                        {
                            let outside_slots = e.slots.and_not(interior_reach);
                            if !outside_slots.is_empty() {
                                let entry = m.entry(e.target).or_insert(LocalBits::EMPTY);
                                *entry = entry.or(outside_slots);
                            }
                        }
                    });
                    m
                });
                if let Some(&lb) = map.get(&inode_idx) {
                    ext = ext.or(lb);
                }
            }
        });
        ext
    }

    fn collect_external_edges_raw(
        &self,
        scratch: &DenseScratch,
        fam_id: u16,
        inode_idx: u32,
    ) -> Vec<(u32, Box<[u8]>, LocalBits)> {
        let fam = &self.families[fam_id as usize];
        let mut out = Vec::new();
        fam.for_each_parent(inode_idx, |p| {
            let interior_reach = scratch.dir_reach(fam_id, p);
            fam.for_each_dir_edge(p, |e| {
                if e.target == inode_idx && !scratch.is_root_entry_edge(fam_id, p, e.name_bytes) {
                    let outside_slots = e.slots.and_not(interior_reach);
                    if !outside_slots.is_empty() {
                        out.push((p, e.name_bytes.into(), outside_slots));
                    }
                }
            });
        });
        out
    }

    /// Reconstruct a canonical human path for `(fam_id, inode_idx)` by walking `parent_idx`.
    pub fn reconstruct_inode_path(&self, fam_id: u16, inode_idx: u32) -> String {
        let fam = &self.families[fam_id as usize];
        if inode_idx == fam.root_idx {
            return fam.name.clone();
        }
        let mut parts: Vec<String> = Vec::new();
        let mut cur = inode_idx;
        let mut depth = 0usize;
        while cur != fam.root_idx && depth < 128 {
            depth += 1;
            let Some((parent_idx, name_bytes)) = find_best_parent_edge(fam, cur) else {
                parts.push("<unlinked>".to_string());
                break;
            };
            parts.push(String::from_utf8_lossy(name_bytes).into_owned());
            cur = parent_idx;
        }
        parts.reverse();
        let mut out = fam.name.clone();
        for p in parts {
            out = join_display_path(&out, &p);
        }
        out
    }

    /// Walk upward from a ghost inode to find its highest fully-ghost ancestor (whose parent
    /// still exists in live), memoized in a flat `Vec<u32>` per family.
    fn highest_ghost_ancestor_dense(
        &self,
        fam_id: u16,
        inode_idx: u32,
        cache: &mut [Vec<u32>],
    ) -> (u32, bool) {
        let f = fam_id as usize;
        let fam = &self.families[f];
        if cache[f].is_empty() {
            return (inode_idx, fam.is_dir(inode_idx));
        }
        let cached = cache[f][inode_idx as usize];
        if cached != INVALID_IDX {
            return (cached & !NESTED_SUBVOL_BIT, (cached & NESTED_SUBVOL_BIT) != 0);
        }

        let mut chain: Vec<u32> = Vec::new();
        let mut cur = inode_idx;
        let mut cur_is_dir = fam.is_dir(cur);
        let mut depth = 0usize;

        while cur != fam.root_idx && depth < 128 {
            let c = cache[f][cur as usize];
            if c != INVALID_IDX {
                cur = c & !NESTED_SUBVOL_BIT;
                cur_is_dir = (c & NESTED_SUBVOL_BIT) != 0;
                break;
            }
            chain.push(cur);
            depth += 1;
            let Some((p, _)) = fam.primary_parent(cur) else {
                break;
            };
            if p == fam.root_idx {
                break;
            }
            if fam.inode_local_bits(p).intersects(fam.live_mask) {
                break;
            }
            cur = p;
            cur_is_dir = true;
        }

        let packed = cur | if cur_is_dir { NESTED_SUBVOL_BIT } else { 0 };
        for node in chain {
            cache[f][node as usize] = packed;
        }
        (cur, cur_is_dir)
    }
}

fn find_best_parent_edge(fam: &FamilyTree, child_idx: u32) -> Option<(u32, &[u8])> {
    let mut best: Option<(u32, &[u8])> = None;
    let mut found_live = false;
    fam.for_each_parent(child_idx, |p| {
        if found_live {
            return;
        }
        fam.for_each_dir_edge(p, |e| {
            if found_live {
                return;
            }
            if e.target == child_idx {
                if e.slots.intersects(fam.live_mask) {
                    best = Some((p, e.name_bytes));
                    found_live = true;
                } else if best.is_none() {
                    best = Some((p, e.name_bytes));
                }
            }
        });
    });
    best
}

fn normalize_path(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed == "/" {
        return "/".to_string();
    }
    trimmed.trim_end_matches('/').to_string()
}

fn strip_mount_prefix<'a>(path: &'a str, mount: &str) -> Option<&'a str> {
    if mount == "/" {
        return path.strip_prefix('/');
    }
    if path == mount {
        return Some("");
    }
    path.strip_prefix(mount)?.strip_prefix('/')
}

fn join_display_path(base: &str, child: &str) -> String {
    if base == "/" {
        format!("/{child}")
    } else if base.ends_with('/') {
        format!("{base}{child}")
    } else {
        format!("{base}/{child}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extents::{ExtentTable, RawExtRef};
    use crate::family::ExtraDirEdge;
    use crate::index::SubvolInfo;
    use std::path::PathBuf;

    fn mk_sv(
        slot: usize,
        root_id: u64,
        family_id: u16,
        mount: &str,
        is_snap: bool,
        cfg: &str,
        num: Option<u64>,
    ) -> SubvolInfo {
        SubvolInfo {
            slot,
            root_id,
            parent_root_id: None,
            family_id,
            toprel: String::new(),
            mount_path: Some(mount.to_string()),
            uuid: [0; 16],
            parent_uuid: [0; 16],
            received_uuid: [0; 16],
            is_readonly: is_snap,
            is_snapshot: is_snap,
            generation: 100 + slot as u64,
            ctransid: 100 + slot as u64,
            otransid: 100 + slot as u64,
            otime_sec: 0,
            indexed_gen: 100 + slot as u64,
            snapper: num.map(|n| SnapperMeta {
                config: cfg.to_string(),
                num: n,
                date: format!("2026-12-0{n}"),
                cleanup: "timeline".to_string(),
                description: "timeline".to_string(),
            }),
        }
    }

    fn add_edge(f: &mut FamilyTree, p: u32, name: &str, c: u32, slots: LocalBits) {
        f.extra_dir_edges.entry(p).or_default().push(ExtraDirEdge {
            name: name.as_bytes().into(),
            target: c,
            slots,
        });
        if (c & NESTED_SUBVOL_BIT) == 0 {
            f.add_parent(c, p);
        }
    }

    /// Build a synthetic multi-snapshot compact-arena BtrfsIndex in memory to verify reflinks,
    /// POSIX hardlinks, cross-snapshot renames, Ghosts, and Snapshot Cliffs.
    fn make_test_index() -> BtrfsIndex {
        let mut fam_home = FamilyTree::new_empty(0, "/home".to_string());
        fam_home.live_slots = vec![2];
        fam_home.snapshot_slots = vec![0, 1];
        fam_home.register_local_slot(0).unwrap();
        fam_home.register_local_slot(1).unwrap();
        fam_home.register_local_slot(2).unwrap();
        fam_home.recompute_local_masks();

        let all_home = LocalBits::single(0)
            .or(LocalBits::single(1))
            .or(LocalBits::single(2));
        let snaps_only = LocalBits::single(0).or(LocalBits::single(1));
        let live_only = LocalBits::single(2);
        let snap0_only = LocalBits::single(0);

        let i_root = fam_home.get_or_insert_inode_live(256, true, all_home);
        let i_dir_a = fam_home.get_or_insert_inode_live(300, true, all_home);
        let i_dir_b = fam_home.get_or_insert_inode_live(301, true, all_home);
        let i_ghost = fam_home.get_or_insert_inode_live(302, true, snaps_only);

        let i_ref_a = fam_home.get_or_insert_inode_live(400, false, live_only);
        let i_ref_b = fam_home.get_or_insert_inode_live(401, false, live_only);
        let i_hl = fam_home.get_or_insert_inode_live(402, false, live_only);
        let i_big = fam_home.get_or_insert_inode_live(403, false, snaps_only);
        let i_moved = fam_home.get_or_insert_inode_live(404, false, all_home);
        let i_uniq = fam_home.get_or_insert_inode_live(405, false, live_only);
        let i_s0 = fam_home.get_or_insert_inode_live(406, false, snap0_only);

        add_edge(&mut fam_home, i_root, "dirA", i_dir_a, all_home);
        add_edge(&mut fam_home, i_root, "dirB", i_dir_b, all_home);
        add_edge(&mut fam_home, i_root, "ghost_dir", i_ghost, snaps_only);

        add_edge(&mut fam_home, i_dir_a, "reflink_a", i_ref_a, live_only);
        add_edge(&mut fam_home, i_dir_b, "reflink_b", i_ref_b, live_only);
        add_edge(&mut fam_home, i_dir_a, "hl_a", i_hl, live_only);
        add_edge(&mut fam_home, i_dir_b, "hl_b", i_hl, live_only);
        add_edge(&mut fam_home, i_ghost, "big.gguf", i_big, snaps_only);
        add_edge(&mut fam_home, i_dir_a, "moved.bin", i_moved, snaps_only);
        add_edge(&mut fam_home, i_dir_b, "moved.bin", i_moved, live_only);
        add_edge(&mut fam_home, i_dir_a, "unique_live.bin", i_uniq, live_only);
        add_edge(&mut fam_home, i_dir_a, "snap0_only.bin", i_s0, snap0_only);

        const GIB_SEC: u32 = (1024 * 1024 * 1024u64 >> 12) as u32;
        let raw_exts = vec![
            RawExtRef { bytenr: 1000, sectors: 20 * GIB_SEC, inode_idx: i_ref_a, family: 0, local_lo: live_only.lo, local_hi: 0 },
            RawExtRef { bytenr: 1000, sectors: 20 * GIB_SEC, inode_idx: i_ref_b, family: 0, local_lo: live_only.lo, local_hi: 0 },
            RawExtRef { bytenr: 1001, sectors: 10 * GIB_SEC, inode_idx: i_hl, family: 0, local_lo: live_only.lo, local_hi: 0 },
            RawExtRef { bytenr: 1002, sectors: 50 * GIB_SEC, inode_idx: i_big, family: 0, local_lo: snaps_only.lo, local_hi: 0 },
            RawExtRef { bytenr: 1003, sectors: 30 * GIB_SEC, inode_idx: i_moved, family: 0, local_lo: all_home.lo, local_hi: 0 },
            RawExtRef { bytenr: 1004, sectors: 5 * GIB_SEC, inode_idx: i_uniq, family: 0, local_lo: live_only.lo, local_hi: 0 },
            RawExtRef { bytenr: 1005, sectors: 4 * GIB_SEC, inode_idx: i_s0, family: 0, local_lo: snap0_only.lo, local_hi: 0 },
        ];

        let mut families = vec![fam_home];
        let extents = ExtentTable::build_parallel(vec![raw_exts], &mut families).unwrap();

        let mut root_id_to_slot = FxHashMap::default();
        root_id_to_slot.insert(300, 0);
        root_id_to_slot.insert(301, 1);
        root_id_to_slot.insert(257, 2);

        let mut idx = BtrfsIndex {
            proxy_socket: PathBuf::from("/dev/null"),
            health: Default::default(),
            subvols: vec![
                Some(mk_sv(0, 300, 0, "/home", true, "home", Some(1))),
                Some(mk_sv(1, 301, 0, "/home", true, "home", Some(2))),
                Some(mk_sv(2, 257, 0, "/home", false, "home", None)),
            ],
            root_id_to_slot,
            families,
            extents,
            build_stats: Default::default(),
            pending_sync: Default::default(),
        };
        idx.recompute_role_masks();
        idx
    }

    #[test]
    fn reflinks_hardlinks_renames_ghosts_and_cliffs_are_exact() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let idx = make_test_index();

        let sum = idx.summary();
        assert_eq!(sum.total_indexed_data_bytes, 119 * GIB);
        assert_eq!(sum.live_only_bytes, 35 * GIB);
        assert_eq!(sum.shared_live_snap_bytes, 30 * GIB);
        assert_eq!(sum.ghost_bytes, 54 * GIB);

        let view = idx.explore(Some("/home")).unwrap();
        let dir_a = view.rows.iter().find(|r| r.name == "dirA").unwrap();
        assert_eq!(dir_a.space.total_bytes, 69 * GIB);
        assert_eq!(dir_a.space.shared_elsewhere_bytes, 60 * GIB);
        assert_eq!(dir_a.space.reclaim_scrub_bytes, 9 * GIB);
        assert_eq!(dir_a.space.reclaim_live_bytes, 5 * GIB);
        assert_eq!(dir_a.space.ghost_bytes, 4 * GIB);

        let ghost_dir = view.rows.iter().find(|r| r.name == "ghost_dir").unwrap();
        assert!(ghost_dir.is_ghost);
        assert_eq!(ghost_dir.space.total_bytes, 50 * GIB);
        assert_eq!(ghost_dir.space.ghost_bytes, 50 * GIB);
        assert_eq!(ghost_dir.space.reclaim_scrub_bytes, 50 * GIB);
        assert_eq!(ghost_dir.space.reclaim_live_bytes, 0);

        let insp = idx.inspect("/home/dirA/moved.bin").unwrap();
        assert_eq!(insp.space.total_bytes, 30 * GIB);
        assert_eq!(insp.space.reclaim_scrub_bytes, 0);
        assert_eq!(insp.space.shared_elsewhere_bytes, 30 * GIB);
        assert!(
            insp.external_refs
                .iter()
                .any(|e| e.path == "/home/dirB/moved.bin" && e.is_live)
        );

        let ghosts = idx.ghosts(Some("home"), 10);
        assert_eq!(ghosts.len(), 2);
        assert_eq!(ghosts[0].path, "/home/ghost_dir");
        assert_eq!(ghosts[0].reclaim_bytes, 50 * GIB);
        assert_eq!(ghosts[1].path, "/home/dirA/snap0_only.bin");
        assert_eq!(ghosts[1].reclaim_bytes, 4 * GIB);

        let cliff = idx.snapshots_cliff("home");
        assert_eq!(cliff.len(), 2);
        assert_eq!(cliff[0].exclusive_bytes, 4 * GIB);
        assert_eq!(cliff[0].cumulative_pruned_bytes, 4 * GIB);
        assert_eq!(cliff[1].exclusive_bytes, 0);
        assert_eq!(cliff[1].cumulative_pruned_bytes, 54 * GIB);
        assert_eq!(cliff[1].cliff_delta_bytes, 50 * GIB);

        let wi = idx.what_if_snapshots("home", &[1, 2]);
        assert_eq!(wi.total_reclaimed_bytes, 54 * GIB);
        assert_eq!(wi.individual_exclusive_sum, 4 * GIB);
        assert_eq!(wi.shared_among_selected_bytes, 50 * GIB);
        assert_eq!(
            wi.top_freed_ghosts[0],
            ("/home/ghost_dir".to_string(), 50 * GIB)
        );
    }

    #[test]
    fn renamed_dir_plus_new_child_does_not_leak_across_snapshots() {
        const MIB_SEC: u32 = (1024 * 1024u64 >> 12) as u32;
        const MIB: u64 = 1024 * 1024;
        // Snap 0 has /old_dir (inum 300) containing shared.bin (10 MiB, in snap0 + live).
        // Live renames inode 300 to /new_dir and creates /new_dir/live_only.bin (20 MiB, live only).
        let snap0 = LocalBits::single(0);
        let live = LocalBits::single(1);
        let both = snap0.or(live);

        let mut fam = FamilyTree::new_empty(0, "/home".to_string());
        fam.register_local_slot(0).unwrap();
        fam.register_local_slot(1).unwrap();
        let i_root = fam.get_or_insert_inode_live(256, true, both);
        let i_dir = fam.get_or_insert_inode_live(300, true, both);
        let i_shared = fam.get_or_insert_inode_live(400, false, both);
        let i_new = fam.get_or_insert_inode_live(401, false, live);

        add_edge(&mut fam, i_root, "old_dir", i_dir, snap0);
        add_edge(&mut fam, i_root, "new_dir", i_dir, live);
        add_edge(&mut fam, i_dir, "shared.bin", i_shared, both);
        add_edge(&mut fam, i_dir, "live_only.bin", i_new, live);

        let raw = vec![
            RawExtRef { bytenr: 1000, sectors: 10 * MIB_SEC, inode_idx: i_shared, family: 0, local_lo: both.lo, local_hi: 0 },
            RawExtRef { bytenr: 2000, sectors: 20 * MIB_SEC, inode_idx: i_new, family: 0, local_lo: live.lo, local_hi: 0 },
        ];
        let mut families = vec![fam];
        let extents = ExtentTable::build_parallel(vec![raw], &mut families).unwrap();
        let mut idx = BtrfsIndex {
            proxy_socket: PathBuf::from("/dev/null"),
            health: Default::default(),
            subvols: vec![
                Some(mk_sv(0, 300, 0, "/home", true, "home", Some(1))),
                Some(mk_sv(1, 257, 0, "/home", false, "home", None)),
            ],
            root_id_to_slot: FxHashMap::default(),
            families,
            extents,
            build_stats: Default::default(),
            pending_sync: Default::default(),
        };
        idx.recompute_role_masks();

        // /home/old_dir/live_only.bin NEVER existed in any snapshot or live!
        assert!(idx.resolve_path("/home/old_dir/live_only.bin").is_err());

        // Inspecting /home/old_dir must ONLY see shared.bin (10 MiB, shared_elsewhere), NEVER live_only.bin!
        let old_insp = idx.inspect("/home/old_dir").unwrap();
        assert_eq!(old_insp.space.total_bytes, 10 * MIB);
        assert_eq!(old_insp.space.reclaim_scrub_bytes, 0);
        assert_eq!(old_insp.space.shared_elsewhere_bytes, 10 * MIB);

        // Inspecting /home/new_dir sees both (30 MiB total: 20 MiB live-only reclaimable, 10 MiB shared with /old_dir).
        let new_insp = idx.inspect("/home/new_dir").unwrap();
        assert_eq!(new_insp.space.total_bytes, 30 * MIB);
        assert_eq!(new_insp.space.reclaim_live_bytes, 20 * MIB);
        assert_eq!(new_insp.space.shared_elsewhere_bytes, 10 * MIB);
    }

    #[test]
    fn stale_reverse_extent_after_sync_does_not_inflate_explore_or_inspect() {
        const MIB_SEC: u32 = (1024 * 1024u64 >> 12) as u32;
        const MIB: u64 = 1024 * 1024;
        let live = LocalBits::single(0);

        let mut fam = FamilyTree::new_empty(0, "/home".to_string());
        fam.register_local_slot(0).unwrap();
        let i_root = fam.get_or_insert_inode_live(256, true, live);
        let i_f1 = fam.get_or_insert_inode_live(400, false, live);
        let i_f2 = fam.get_or_insert_inode_live(401, false, live);
        add_edge(&mut fam, i_root, "f1", i_f1, live);
        add_edge(&mut fam, i_root, "f2", i_f2, live);

        // Initially f1 and f2 reflink ext 1000 (10 MiB).
        let raw = vec![
            RawExtRef { bytenr: 1000, sectors: 10 * MIB_SEC, inode_idx: i_f1, family: 0, local_lo: live.lo, local_hi: 0 },
            RawExtRef { bytenr: 1000, sectors: 10 * MIB_SEC, inode_idx: i_f2, family: 0, local_lo: live.lo, local_hi: 0 },
        ];
        let mut families = vec![fam];
        let mut extents = ExtentTable::build_parallel(vec![raw], &mut families).unwrap();

        // Simulate `sync()` rewriting f1 to ext 2000 (5 MiB) while f2 still holds ext 1000.
        let ext1000 = extents.bytenr_to_id(1000).unwrap();
        extents.clear_ref_mask_live(ext1000, 0, i_f1, live);
        let ext2000 = extents.add_ref_live(2000, 5 * MIB, 0, i_f1, live);
        families[0].extra_file_extents.entry(i_f1).or_default().push(ext2000);

        let mut idx = BtrfsIndex {
            proxy_socket: PathBuf::from("/dev/null"),
            health: Default::default(),
            subvols: vec![Some(mk_sv(0, 257, 0, "/home", false, "home", None))],
            root_id_to_slot: FxHashMap::default(),
            families,
            extents,
            build_stats: Default::default(),
            pending_sync: Default::default(),
        };
        idx.recompute_role_masks();

        // f1's reverse CSR still contains stale `ext1000`, but inspect/explore MUST report only 5 MiB!
        let insp = idx.inspect("/home/f1").unwrap();
        assert_eq!(insp.space.total_bytes, 5 * MIB);
        assert_eq!(insp.space.reclaim_live_bytes, 5 * MIB);
        assert_eq!(insp.space.shared_elsewhere_bytes, 0);
    }

    #[test]
    fn hardlinked_ghost_across_two_dirs_and_multi_family_whatif_are_exact() {
        const MIB_SEC: u32 = (1024 * 1024u64 >> 12) as u32;
        const MIB: u64 = 1024 * 1024;
        // Family 0: snap #1 (slot 0, local 0), snap #2 (slot 1, local 1), live (slot 2, local 2)
        // Family 1: snap #3 (slot 3, local 0), snap #4 (slot 4, local 1) — same config "home"!
        let mut f0 = FamilyTree::new_empty(0, "/home".to_string());
        f0.register_local_slot(0).unwrap();
        f0.register_local_slot(1).unwrap();
        f0.register_local_slot(2).unwrap();
        let s01 = LocalBits::single(0).or(LocalBits::single(1));
        let all0 = s01.or(LocalBits::single(2));
        let r0 = f0.get_or_insert_inode_live(256, true, all0);
        let ga = f0.get_or_insert_inode_live(300, true, s01);
        let gb = f0.get_or_insert_inode_live(301, true, s01);
        let hl = f0.get_or_insert_inode_live(400, false, s01);
        add_edge(&mut f0, r0, "ghostA", ga, s01);
        add_edge(&mut f0, r0, "ghostB", gb, s01);
        add_edge(&mut f0, ga, "hardlinked.bin", hl, s01);
        add_edge(&mut f0, gb, "hardlinked.bin", hl, s01);

        let mut f1 = FamilyTree::new_empty(1, "/home_old".to_string());
        f1.register_local_slot(3).unwrap();
        f1.register_local_slot(4).unwrap();
        let r1 = f1.get_or_insert_inode_live(256, true, LocalBits::single(0).or(LocalBits::single(1)));
        let f1_s3 = f1.get_or_insert_inode_live(400, false, LocalBits::single(0));
        let f1_s4 = f1.get_or_insert_inode_live(401, false, LocalBits::single(1));
        add_edge(&mut f1, r1, "only_s3.bin", f1_s3, LocalBits::single(0));
        add_edge(&mut f1, r1, "only_s4.bin", f1_s4, LocalBits::single(1));

        let raw = vec![
            RawExtRef { bytenr: 1000, sectors: 30 * MIB_SEC, inode_idx: hl, family: 0, local_lo: s01.lo, local_hi: 0 },
            RawExtRef { bytenr: 2000, sectors: 7 * MIB_SEC, inode_idx: f1_s3, family: 1, local_lo: LocalBits::single(0).lo, local_hi: 0 },
            RawExtRef { bytenr: 3000, sectors: 11 * MIB_SEC, inode_idx: f1_s4, family: 1, local_lo: LocalBits::single(1).lo, local_hi: 0 },
        ];
        let mut families = vec![f0, f1];
        let extents = ExtentTable::build_parallel(vec![raw], &mut families).unwrap();

        let mut idx = BtrfsIndex {
            proxy_socket: PathBuf::from("/dev/null"),
            health: Default::default(),
            subvols: vec![
                Some(mk_sv(0, 300, 0, "/home", true, "home", Some(1))),
                Some(mk_sv(1, 301, 0, "/home", true, "home", Some(2))),
                Some(mk_sv(2, 257, 0, "/home", false, "home", None)),
                Some(mk_sv(3, 400, 1, "/home_old", true, "home", Some(3))),
                Some(mk_sv(4, 401, 1, "/home_old", true, "home", Some(4))),
            ],
            root_id_to_slot: FxHashMap::default(),
            families,
            extents,
            build_stats: Default::default(),
            pending_sync: Default::default(),
        };
        idx.recompute_role_masks();

        // Ghost hardlinked under /home/ghostA AND /home/ghostB: neither single dir can claim 30 MiB reclaim!
        let ghosts = idx.ghosts(Some("home"), 10);
        let g_a = ghosts.iter().find(|g| g.path == "/home/ghostA").unwrap();
        let g_b = ghosts.iter().find(|g| g.path == "/home/ghostB").unwrap();
        assert_eq!(g_a.total_ghost_bytes, 30 * MIB);
        assert_eq!(g_a.reclaim_bytes, 0);
        assert_eq!(g_b.total_ghost_bytes, 30 * MIB);
        assert_eq!(g_b.reclaim_bytes, 0);

        // Selecting snap #2 (f0 local 1) and snap #3 (f1 local 0) must ONLY reclaim f1's 7 MiB,
        // NOT f1's unselected snap #4 (f1 local 1 = 11 MiB)!
        let wi = idx.what_if_snapshots("home", &[2, 3]);
        assert_eq!(wi.total_reclaimed_bytes, 7 * MIB);
        assert_eq!(wi.individual_exclusive_sum, 7 * MIB);

        // Multi-family snapshots_cliff must include all 4 snapshots across both families!
        let cliff = idx.snapshots_cliff("home");
        assert_eq!(cliff.len(), 4);
        assert_eq!(cliff[3].cumulative_pruned_bytes, (30 + 7 + 11) * MIB);
    }

    #[test]
    fn cancellable_queries_abort_when_generation_advances() {
        let idx = make_test_index();
        let epoch = Arc::new(AtomicU64::new(1));
        let token = CancelToken::new(epoch.clone(), 1);
        assert!(idx.explore_cancellable(Some("/home/dirA"), &token).is_ok());
        assert!(idx.inspect_cancellable("/home/dirA/reflink_a", &token).is_ok());

        // Advance generation -> token is now cancelled.
        epoch.fetch_add(1, Ordering::Release);
        assert_eq!(
            idx.explore_cancellable(Some("/home/dirA"), &token).unwrap_err(),
            QueryError::Cancelled
        );
        assert_eq!(
            idx.inspect_cancellable("/home/dirA/reflink_a", &token).unwrap_err(),
            QueryError::Cancelled
        );
        assert_eq!(idx.summary_cancellable(&token).unwrap_err(), QueryError::Cancelled);
        assert_eq!(
            idx.ghosts_cancellable(None, 10, &token).unwrap_err(),
            QueryError::Cancelled
        );
        assert_eq!(
            idx.snapshots_cliff_cancellable("home", &token).unwrap_err(),
            QueryError::Cancelled
        );
        assert_eq!(
            idx.what_if_snapshots_cancellable("home", &[1], &token).unwrap_err(),
            QueryError::Cancelled
        );
    }

    #[test]
    fn inspect_merges_historical_parent_snapshot_ghosts_for_converted_nested_subvol() {
        const MIB_SEC: u32 = (1024 * 1024u64 >> 12) as u32;
        const MIB: u64 = 1024 * 1024;
        // Parent family `/` has live (local 0) + snap #1 (local 1).
        // In snap #1, `/var/cache` was a regular directory containing a 20 MiB ghost file.
        // In live `/`, `/var/cache` was converted into a nested unsnapshotted subvolume (fam 1)
        // containing a 10 MiB live file (plus a 5 MiB file reflink-shared with snap #1).
        let mut parent_fam = FamilyTree::new_empty(0, "/".to_string());
        parent_fam.live_slots = vec![0];
        parent_fam.snapshot_slots = vec![1];
        parent_fam.register_local_slot(0).unwrap();
        parent_fam.register_local_slot(1).unwrap();
        parent_fam.recompute_local_masks();
        let live_only = LocalBits::single(0);
        let snap_only = LocalBits::single(1);
        let both = live_only.or(snap_only);

        let root_idx = parent_fam.get_or_insert_inode_live(256, true, both);
        parent_fam.root_idx = root_idx;
        let var_idx = parent_fam.get_or_insert_inode_live(300, true, both);
        let old_cache_dir = parent_fam.get_or_insert_inode_live(301, true, snap_only);
        let old_ghost_file = parent_fam.get_or_insert_inode_live(302, false, snap_only);
        let shared_old_file = parent_fam.get_or_insert_inode_live(303, false, snap_only);
        let nested_target = parent_fam.intern_nested_root(900);

        add_edge(&mut parent_fam, root_idx, "var", var_idx, both);
        add_edge(&mut parent_fam, var_idx, "cache", old_cache_dir, snap_only);
        add_edge(&mut parent_fam, var_idx, "cache", nested_target, live_only);
        add_edge(&mut parent_fam, old_cache_dir, "ghost.bin", old_ghost_file, snap_only);
        add_edge(&mut parent_fam, old_cache_dir, "shared.bin", shared_old_file, snap_only);

        let mut nested_fam = FamilyTree::new_empty(1, "/var/cache".to_string());
        nested_fam.live_slots = vec![2];
        nested_fam.register_local_slot(2).unwrap();
        nested_fam.recompute_local_masks();
        let n_live = LocalBits::single(0);
        let n_root = nested_fam.get_or_insert_inode_live(256, true, n_live);
        nested_fam.root_idx = n_root;
        let n_live_file = nested_fam.get_or_insert_inode_live(257, false, n_live);
        let n_shared_file = nested_fam.get_or_insert_inode_live(258, false, n_live);
        add_edge(&mut nested_fam, n_root, "live.bin", n_live_file, n_live);
        add_edge(&mut nested_fam, n_root, "shared.bin", n_shared_file, n_live);

        let raw = vec![
            // 20 MiB ghost only in parent snap #1
            RawExtRef {
                bytenr: 1000,
                sectors: 20 * MIB_SEC,
                inode_idx: old_ghost_file,
                family: 0,
                local_lo: snap_only.lo,
                local_hi: 0,
            },
            // 10 MiB unsnapshotted live only in nested subvol
            RawExtRef {
                bytenr: 2000,
                sectors: 10 * MIB_SEC,
                inode_idx: n_live_file,
                family: 1,
                local_lo: n_live.lo,
                local_hi: 0,
            },
            // 5 MiB reflink-shared between nested live and parent snap #1
            RawExtRef {
                bytenr: 3000,
                sectors: 5 * MIB_SEC,
                inode_idx: shared_old_file,
                family: 0,
                local_lo: snap_only.lo,
                local_hi: 0,
            },
            RawExtRef {
                bytenr: 3000,
                sectors: 5 * MIB_SEC,
                inode_idx: n_shared_file,
                family: 1,
                local_lo: n_live.lo,
                local_hi: 0,
            },
        ];

        let mut families = vec![parent_fam, nested_fam];
        let extents = ExtentTable::build_parallel(vec![raw], &mut families).unwrap();

        let mut root_id_to_slot = FxHashMap::default();
        root_id_to_slot.insert(256, 0);
        root_id_to_slot.insert(500, 1);
        root_id_to_slot.insert(900, 2);

        let mut sub_nested = mk_sv(2, 900, 1, "/var/cache", false, "cache", None);
        sub_nested.parent_root_id = Some(256);

        let mut idx = BtrfsIndex {
            proxy_socket: PathBuf::from("/dev/null"),
            health: Default::default(),
            subvols: vec![
                Some(mk_sv(0, 256, 0, "/", false, "root", None)),
                Some(mk_sv(1, 500, 0, "/.snapshots/1/snapshot", true, "root", Some(1))),
                Some(sub_nested),
            ],
            root_id_to_slot,
            families,
            extents,
            build_stats: Default::default(),
            pending_sync: Default::default(),
        };
        idx.recompute_role_masks();

        // Explore `/var` must agree with Inspect `/var/cache` on totals, ghosts, and snapshot count.
        let exp = idx.explore(Some("/var")).unwrap();
        let row = exp.rows.iter().find(|r| r.name == "cache").unwrap();
        assert!(!row.is_ghost);
        assert!(row.is_unsnapshotted_subvol);
        assert_eq!(row.snapshot_count, 1);
        assert_eq!(row.space.total_bytes, 35 * MIB);
        assert_eq!(row.space.ghost_bytes, 20 * MIB);
        assert_eq!(row.space.unsnapshotted_bytes, 10 * MIB);

        let ins = idx.inspect("/var/cache").unwrap();
        assert!(!ins.is_ghost);
        assert!(ins.is_unsnapshotted_subvol);
        assert_eq!(ins.snapshot_count, 1);
        assert_eq!(ins.space.total_bytes, 35 * MIB);
        assert_eq!(ins.space.ghost_bytes, 20 * MIB);
        assert_eq!(ins.space.unsnapshotted_bytes, 10 * MIB);
        assert_eq!(ins.lifespan.len(), 1);
        assert_eq!(ins.lifespan[0].ghost_only_bytes, 20 * MIB);
        assert_eq!(ins.lifespan[0].shared_with_live_bytes, 5 * MIB);
    }
}
