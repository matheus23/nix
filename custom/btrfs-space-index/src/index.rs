//! In-memory CoW-aware exact Btrfs space index.
//!
//! Uses a streaming pipelined `BTRFS_IOC_TREE_SEARCH_V2` scan (`min_transid` chain diffing,
//! 2-sided CoW diff for pre-modified snapshots, and `tail_mask` birth/death intervals) into
//! compact flat CSR arenas (`family.rs`, `builder.rs`) and a 32-way parallel quantile-partitioned
//! global `ExtentTable` (`extents.rs`).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use crate::bitset::LocalBits;
use crate::btrfs_sys::{
    self, BTRFS_FIRST_FREE_OBJECTID, BTRFS_FS_TREE_OBJECTID, BTRFS_LAST_FREE_OBJECTID,
    BTRFS_ROOT_BACKREF_KEY, BTRFS_ROOT_ITEM_KEY, BTRFS_ROOT_SUBVOL_RDONLY,
    BTRFS_ROOT_TREE_OBJECTID, FsHealth, ParsedRootBackref, ParsedRootItem,
};
use crate::builder::{FamilyBuilder, build_single_slot_family_fast};
use crate::extents::{CompactExtRef, ExtentTable, RawExtRef};
use crate::family::{ExtraDirEdge, FamilyTree, INVALID_IDX, NESTED_SUBVOL_BIT};
use crate::fxhash::{FxHashMap, FxHashSet};
use crate::parallel_scan::{
    FetchedDelta, ScanJob, ScanOutput, ShardData, default_workers, fetch_delta_with_reloc_check,
    make_delta_shard_jobs, make_full_shard_jobs_with_max, make_two_sided_diff_jobs,
    run_scan_jobs_streaming,
};
use crate::proxy_client::ProxyClient;

#[cfg(test)]
mod model_tests;

pub const ROOT_DIR_INUM: u64 = 256;
const NIL_UUID: [u8; 16] = [0; 16];
/// Reserve `u16::MAX` as sentinel in `DenseScratch`.
const MAX_FAMILIES: usize = u16::MAX as usize;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct SnapperMeta {
    pub config: String,
    pub num: u64,
    pub date: String,
    pub cleanup: String,
    pub description: String,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct SubvolInfo {
    pub slot: usize,
    pub root_id: u64,
    pub parent_root_id: Option<u64>,
    pub family_id: u16,
    pub toprel: String,
    pub mount_path: Option<String>,
    pub uuid: [u8; 16],
    pub parent_uuid: [u8; 16],
    pub received_uuid: [u8; 16],
    pub is_readonly: bool,
    pub is_snapshot: bool,
    pub generation: u64,
    pub ctransid: u64,
    pub otransid: u64,
    pub otime_sec: u64,
    pub indexed_gen: u64,
    pub snapper: Option<SnapperMeta>,
}

impl SubvolInfo {
    /// True if this snapshot was never edited after creation (safe as a CoW diff base).
    pub fn is_unmodified_snapshot(&self) -> bool {
        self.is_snapshot && self.ctransid <= self.otransid && self.generation <= self.otransid + 1
    }

    pub fn display_name(&self) -> String {
        if let Some(m) = &self.mount_path {
            return m.clone();
        }
        if self.toprel.is_empty() {
            format!("<toplevel:{}>", self.root_id)
        } else {
            format!("/{}", self.toprel)
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct BuildStats {
    pub total_duration: Duration,
    pub discovery_duration: Duration,
    pub io_duration: Duration,
    pub apply_duration: Duration,
    pub global_index_duration: Duration,
    pub full_scans: usize,
    pub full_shards: usize,
    pub delta_scans: usize,
    pub deleted_pending_subvols: usize,
    pub dirty_dirs_reconciled: usize,
    pub dirty_files_reconciled: usize,
    pub inline_bytes_total: u64,
}

#[derive(Clone, Debug, Default)]
pub struct SyncStats {
    pub duration: Duration,
    pub subvols_unchanged: usize,
    pub subvols_updated: usize,
    pub subvols_added: usize,
    pub subvols_removed: usize,
    pub dirty_dirs: usize,
    pub dirty_files: usize,
    pub changed_families: Vec<u16>,
}

pub struct BtrfsIndex {
    pub proxy_socket: PathBuf,
    pub health: FsHealth,
    pub subvols: Vec<Option<SubvolInfo>>,
    pub root_id_to_slot: FxHashMap<u64, usize>,
    pub families: Vec<FamilyTree>,
    pub extents: ExtentTable,
    pub build_stats: BuildStats,
    pub(crate) pending_sync: SyncStats,
}

struct DeltaPlanStep {
    global_slot: usize,
    local_slot: u8,
    mutate_mask: LocalBits,
    inherit_from_local: Option<u8>,
    /// If `Some(s_tree_id)`, apply via 2-sided CoW diff (with BFS for deleted-in-base subtrees).
    two_sided_tree_id: Option<u64>,
    expected_shards: usize,
}

struct FamilyPlan {
    /// True if this family has exactly 1 subvol (unsnapshotted) -> zero-hashmap CSR path.
    is_single_slot: bool,
    /// Full scans in order: `(global_slot, local_mask, expected_shards)`.
    full_scans: Vec<(usize, LocalBits, usize)>,
    /// Delta / 2-sided diff scans in order.
    delta_scans: Vec<DeltaPlanStep>,
}

enum FamilyStepMsg {
    FullScan(usize, Vec<ShardData>),
    Delta(usize, Vec<FetchedDelta>),
}

struct FamilyApplyOut {
    raw_exts: Vec<RawExtRef>,
    dirty_dirs: usize,
    dirty_files: usize,
    inline_bytes: u64,
    indexed_gens: Vec<(usize, u64)>,
}

/// Choose the primary source lineage UUID for CoW chaining within a family:
/// prefers the single writable root's UUID if unique, otherwise the `parent_uuid` shared
/// by the most unmodified snapshots. Only roots/snapshots proven to share this source
/// history are delta-chained together; divergent branches fall back safely to full scans.
fn select_primary_lineage_uuid(fam: &FamilyTree, subvols: &[Option<SubvolInfo>]) -> Option<[u8; 16]> {
    if fam.live_slots.len() == 1 {
        let u = subvols[fam.live_slots[0]].as_ref().unwrap().uuid;
        if u != NIL_UUID {
            return Some(u);
        }
    }
    let mut counts: FxHashMap<[u8; 16], usize> = FxHashMap::default();
    for &s in &fam.snapshot_slots {
        let sv = subvols[s].as_ref().unwrap();
        if sv.is_unmodified_snapshot() && sv.parent_uuid != NIL_UUID {
            *counts.entry(sv.parent_uuid).or_insert(0) += 1;
        }
    }
    counts
        .into_iter()
        .max_by_key(|&(_, c)| c)
        .map(|(u, _)| u)
}

impl BtrfsIndex {
    /// Build the complete in-memory CoW-aware exact Btrfs index via `btrfs-ro-proxyd`.
    /// Uses a streaming pipelined I/O + per-family apply architecture so `apply_ram` overlaps
    /// directly with `parallel_io` and completed shards are dropped immediately.
    pub fn build(proxy_socket: &Path, verbose: bool) -> io::Result<Self> {
        let t_total = Instant::now();
        let mut client = ProxyClient::connect(proxy_socket)?;
        let health = client.health()?;

        let t_disc = Instant::now();
        let (discovered, deleted_pending) = discover_subvols(&mut client, &health.fsid)?;
        let (mut subvols, root_id_to_slot, mut families) = group_into_families(discovered)?;
        let discovery_duration = t_disc.elapsed();

        // Plan all jobs per family (ordered so each family's full scans precede its deltas).
        let mut plans: Vec<FamilyPlan> = Vec::with_capacity(families.len());
        let mut per_fam_jobs: Vec<Vec<ScanJob>> = Vec::with_capacity(families.len());
        let mut total_full_scans = 0usize;
        let mut total_full_shards = 0usize;
        let mut total_delta_scans = 0usize;

        for (fam_idx, fam) in families.iter().enumerate() {
            let lineage_uuid = select_primary_lineage_uuid(fam, &subvols);
            let mut chain: Vec<usize> = Vec::new();
            let mut divergent_fulls: Vec<usize> = Vec::new();

            // Put ALL same-lineage snapshots (both unmodified and post-creation scrubbed!) into
            // one chronological chain ordered by `otransid`. Adjacent scrubbed steps use a fast
            // 2-sided CoW diff (`min_transid = prev.otransid + 1`) instead of re-scanning weeks
            // of live history against a distant unmodified base.
            for &s in &fam.snapshot_slots {
                let sv = subvols[s].as_ref().unwrap();
                let same_lineage =
                    lineage_uuid.is_some_and(|u| sv.parent_uuid == u && u != NIL_UUID);
                if same_lineage {
                    chain.push(s);
                } else {
                    divergent_fulls.push(s);
                }
            }
            for &live in &fam.live_slots {
                let sv = subvols[live].as_ref().unwrap();
                if chain.is_empty()
                    || lineage_uuid.is_some_and(|u| sv.uuid == u && u != NIL_UUID)
                {
                    if chain.last().is_none_or(|&prev| subvols[prev].as_ref().unwrap().is_snapshot)
                    {
                        chain.push(live);
                    } else {
                        divergent_fulls.push(live);
                    }
                } else {
                    divergent_fulls.push(live);
                }
            }

            let is_single_slot = fam.snapshot_slots.is_empty()
                && fam.live_slots.len() == 1
                && fam.local_to_global.len() == 1
                && chain.len() == 1
                && divergent_fulls.is_empty();
            let mut plan = FamilyPlan {
                is_single_slot,
                full_scans: Vec::new(),
                delta_scans: Vec::new(),
            };
            let mut fjobs: Vec<ScanJob> = Vec::new();

            let probe_tree_id = fam
                .live_slots
                .first()
                .copied()
                .or_else(|| fam.snapshot_slots.last().copied())
                .map(|s| subvols[s].as_ref().unwrap().root_id);
            let fam_max_obj = match probe_tree_id {
                Some(tid) => client.probe_max_objectid(tid)?,
                None => BTRFS_FIRST_FREE_OBJECTID,
            };

            if !chain.is_empty() {
                let mut tail_masks = vec![LocalBits::EMPTY; chain.len()];
                let mut acc = LocalBits::EMPTY;
                for i in (0..chain.len()).rev() {
                    acc.set(fam.local_slot_of(chain[i]).unwrap());
                    tail_masks[i] = acc;
                }

                let base_slot = chain[0];
                let base_sv = subvols[base_slot].as_ref().unwrap();
                let base_max_obj = if is_single_slot {
                    fam_max_obj
                } else {
                    client.probe_max_objectid(base_sv.root_id)?
                };
                let scan_id = plan.full_scans.len();
                let shards = make_full_shard_jobs_with_max(
                    (fam_idx, scan_id),
                    base_sv.root_id,
                    base_max_obj,
                );
                let n_sh = shards.len();
                plan.full_scans.push((base_slot, tail_masks[0], n_sh));
                total_full_shards += n_sh;
                fjobs.extend(shards);
                total_full_scans += 1;

                let mut prev_sv = base_sv;
                let mut prev_max_obj = base_max_obj;
                for i in 1..chain.len() {
                    let slot = chain[i];
                    let sv = subvols[slot].as_ref().unwrap();
                    let local = fam.local_slot_of(slot).unwrap();
                    let delta_idx = plan.delta_scans.len();

                    // Birth-to-birth transid gap controls sharding (only the ~hourly delta,
                    // even if `sv` or `prev_sv` had a later scrub bump its `generation`).
                    let birth_end = if sv.is_snapshot {
                        sv.otransid
                    } else {
                        sv.generation
                    };
                    let gap = birth_end.saturating_sub(prev_sv.otransid);
                    let min_transid = if sv.is_snapshot && sv.otransid <= prev_sv.otransid {
                        prev_sv.otransid
                    } else {
                        prev_sv.otransid + 1
                    };
                    let delta_max_obj = if gap >= 1_000 || !prev_sv.is_unmodified_snapshot() {
                        client.probe_max_objectid(sv.root_id)?
                    } else {
                        fam_max_obj
                    };

                    if prev_sv.is_unmodified_snapshot() {
                        let djobs = make_delta_shard_jobs(
                            (fam_idx, delta_idx),
                            sv.root_id,
                            min_transid,
                            gap,
                            prev_max_obj,
                            delta_max_obj,
                        );
                        plan.delta_scans.push(DeltaPlanStep {
                            global_slot: slot,
                            local_slot: local,
                            mutate_mask: tail_masks[i],
                            inherit_from_local: None,
                            two_sided_tree_id: None,
                            expected_shards: djobs.len(),
                        });
                        fjobs.extend(djobs);
                    } else {
                        // `prev_sv` was modified (e.g. scrubbed) after its `otransid`: run an
                        // adjacent 2-sided CoW diff between `sv` and `prev_sv` from
                        // `min_transid = prev_sv.otransid + 1` so both scrub edits in `prev_sv`
                        // and forward changes in `sv` are reconciled exactly across `tail_masks[i]`.
                        let djobs = make_two_sided_diff_jobs(
                            (fam_idx, delta_idx),
                            sv.root_id,
                            prev_sv.root_id,
                            min_transid,
                            gap,
                            delta_max_obj,
                        );
                        plan.delta_scans.push(DeltaPlanStep {
                            global_slot: slot,
                            local_slot: local,
                            mutate_mask: tail_masks[i],
                            inherit_from_local: None,
                            two_sided_tree_id: Some(sv.root_id),
                            expected_shards: djobs.len(),
                        });
                        fjobs.extend(djobs);
                    }
                    total_delta_scans += 1;
                    prev_sv = sv;
                    if gap >= 1_000 {
                        prev_max_obj = delta_max_obj;
                    }
                }
            }

            // Full-scan any divergent branches or additional writable clones safely.
            for s in divergent_fulls {
                let sv = subvols[s].as_ref().unwrap();
                let local = fam.local_slot_of(s).unwrap();
                let scan_id = plan.full_scans.len();
                let s_max = client.probe_max_objectid(sv.root_id)?;
                let shards = make_full_shard_jobs_with_max((fam_idx, scan_id), sv.root_id, s_max);
                let n_sh = shards.len();
                plan.full_scans.push((s, LocalBits::single(local), n_sh));
                total_full_shards += n_sh;
                fjobs.extend(shards);
                total_full_scans += 1;
            }

            plans.push(plan);
            per_fam_jobs.push(fjobs);
        }

        // Order jobs for maximum I/O + apply overlap & minimal apply tail:
        //   1. Multi-slot families with the heaviest delta chains (`/home`, then `/`)
        //   2. Single-slot families (`/nix/store` builds immediately as soon as its shards finish)
        let mut fam_order: Vec<usize> = (0..families.len()).collect();
        fam_order.sort_by_key(|&fi| {
            let p = &plans[fi];
            let is_home = if families[fi].name == "/home" { 0u8 } else { 1u8 };
            (if p.is_single_slot { 1u8 } else { 0u8 }, is_home, fi)
        });
        let mut all_jobs: Vec<ScanJob> = Vec::new();
        for fi in fam_order {
            all_jobs.extend(std::mem::take(&mut per_fam_jobs[fi]));
        }

        let workers = default_workers();
        let (io_tx, io_rx) = mpsc::channel::<ScanOutput>();

        let mut io_duration = Duration::ZERO;
        let mut apply_tail_duration = Duration::ZERO;
        let subvols_ref = &subvols;
        let plans_ref = &plans;

        // Run I/O worker pool, shard-barrier dispatcher, and per-family streaming apply threads
        // concurrently inside one scoped block.
        let (io_res, fam_results): (io::Result<()>, Vec<io::Result<FamilyApplyOut>>) =
            thread::scope(|scope| {
                let mut fam_txs: Vec<Option<mpsc::Sender<FamilyStepMsg>>> =
                    (0..families.len()).map(|_| None).collect();
                let mut apply_handles = Vec::new();
                for (fam_idx, fam) in families.iter_mut().enumerate() {
                    let plan = &plans_ref[fam_idx];
                    if plan.full_scans.is_empty() && plan.delta_scans.is_empty() {
                        continue;
                    }
                    let (ftx, frx) = mpsc::channel::<FamilyStepMsg>();
                    fam_txs[fam_idx] = Some(ftx);
                    if plan.is_single_slot {
                        let slot = plan.full_scans[0].0;
                        let generation = subvols_ref[slot].as_ref().unwrap().generation;
                        apply_handles.push(scope.spawn(move || -> io::Result<FamilyApplyOut> {
                            // Build immediately on receipt instead of waiting for all other
                            // families' I/O to finish, freeing the shard buffers right away!
                            let mut shards = Vec::new();
                            if let Ok(FamilyStepMsg::FullScan(_, s)) = frx.recv() {
                                shards = s;
                            }
                            let t_f = Instant::now();
                            let (raw_exts, inline_bytes) =
                                build_single_slot_family_fast(fam, shards);
                            if verbose {
                                eprintln!(
                                    "  apply1 {:<28} (  1 subvol,  {:>7} inodes): {:>6.1}ms",
                                    fam.name,
                                    fam.num_inodes(),
                                    t_f.elapsed().as_secs_f64() * 1000.0,
                                );
                            }
                            Ok(FamilyApplyOut {
                                raw_exts,
                                dirty_dirs: 0,
                                dirty_files: 0,
                                inline_bytes,
                                indexed_gens: vec![(slot, generation)],
                            })
                        }));
                    } else {
                        apply_handles.push(scope.spawn(move || {
                            apply_multi_slot_streaming(
                                proxy_socket,
                                fam,
                                plan,
                                frx,
                                subvols_ref,
                                verbose,
                            )
                        }));
                    }
                }

                let jobs_ref = &all_jobs;
                let io_handle = scope.spawn(move || {
                    let t_io = Instant::now();
                    let res = run_scan_jobs_streaming(proxy_socket, jobs_ref, workers, io_tx);
                    (res, t_io.elapsed())
                });

                let mut full_bufs: Vec<Vec<Vec<ShardData>>> = plans_ref
                    .iter()
                    .map(|p| (0..p.full_scans.len()).map(|_| Vec::new()).collect())
                    .collect();
                let mut delta_bufs: Vec<Vec<Vec<FetchedDelta>>> = plans_ref
                    .iter()
                    .map(|p| (0..p.delta_scans.len()).map(|_| Vec::new()).collect())
                    .collect();
                let mut job_timings: Vec<(f64, &'static str, u64, usize, usize, usize)> =
                    Vec::new();

                while let Ok(out) = io_rx.recv() {
                    match out {
                        ScanOutput::FullShard {
                            key: (fi, sid),
                            tree_id,
                            elapsed_ms,
                            data,
                        } => {
                            if verbose {
                                job_timings.push((
                                    elapsed_ms,
                                    "shard",
                                    tree_id,
                                    data.inodes.len(),
                                    0,
                                    0,
                                ));
                            }
                            let buf = &mut full_bufs[fi][sid];
                            buf.push(data);
                            if buf.len() == plans_ref[fi].full_scans[sid].2 {
                                let ready = std::mem::take(buf);
                                if let Some(tx) = &fam_txs[fi] {
                                    let _ = tx.send(FamilyStepMsg::FullScan(sid, ready));
                                }
                            }
                        }
                        ScanOutput::DeltaShard {
                            key: (fi, did),
                            tree_id,
                            elapsed_ms,
                            delta,
                        } => {
                            if verbose {
                                job_timings.push((
                                    elapsed_ms,
                                    "delta",
                                    tree_id,
                                    delta.dirty_file_spans.len(),
                                    delta.dir_fallbacks,
                                    delta.file_fallbacks,
                                ));
                            }
                            let buf = &mut delta_bufs[fi][did];
                            buf.push(delta);
                            if buf.len() == plans_ref[fi].delta_scans[did].expected_shards {
                                let ready = std::mem::take(buf);
                                if let Some(tx) = &fam_txs[fi] {
                                    let _ = tx.send(FamilyStepMsg::Delta(did, ready));
                                }
                            }
                        }
                    }
                }
                drop(fam_txs);
                let (io_r, io_dt) = io_handle.join().unwrap();
                io_duration = io_dt;

                let t_tail = Instant::now();
                let outs: Vec<io::Result<FamilyApplyOut>> = apply_handles
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .collect();
                apply_tail_duration = t_tail.elapsed();

                if verbose {
                    job_timings.sort_by(|a, b| b.0.total_cmp(&a.0));
                    eprintln!(
                        "streaming I/O ({workers} workers, {} jobs): {:.2}s (apply tail {:.2}s) — slowest:",
                        job_timings.len(),
                        io_dt.as_secs_f64(),
                        apply_tail_duration.as_secs_f64(),
                    );
                    for (ms, kind, tid, n, dfb, ffb) in job_timings.iter().take(8) {
                        if *kind == "delta" {
                            eprintln!(
                                "  {:>7.1}ms  {:<5} root={:<5} files={:<6} fb=({},{})",
                                ms, kind, tid, n, dfb, ffb
                            );
                        } else {
                            eprintln!("  {:>7.1}ms  {:<5} root={:<5} items={}", ms, kind, tid, n);
                        }
                    }
                }

                (io_r, outs)
            });
        io_res?;
        let fam_outs: Vec<FamilyApplyOut> =
            fam_results.into_iter().collect::<io::Result<Vec<_>>>()?;

        let mut build_stats = BuildStats {
            discovery_duration,
            io_duration,
            apply_duration: apply_tail_duration,
            full_scans: total_full_scans,
            full_shards: total_full_shards,
            delta_scans: total_delta_scans,
            deleted_pending_subvols: deleted_pending,
            ..Default::default()
        };
        let mut all_raw_exts: Vec<Vec<RawExtRef>> = Vec::with_capacity(fam_outs.len());
        for out in fam_outs {
            build_stats.dirty_dirs_reconciled += out.dirty_dirs;
            build_stats.dirty_files_reconciled += out.dirty_files;
            build_stats.inline_bytes_total += out.inline_bytes;
            for (slot, generation) in out.indexed_gens {
                if let Some(sv) = &mut subvols[slot] {
                    sv.indexed_gen = generation;
                }
            }
            if !out.raw_exts.is_empty() {
                all_raw_exts.push(out.raw_exts);
            }
        }

        // Stage 3: 32-way parallel quantile-partitioned global ExtentTable + reverse CSR.
        let t_glob = Instant::now();
        let extents = ExtentTable::build_parallel(all_raw_exts, &mut families)?;
        build_stats.global_index_duration = t_glob.elapsed();
        build_stats.total_duration = t_total.elapsed();

        let mut idx = Self {
            proxy_socket: proxy_socket.to_path_buf(),
            health,
            subvols,
            root_id_to_slot,
            families,
            extents,
            build_stats,
            pending_sync: SyncStats::default(),
        };
        idx.recompute_role_masks();
        trim_glibc_heap();
        Ok(idx)
    }

    /// Incrementally catch up the in-memory index to the current Btrfs filesystem state
    /// using `min_transid = indexed_gen + 1` on modified subvolumes and lineage-verified
    /// CoW diffing on newly created snapshots. Each completed subvolume remains
    /// indexed if a later scan fails. The next successful sync reports those
    /// unreported changes along with any new ones.
    pub fn sync(&mut self, verbose: bool) -> io::Result<SyncStats> {
        let t0 = Instant::now();
        let mut client = ProxyClient::connect(&self.proxy_socket)?;
        let new_health = client.health()?;
        if new_health.fsid != self.health.fsid {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "proxy filesystem UUID changed; rebuild index instead of syncing",
            ));
        }

        let (discovered, _deleted_pending) = discover_subvols(&mut client, &new_health.fsid)?;
        let mut stats = self.sync_discovered(
            discovered, new_health, verbose, |fam, extents, root, local, mask, transid| {
                apply_delta_live(&mut client, fam, extents, root, local, mask, transid)
            },
        )?;
        stats.duration = t0.elapsed();
        Ok(stats)
    }

    fn sync_discovered(
        &mut self,
        discovered: Vec<DiscoveredSubvol>,
        new_health: FsHealth,
        verbose: bool,
        apply_delta: impl FnMut(&mut FamilyTree, &mut ExtentTable, u64, u8, LocalBits, u64)
            -> io::Result<DeltaOutcome>,
    ) -> io::Result<SyncStats> {
        let mut stats = std::mem::take(&mut self.pending_sync);
        stats.subvols_unchanged = 0;
        let result = self.apply_sync(discovered, &mut stats, verbose, apply_delta);
        self.recompute_role_masks();
        stats.changed_families.sort_unstable();
        stats.changed_families.dedup();
        if let Err(error) = result {
            self.pending_sync = stats;
            return Err(error);
        }
        self.health = new_health;
        Ok(stats)
    }

    fn apply_sync(
        &mut self,
        discovered: Vec<DiscoveredSubvol>,
        stats: &mut SyncStats,
        verbose: bool,
        mut apply_delta: impl FnMut(&mut FamilyTree, &mut ExtentTable, u64, u8, LocalBits, u64)
            -> io::Result<DeltaOutcome>,
    ) -> io::Result<()> {
        let current_by_root: FxHashMap<u64, DiscoveredSubvol> =
            discovered.into_iter().map(|d| (d.root_id, d)).collect();

        // Preflight local-slot capacity before mutating any state.
        let mut freed_per_fam: FxHashMap<usize, usize> = FxHashMap::default();
        for (&root_id, &slot) in &self.root_id_to_slot {
            if !current_by_root.contains_key(&root_id)
                && let Some(sv) = &self.subvols[slot]
            {
                *freed_per_fam.entry(sv.family_id as usize).or_insert(0) += 1;
            }
        }
        let mut needed_per_fam: FxHashMap<usize, usize> = FxHashMap::default();
        for (root_id, cur) in &current_by_root {
            if !self.root_id_to_slot.contains_key(root_id)
                && let Some(fid) = self.find_existing_family(cur)
            {
                *needed_per_fam.entry(fid).or_insert(0) += 1;
            }
        }
        for (fid, need) in needed_per_fam {
            let avail =
                self.families[fid].available_local_slots() + freed_per_fam.get(&fid).copied().unwrap_or(0);
            if need > avail {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "sync would exceed 128-subvolume cap for family '{}' (need {need}, available {avail})",
                        self.families[fid].name
                    ),
                ));
            }
        }

        // 1. Handle removed subvolumes (freeing their family-local slots for recycling).
        let existing_roots: Vec<(u64, usize)> =
            self.root_id_to_slot.iter().map(|(&r, &s)| (r, s)).collect();
        for (root_id, slot) in existing_roots {
            if !current_by_root.contains_key(&root_id) {
                if let Some(sv) = &self.subvols[slot] {
                    stats.changed_families.push(sv.family_id);
                }
                self.remove_slot(slot);
                stats.subvols_removed += 1;
            }
        }

        // 2. Handle existing subvolumes (refresh metadata on all; delta-scan modified ones).
        let mut new_roots: Vec<DiscoveredSubvol> = Vec::new();
        for (root_id, cur) in current_by_root {
            if let Some(&slot) = self.root_id_to_slot.get(&root_id) {
                let sv = self.subvols[slot].as_mut().unwrap();
                let prev_gen = sv.indexed_gen;
                let fam_id = sv.family_id;
                let metadata_changed = sv.parent_root_id != cur.parent_root_id
                    || sv.toprel != cur.toprel
                    || sv.mount_path != cur.mount_path
                    || sv.is_readonly != cur.is_readonly
                    || sv.is_snapshot != cur.is_snapshot
                    || sv.snapper != cur.snapper;

                if cur.generation == prev_gen && cur.ctransid == sv.ctransid {
                    stats.subvols_unchanged += 1;
                    if metadata_changed {
                        stats.changed_families.push(fam_id);
                    }
                } else {
                    let t_sv = Instant::now();
                    let fam = &mut self.families[fam_id as usize];
                    let local = fam.local_slot_of(slot).ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("missing local slot for subvol root={root_id}"),
                        )
                    })?;
                    let d_out = apply_delta(
                        fam, &mut self.extents, root_id, local, LocalBits::single(local),
                        prev_gen + 1,
                    )?;
                    sv.generation = cur.generation;
                    sv.ctransid = cur.ctransid;
                    sv.indexed_gen = cur.generation;
                    stats.subvols_updated += 1;
                    stats.dirty_dirs += d_out.dirty_dirs;
                    stats.dirty_files += d_out.dirty_files;
                    stats.changed_families.push(fam_id);
                    if verbose {
                        eprintln!(
                            "  sync   root={:<5} gen {} -> {} dirs={:<4}({}fb) files={:<5}({}fb) {:>6.1}ms  {}",
                            root_id, prev_gen, cur.generation, d_out.dirty_dirs, d_out.dir_fallbacks,
                            d_out.dirty_files, d_out.file_fallbacks, t_sv.elapsed().as_secs_f64() * 1000.0,
                            cur.mount_path.as_deref().unwrap_or(&cur.toprel),
                        );
                    }
                }
                sv.parent_root_id = cur.parent_root_id;
                sv.toprel = cur.toprel;
                sv.mount_path = cur.mount_path;
                sv.is_readonly = cur.is_readonly;
                sv.is_snapshot = cur.is_snapshot;
                sv.snapper = cur.snapper;
            } else {
                new_roots.push(cur);
            }
        }

        // 3. Handle newly created subvolumes (e.g. new hourly snapshots).
        new_roots.sort_by_key(|d| (d.otransid, d.root_id));
        for cur in new_roots {
            let num_families = self.families.len();
            let slot = self.alloc_slot();
            let fam_id = self.find_or_create_family(&cur)?;
            let is_snap = cur.is_snapshot;
            let sv = SubvolInfo {
                slot,
                root_id: cur.root_id,
                parent_root_id: cur.parent_root_id,
                family_id: fam_id as u16,
                toprel: cur.toprel,
                mount_path: cur.mount_path,
                uuid: cur.uuid,
                parent_uuid: cur.parent_uuid,
                received_uuid: cur.received_uuid,
                is_readonly: cur.is_readonly,
                is_snapshot: is_snap,
                generation: cur.generation,
                ctransid: cur.ctransid,
                otransid: cur.otransid,
                otime_sec: cur.otime_sec,
                indexed_gen: cur.generation,
                snapper: cur.snapper,
            };

            let new_local = self.families[fam_id].register_local_slot(slot)?;
            // Only inherit from an unmodified snapshot proven to share the same source lineage.
            let best_base = self.families[fam_id]
                .snapshot_slots
                .iter()
                .filter_map(|&s| self.subvols[s].as_ref())
                .filter(|s| {
                    s.is_unmodified_snapshot()
                        && s.otransid <= sv.otransid
                        && sv.parent_uuid != NIL_UUID
                        && (s.parent_uuid == sv.parent_uuid || s.uuid == sv.parent_uuid)
                })
                .max_by_key(|s| s.otransid)
                .map(|s| (s.slot, s.otransid));

            let apply_res = if let Some((base_slot, base_otransid)) = best_base {
                let base_local = self.families[fam_id].local_slot_of(base_slot).unwrap();
                self.families[fam_id].copy_local_slot(base_local, new_local);
                self.extents
                    .copy_local_slot(fam_id as u16, base_local, new_local);
                apply_delta(
                    &mut self.families[fam_id],
                    &mut self.extents,
                    sv.root_id,
                    new_local,
                    LocalBits::single(new_local),
                    base_otransid + 1,
                )
            } else {
                // Brand-new family or divergent lineage: full delta from transid 0.
                apply_delta(
                    &mut self.families[fam_id],
                    &mut self.extents,
                    sv.root_id,
                    new_local,
                    LocalBits::single(new_local),
                    0,
                )
            };

            let d_out = match apply_res {
                Ok(out) => out,
                Err(e) => {
                    self.families[fam_id].clear_local_slot(new_local);
                    self.extents.clear_local_slot(fam_id as u16, new_local);
                    self.families[fam_id].release_local_slot(slot);
                    self.families.truncate(num_families);
                    return Err(e);
                }
            };
            stats.dirty_dirs += d_out.dirty_dirs;
            stats.dirty_files += d_out.dirty_files;

            self.root_id_to_slot.insert(sv.root_id, slot);
            self.subvols[slot] = Some(sv);
            stats.subvols_added += 1;
            stats.changed_families.push(fam_id as u16);
        }

        Ok(())
    }

    fn alloc_slot(&mut self) -> usize {
        if let Some(pos) = self.subvols.iter().position(|s| s.is_none()) {
            return pos;
        }
        let slot = self.subvols.len();
        self.subvols.push(None);
        slot
    }

    fn remove_slot(&mut self, slot: usize) {
        let Some(sv) = self.subvols[slot].take() else {
            return;
        };
        self.root_id_to_slot.remove(&sv.root_id);
        let fam_id = sv.family_id;
        let fam = &mut self.families[fam_id as usize];
        fam.snapshot_slots.retain(|&s| s != slot);
        fam.live_slots.retain(|&s| s != slot);
        if let Some(local) = fam.release_local_slot(slot) {
            fam.clear_local_slot(local);
            self.extents.clear_local_slot(fam_id, local);
        }
        fam.recompute_local_masks();
    }

    fn find_existing_family(&self, cur: &DiscoveredSubvol) -> Option<usize> {
        if cur.parent_uuid != NIL_UUID {
            for sv in self.subvols.iter().flatten() {
                if sv.uuid == cur.parent_uuid || sv.parent_uuid == cur.parent_uuid {
                    return Some(sv.family_id as usize);
                }
            }
        }
        if cur.uuid != NIL_UUID {
            for sv in self.subvols.iter().flatten() {
                if sv.parent_uuid == cur.uuid {
                    return Some(sv.family_id as usize);
                }
            }
        }
        None
    }

    fn find_or_create_family(&mut self, cur: &DiscoveredSubvol) -> io::Result<usize> {
        if let Some(fid) = self.find_existing_family(cur) {
            return Ok(fid);
        }
        if self.families.len() >= MAX_FAMILIES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("exceeded maximum of {MAX_FAMILIES} subvolume families"),
            ));
        }
        let fam_id = self.families.len();
        let name = cur
            .mount_path
            .clone()
            .unwrap_or_else(|| format!("/{}", cur.toprel));
        self.families
            .push(FamilyTree::new_empty(fam_id as u16, name));
        Ok(fam_id)
    }

    /// Re-derive every family's `live_slots`, `snapshot_slots`, `name`, and `LocalBits` masks
    /// from the current `self.subvols` table so role changes and mount renames never go stale.
    pub fn recompute_role_masks(&mut self) {
        for fam in &mut self.families {
            fam.live_slots.clear();
            fam.snapshot_slots.clear();
        }
        for sv in self.subvols.iter().flatten() {
            let fam = &mut self.families[sv.family_id as usize];
            if sv.is_snapshot {
                fam.snapshot_slots.push(sv.slot);
            } else {
                fam.live_slots.push(sv.slot);
            }
        }
        let subvols_ref = &self.subvols;
        for fam in &mut self.families {
            fam.live_slots.sort_by_key(|&s| {
                let info = subvols_ref[s].as_ref().unwrap();
                (info.otransid, info.root_id)
            });
            fam.snapshot_slots.sort_by_key(|&s| {
                let info = subvols_ref[s].as_ref().unwrap();
                (info.otransid, info.root_id)
            });
            if let Some(&live) = fam.live_slots.first() {
                fam.name = subvols_ref[live].as_ref().unwrap().display_name();
            } else if let Some(&snap) = fam.snapshot_slots.first() {
                fam.name = subvols_ref[snap].as_ref().unwrap().display_name();
            }
            fam.recompute_local_masks();
        }
    }

    pub fn active_subvol_count(&self) -> usize {
        self.subvols.iter().filter(|s| s.is_some()).count()
    }

    pub fn total_indexed_data_bytes(&self) -> u64 {
        self.extents
            .sectors
            .iter()
            .map(|&s| (s as u64) << 12)
            .sum()
    }

    pub fn print_memory_breakdown(&self) {
        let mut fam_inums = 0usize;
        let mut fam_parents = 0usize;
        let mut fam_inode_slots = 0usize;
        let mut fam_dir_offs = 0usize;
        let mut fam_edge_tgt = 0usize;
        let mut fam_edge_noff = 0usize;
        let mut fam_names = 0usize;
        let mut fam_edge_slots = 0usize;
        let mut fam_file_offs = 0usize;
        let mut fam_file_exts = 0usize;
        let mut fam_extra_maps = 0usize;

        for f in &self.families {
            fam_inums += f.inums.capacity() * 8;
            fam_parents += f.parent_idx.capacity() * 4 + f.extra_parents.capacity() * 32;
            fam_inode_slots += (f.inode_slots_lo.capacity() + f.inode_slots_hi.capacity()) * 8
                + f.is_dir_bits.capacity() * 8;
            fam_dir_offs += f.dir_offsets.capacity() * 4;
            fam_edge_tgt += f.edge_target.capacity() * 4;
            fam_edge_noff += f.edge_name_off.capacity() * 4;
            fam_names += f.name_arena.capacity();
            fam_edge_slots += (f.edge_slots_lo.capacity() + f.edge_slots_hi.capacity()) * 8;
            fam_file_offs += f.file_ext_offsets.capacity() * 4;
            fam_file_exts += f.file_ext_ids.capacity() * 4;
            fam_extra_maps += f.extra_inum_to_idx.capacity() * 16;
        }
        let ext_bytenrs = self.extents.bytenrs.capacity() * 8;
        let ext_sectors = self.extents.sectors.capacity() * 4;
        let ext_offs = self.extents.ref_offsets.capacity() * 4;
        let ext_refs = self.extents.refs.capacity() * std::mem::size_of::<CompactExtRef>()
            + self.extents.refs_hi.capacity() * 8;

        let fam_total = fam_inums
            + fam_parents
            + fam_inode_slots
            + fam_dir_offs
            + fam_edge_tgt
            + fam_edge_noff
            + fam_names
            + fam_edge_slots
            + fam_file_offs
            + fam_file_exts
            + fam_extra_maps;
        let ext_total = ext_bytenrs + ext_sectors + ext_offs + ext_refs;
        let mib = |b: usize| b as f64 / (1024.0 * 1024.0);
        eprintln!(
            "  [mem] Live arenas = {:.1} MiB  (families {:.1} MiB + extents {:.1} MiB)",
            mib(fam_total + ext_total),
            mib(fam_total),
            mib(ext_total),
        );
        eprintln!(
            "        families: inums={:.1} parents={:.1} ino_slots={:.1} dir_off={:.1} e_tgt={:.1} e_noff={:.1} names={:.1} e_slots={:.1} f_off={:.1} f_ext={:.1} extra_ino={:.1} MiB",
            mib(fam_inums),
            mib(fam_parents),
            mib(fam_inode_slots),
            mib(fam_dir_offs),
            mib(fam_edge_tgt),
            mib(fam_edge_noff),
            mib(fam_names),
            mib(fam_edge_slots),
            mib(fam_file_offs),
            mib(fam_file_exts),
            mib(fam_extra_maps),
        );
        eprintln!(
            "        extents : bytenrs={:.1} sectors={:.1} ref_off={:.1} refs={:.1} MiB  (refs.len()={})",
            mib(ext_bytenrs),
            mib(ext_sectors),
            mib(ext_offs),
            mib(ext_refs),
            self.extents.refs.len(),
        );
    }
}

fn trim_glibc_heap() {
    #[cfg(target_env = "gnu")]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        unsafe {
            malloc_trim(0);
        }
    }
}

/// Streaming apply worker for a multi-slot snapshotted family (`/` or `/home`).
fn apply_multi_slot_streaming(
    proxy_socket: &Path,
    fam: &mut FamilyTree,
    plan: &FamilyPlan,
    frx: mpsc::Receiver<FamilyStepMsg>,
    subvols: &[Option<SubvolInfo>],
    verbose: bool,
) -> io::Result<FamilyApplyOut> {
    let mut builder = FamilyBuilder::new(fam.family_id);
    let mut dirty_dirs = 0usize;
    let mut dirty_files = 0usize;
    let mut inline_bytes = 0u64;
    let mut indexed_gens: Vec<(usize, u64)> =
        Vec::with_capacity(plan.full_scans.len() + plan.delta_scans.len());

    let mut pending_fulls: Vec<Option<Vec<ShardData>>> =
        (0..plan.full_scans.len()).map(|_| None).collect();
    let mut pending_deltas: Vec<Option<Vec<FetchedDelta>>> =
        (0..plan.delta_scans.len()).map(|_| None).collect();
    let mut next_full = 0usize;
    let mut next_delta = 0usize;
    let mut active_cpu = Duration::ZERO;

    while let Ok(msg) = frx.recv() {
        match msg {
            FamilyStepMsg::FullScan(sid, shards) => {
                pending_fulls[sid] = Some(shards);
            }
            FamilyStepMsg::Delta(did, dshards) => {
                pending_deltas[did] = Some(dshards);
            }
        }
        while next_full < plan.full_scans.len() && pending_fulls[next_full].is_some() {
            let t = Instant::now();
            let shards = pending_fulls[next_full].take().unwrap();
            let (slot, mask, _) = plan.full_scans[next_full];
            let sv = subvols[slot].as_ref().unwrap();
            if next_full == 0 {
                inline_bytes += builder.apply_first_full_scan(shards, mask);
            } else {
                inline_bytes += builder.apply_subsequent_full_scan(shards, mask);
            }
            indexed_gens.push((slot, sv.generation));
            next_full += 1;
            active_cpu += t.elapsed();
        }
        if next_full == plan.full_scans.len() {
            while next_delta < plan.delta_scans.len() && pending_deltas[next_delta].is_some() {
                let t = Instant::now();
                let dshards = pending_deltas[next_delta].take().unwrap();
                let step = &plan.delta_scans[next_delta];
                let sv = subvols[step.global_slot].as_ref().unwrap();
                if let Some(base_local) = step.inherit_from_local {
                    builder.inherit_local_slot(base_local, step.local_slot);
                }
                let (dd, df) = if let Some(s_tid) = step.two_sided_tree_id {
                    builder.apply_two_sided_delta_shards(
                        proxy_socket,
                        s_tid,
                        step.local_slot,
                        step.mutate_mask,
                        dshards,
                    )?
                } else {
                    builder.apply_delta_shards(step.local_slot, step.mutate_mask, dshards)
                };
                dirty_dirs += dd;
                dirty_files += df;
                indexed_gens.push((step.global_slot, sv.generation));
                next_delta += 1;
                active_cpu += t.elapsed();
            }
        }
    }

    let t_freeze = Instant::now();
    let raw_exts = builder.freeze_into(fam);
    active_cpu += t_freeze.elapsed();

    if verbose {
        eprintln!(
            "  apply2 {:<28} ({:>3} subvols, {:>7} inodes): {:>6.1}ms CPU (freeze {:.1}ms)",
            fam.name,
            indexed_gens.len(),
            fam.num_inodes(),
            active_cpu.as_secs_f64() * 1000.0,
            t_freeze.elapsed().as_secs_f64() * 1000.0,
        );
    }

    Ok(FamilyApplyOut {
        raw_exts,
        dirty_dirs,
        dirty_files,
        inline_bytes,
        indexed_gens,
    })
}

// ---------------------------------------------------------------------------
// Live Incremental Delta Apply (`sync()`) on Compact CSR Arenas
// ---------------------------------------------------------------------------

struct DeltaOutcome {
    dirty_dirs: usize,
    dirty_files: usize,
    dir_fallbacks: usize,
    file_fallbacks: usize,
}

fn apply_delta_live(
    client: &mut ProxyClient,
    fam: &mut FamilyTree,
    extents: &mut ExtentTable,
    tree_id: u64,
    check_local: u8,
    mutate_mask: LocalBits,
    min_transid: u64,
) -> io::Result<DeltaOutcome> {
    let fam_id = fam.family_id;
    let delta = if min_transid > 0 {
        let fam_ro: &FamilyTree = fam;
        let ext_ro: &ExtentTable = extents;
        fetch_delta_with_reloc_check(
            client,
            tree_id,
            min_transid,
            Some(|inum: u64, bytenr: u64| -> bool {
                let Some(fidx) = fam_ro.inum_to_idx(inum) else {
                    return false;
                };
                let Some(eid) = ext_ro.bytenr_to_id(bytenr) else {
                    return false;
                };
                ext_ro
                    .try_for_each_ref(eid, |rfam, rino, lb| {
                        if rfam == fam_id && rino == fidx && lb.has(check_local) {
                            ControlFlow::Break(())
                        } else {
                            ControlFlow::Continue(())
                        }
                    })
                    .is_break()
            }),
        )?
    } else {
        let no_check: Option<fn(u64, u64) -> bool> = None;
        fetch_delta_with_reloc_check(client, tree_id, min_transid, no_check)?
    };
    Ok(reconcile_live_delta(
        fam,
        extents,
        check_local,
        mutate_mask,
        delta,
    ))
}

fn reconcile_live_delta(
    fam: &mut FamilyTree,
    extents: &mut ExtentTable,
    check_local: u8,
    mutate_mask: LocalBits,
    delta: FetchedDelta,
) -> DeltaOutcome {
    let fam_id = fam.family_id;
    let dirty_dirs_count = delta.dirty_dir_spans.len();
    let dirty_files_count = delta.dirty_file_spans.len();
    let dir_fallbacks = delta.dir_fallbacks;
    let file_fallbacks = delta.file_fallbacks;

    if delta.dirty_inodes.is_empty()
        && delta.dirty_dir_spans.is_empty()
        && delta.dirty_file_spans.is_empty()
    {
        return DeltaOutcome {
            dirty_dirs: 0,
            dirty_files: 0,
            dir_fallbacks: 0,
            file_fallbacks: 0,
        };
    }

    fam.materialize_slot_vecs();
    if mutate_mask.hi != 0 && fam.edge_slots_hi.len() < fam.edge_target.len() {
        fam.edge_slots_hi.resize(fam.edge_target.len(), 0);
    }

    for &packed in &delta.dirty_inodes {
        let (inum, is_dir) = ShardData::unpack_inode(packed);
        fam.get_or_insert_inode_live(inum, is_dir, mutate_mask);
    }

    // Step 2A: Reconcile dirty directories (O(N) even for large dirs, lossless raw bytes).
    let mut maybe_orphaned: Vec<u32> = Vec::new();
    let name_buf = &delta.dir_name_buf;
    for &(dir_inum, edge_start, edge_count, name_start) in &delta.dirty_dir_spans {
        let dir_idx = fam.get_or_insert_inode_live(dir_inum, true, mutate_mask);
        let mut resolved: Vec<(u32, usize, usize)> = Vec::with_capacity(edge_count as usize);
        let es = edge_start as usize;
        let ee = es + edge_count as usize;
        let mut npos = name_start as usize;
        for &(target_raw, nlen) in &delta.dir_edges[es..ee] {
            let ns = npos;
            let ne = npos + nlen as usize;
            npos = ne;
            let t_u32 = if (target_raw >> 63) != 0 {
                fam.intern_nested_root(target_raw & !(1u64 << 63))
            } else {
                match fam.inum_to_idx(target_raw) {
                    Some(ci) => ci,
                    None => fam.get_or_insert_inode_live(target_raw, false, LocalBits::EMPTY),
                }
            };
            resolved.push((t_u32, ns, ne));
        }

        let cur_set: FxHashSet<(u32, &[u8])> = resolved
            .iter()
            .map(|&(t, ns, ne)| (t, &name_buf[ns..ne]))
            .collect();

        // Clear removed edges in CSR range.
        let di = dir_idx as usize;
        let csr_range = if di + 1 < fam.dir_offsets.len() {
            fam.dir_offsets[di] as usize..fam.dir_offsets[di + 1] as usize
        } else {
            0..0
        };
        for ei in csr_range.clone() {
            let tgt = fam.edge_target[ei];
            if tgt == INVALID_IDX {
                continue;
            }
            let mut lb = fam.edge_local_bits(ei);
            if lb.has(check_local) {
                let ename = fam.edge_name_bytes(ei);
                if !cur_set.contains(&(tgt, ename)) {
                    lb = lb.and_not(mutate_mask);
                    fam.edge_slots_lo[ei] = lb.lo;
                    if !fam.edge_slots_hi.is_empty() {
                        fam.edge_slots_hi[ei] = lb.hi;
                    }
                    if (tgt & NESTED_SUBVOL_BIT) == 0 {
                        maybe_orphaned.push(tgt);
                    }
                }
            }
        }
        // Clear removed edges in `extra_dir_edges`.
        if let Some(extra) = fam.extra_dir_edges.get_mut(&dir_idx) {
            for e in extra.iter_mut() {
                if e.slots.has(check_local) && !cur_set.contains(&(e.target, &e.name)) {
                    e.slots = e.slots.and_not(mutate_mask);
                    if (e.target & NESTED_SUBVOL_BIT) == 0 {
                        maybe_orphaned.push(e.target);
                    }
                }
            }
            extra.retain(|e| !e.slots.is_empty());
        }
        drop(cur_set);

        for &(tgt, _, _) in &resolved {
            if (tgt & NESTED_SUBVOL_BIT) == 0 {
                fam.add_parent(tgt, dir_idx);
            }
        }

        let mut unmatched: Vec<(u32, usize, usize)> = Vec::new();
        if csr_range.len() <= 24 && resolved.len() <= 24 {
            for &(tgt, ns, ne) in &resolved {
                let nbytes = &name_buf[ns..ne];
                let mut matched = false;
                for ei in csr_range.clone() {
                    if fam.edge_target[ei] == tgt && fam.edge_name_bytes(ei) == nbytes {
                        fam.edge_slots_lo[ei] |= mutate_mask.lo;
                        if !fam.edge_slots_hi.is_empty() {
                            fam.edge_slots_hi[ei] |= mutate_mask.hi;
                        }
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    unmatched.push((tgt, ns, ne));
                }
            }
        } else {
            let mut csr_index: FxHashMap<(u32, &[u8]), usize> =
                FxHashMap::with_capacity_and_hasher(csr_range.len(), Default::default());
            for ei in csr_range {
                let tgt = fam.edge_target[ei];
                if tgt == INVALID_IDX {
                    continue;
                }
                let s = fam.edge_name_off[ei] as usize;
                let e = fam.edge_name_off[ei + 1] as usize;
                csr_index.insert((tgt, &fam.name_arena[s..e]), ei);
            }
            for &(tgt, ns, ne) in &resolved {
                if let Some(&ei) = csr_index.get(&(tgt, &name_buf[ns..ne])) {
                    fam.edge_slots_lo[ei] |= mutate_mask.lo;
                    if !fam.edge_slots_hi.is_empty() {
                        fam.edge_slots_hi[ei] |= mutate_mask.hi;
                    }
                } else {
                    unmatched.push((tgt, ns, ne));
                }
            }
        }

        if !unmatched.is_empty() {
            let extra = fam.extra_dir_edges.entry(dir_idx).or_default();
            if extra.len() <= 24 && unmatched.len() <= 24 {
                for (tgt, ns, ne) in unmatched {
                    let nbytes = &name_buf[ns..ne];
                    if let Some(existing) = extra
                        .iter_mut()
                        .find(|e| e.target == tgt && e.name.as_ref() == nbytes)
                    {
                        existing.slots = existing.slots.or(mutate_mask);
                    } else {
                        extra.push(ExtraDirEdge {
                            name: Box::<[u8]>::from(nbytes),
                            target: tgt,
                            slots: mutate_mask,
                        });
                    }
                }
            } else {
                let mut to_update: Vec<usize> = Vec::new();
                let mut to_push: Vec<ExtraDirEdge> = Vec::new();
                {
                    let mut extra_idx: FxHashMap<(u32, &[u8]), usize> =
                        FxHashMap::with_capacity_and_hasher(extra.len(), Default::default());
                    for (i, e) in extra.iter().enumerate() {
                        extra_idx.insert((e.target, &e.name), i);
                    }
                    for (tgt, ns, ne) in unmatched {
                        let nbytes = &name_buf[ns..ne];
                        if let Some(&i) = extra_idx.get(&(tgt, nbytes)) {
                            to_update.push(i);
                        } else {
                            to_push.push(ExtraDirEdge {
                                name: Box::<[u8]>::from(nbytes),
                                target: tgt,
                                slots: mutate_mask,
                            });
                        }
                    }
                }
                for i in to_update {
                    extra[i].slots = extra[i].slots.or(mutate_mask);
                }
                extra.extend(to_push);
            }
        }
    }

    // Step 2B: Cascade-remove orphaned inodes (only mark orphaned AFTER confirming zero active parents).
    let root_idx = fam.root_idx;
    let mut orphaned_set: FxHashSet<u32> = FxHashSet::default();
    let mut large_dir_active: FxHashMap<u32, FxHashSet<u32>> = FxHashMap::default();
    while let Some(idx) = maybe_orphaned.pop() {
        if idx == root_idx || orphaned_set.contains(&idx) {
            continue;
        }
        if fam.has_active_parent_in_local(idx, check_local, &mut large_dir_active) {
            continue;
        }
        orphaned_set.insert(idx);
        let was_dir = fam.is_dir(idx);
        fam.clear_inode_mask_live(idx, mutate_mask);

        let mut ext_ids = Vec::new();
        fam.for_each_file_ext(idx, |eid| ext_ids.push(eid));
        for eid in ext_ids {
            extents.clear_ref_mask_live(eid, fam_id, idx, mutate_mask);
        }

        if was_dir {
            large_dir_active.remove(&idx);
            let di = idx as usize;
            if di + 1 < fam.dir_offsets.len() {
                let s = fam.dir_offsets[di] as usize;
                let e = fam.dir_offsets[di + 1] as usize;
                for ei in s..e {
                    let tgt = fam.edge_target[ei];
                    if tgt == INVALID_IDX {
                        continue;
                    }
                    let mut lb = fam.edge_local_bits(ei);
                    if lb.has(check_local) {
                        lb = lb.and_not(mutate_mask);
                        fam.edge_slots_lo[ei] = lb.lo;
                        if !fam.edge_slots_hi.is_empty() {
                            fam.edge_slots_hi[ei] = lb.hi;
                        }
                        if (tgt & NESTED_SUBVOL_BIT) == 0 {
                            maybe_orphaned.push(tgt);
                        }
                    }
                }
            }
            if let Some(extra) = fam.extra_dir_edges.get_mut(&idx) {
                for e in extra.iter_mut() {
                    if e.slots.has(check_local) {
                        e.slots = e.slots.and_not(mutate_mask);
                        if (e.target & NESTED_SUBVOL_BIT) == 0 {
                            maybe_orphaned.push(e.target);
                        }
                    }
                }
                extra.retain(|e| !e.slots.is_empty());
            }
        }
    }

    // Step 3: Reconcile dirty files in 2 passes (clear all removed refs first, then add new refs)
    // so a `disk_bytenr` freed and reallocated at a different size in the same delta is tombstoned
    // before the new extent size is recorded.
    let mut file_plans: Vec<(u32, usize, usize, FxHashSet<u32>)> =
        Vec::with_capacity(delta.dirty_file_spans.len());
    for &(file_inum, start, len) in &delta.dirty_file_spans {
        let Some(file_idx) = fam.inum_to_idx(file_inum) else {
            continue;
        };
        if fam.is_dir(file_idx) || !fam.inode_local_bits(file_idx).has(check_local) {
            continue;
        }
        let s = start as usize;
        let e = s + len as usize;
        let new_set: FxHashSet<u64> = delta.file_ext_bytenrs[s..e].iter().copied().collect();

        let mut existing_ids: Vec<u32> = Vec::new();
        fam.for_each_file_ext(file_idx, |eid| existing_ids.push(eid));
        let mut existing_set: FxHashSet<u32> =
            FxHashSet::with_capacity_and_hasher(existing_ids.len(), Default::default());
        for &eid in &existing_ids {
            existing_set.insert(eid);
            let b = extents.bytenrs[eid as usize];
            if !new_set.contains(&b) {
                extents.clear_ref_mask_live(eid, fam_id, file_idx, mutate_mask);
            }
        }
        file_plans.push((file_idx, s, e, existing_set));
    }
    for (file_idx, s, e, mut existing_set) in file_plans {
        for (&bytenr, &sec) in delta.file_ext_bytenrs[s..e]
            .iter()
            .zip(delta.file_ext_sectors[s..e].iter())
        {
            let eid =
                extents.add_ref_live(bytenr, (sec as u64) << 12, fam_id, file_idx, mutate_mask);
            if existing_set.insert(eid) {
                fam.extra_file_extents
                    .entry(file_idx)
                    .or_default()
                    .push(eid);
            }
        }
    }

    DeltaOutcome {
        dirty_dirs: dirty_dirs_count,
        dirty_files: dirty_files_count,
        dir_fallbacks,
        file_fallbacks,
    }
}

// ---------------------------------------------------------------------------
// Subvolume discovery, mount mapping, Snapper metadata, and family grouping
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct DiscoveredSubvol {
    pub root_id: u64,
    pub parent_root_id: Option<u64>,
    pub toprel: String,
    pub mount_path: Option<String>,
    pub uuid: [u8; 16],
    pub parent_uuid: [u8; 16],
    pub received_uuid: [u8; 16],
    pub is_readonly: bool,
    pub is_snapshot: bool,
    pub generation: u64,
    pub ctransid: u64,
    pub otransid: u64,
    pub otime_sec: u64,
    pub snapper: Option<SnapperMeta>,
}

/// Fast (~2 ms) subvolume & mount discovery via `btrfs-ro-proxyd`, used by `flock-snap-scrub`.
pub fn discover_subvols_via_proxy(proxy_socket: &Path) -> io::Result<(FsHealth, Vec<DiscoveredSubvol>)> {
    let mut client = ProxyClient::connect(proxy_socket)?;
    let health = client.health()?;
    let (discovered, _) = discover_subvols(&mut client, &health.fsid)?;
    Ok((health, discovered))
}

fn discover_subvols(
    client: &mut ProxyClient,
    fsid: &[u8; 16],
) -> io::Result<(Vec<DiscoveredSubvol>, usize)> {
    let mut roots: BTreeMap<u64, ParsedRootItem> = BTreeMap::new();
    let mut backrefs: FxHashMap<u64, (u64, ParsedRootBackref)> = FxHashMap::default();
    let mut deleted_pending = 0usize;

    client.search_types(
        BTRFS_ROOT_TREE_OBJECTID,
        BTRFS_FS_TREE_OBJECTID,
        BTRFS_LAST_FREE_OBJECTID,
        0,
        &[BTRFS_ROOT_ITEM_KEY, BTRFS_ROOT_BACKREF_KEY],
        |sh, data| {
            let id = sh.objectid;
            if id != BTRFS_FS_TREE_OBJECTID && id < BTRFS_FIRST_FREE_OBJECTID {
                return;
            }
            match sh.ty {
                BTRFS_ROOT_ITEM_KEY => {
                    if let Some(ri) = btrfs_sys::parse_root_item(data) {
                        roots.insert(id, ri);
                    }
                }
                BTRFS_ROOT_BACKREF_KEY => {
                    if let Some(br) = btrfs_sys::parse_root_backref(data) {
                        backrefs.insert(id, (sh.offset, br));
                    }
                }
                _ => {}
            }
        },
    )?;

    let mut toprel_cache: FxHashMap<u64, String> = FxHashMap::default();
    toprel_cache.insert(BTRFS_FS_TREE_OBJECTID, String::new());

    fn resolve_toprel(
        root_id: u64,
        client: &mut ProxyClient,
        backrefs: &FxHashMap<u64, (u64, ParsedRootBackref)>,
        cache: &mut FxHashMap<u64, String>,
        depth: usize,
    ) -> String {
        if let Some(s) = cache.get(&root_id) {
            return s.clone();
        }
        if depth > 32 {
            return String::new();
        }
        let Some((parent_id, br)) = backrefs.get(&root_id) else {
            return String::new();
        };
        let parent_prefix = resolve_toprel(*parent_id, client, backrefs, cache, depth + 1);
        let dir_rel = if br.dirid == ROOT_DIR_INUM {
            String::new()
        } else {
            client.ino_lookup(*parent_id, br.dirid).unwrap_or_default()
        };
        let mut parts: Vec<&str> = Vec::new();
        if !parent_prefix.is_empty() {
            parts.push(&parent_prefix);
        }
        if !dir_rel.is_empty() {
            parts.push(&dir_rel);
        }
        if !br.name.is_empty() {
            parts.push(&br.name);
        }
        let full = parts.join("/");
        cache.insert(root_id, full.clone());
        full
    }

    let mounts = btrfs_mounts_for_fsid(fsid);

    let mut out = Vec::new();
    for (root_id, ri) in roots {
        if root_id != BTRFS_FS_TREE_OBJECTID && ri.refs == 0 {
            deleted_pending += 1;
            continue;
        }
        let parent_root_id = backrefs.get(&root_id).map(|&(pid, _)| pid);
        let toprel = resolve_toprel(root_id, client, &backrefs, &mut toprel_cache, 0);
        let mount_path = resolve_mount_path(root_id, &toprel, &mounts);
        let is_readonly = (ri.flags & BTRFS_ROOT_SUBVOL_RDONLY) != 0;
        let is_snapshot = is_readonly && ri.parent_uuid != NIL_UUID;
        let snapper = parse_snapper_meta(&toprel, mount_path.as_deref());

        out.push(DiscoveredSubvol {
            root_id,
            parent_root_id,
            toprel,
            mount_path,
            uuid: ri.uuid,
            parent_uuid: ri.parent_uuid,
            received_uuid: ri.received_uuid,
            is_readonly,
            is_snapshot,
            generation: ri.generation,
            ctransid: ri.ctransid,
            otransid: ri.otransid,
            otime_sec: ri.otime_sec,
            snapper,
        });
    }

    Ok((out, deleted_pending))
}

struct BtrfsMount {
    target: String,
    subvol_norm: String,
    subvolid: Option<u64>,
}

/// Decode `/proc/mounts` octal escape sequences (`\040`, `\011`, `\012`, `\134`).
fn unescape_proc_mounts(s: &str) -> String {
    if !s.contains('\\') {
        return s.to_string();
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 3 < bytes.len() {
            let (d0, d1, d2) = (bytes[i + 1], bytes[i + 2], bytes[i + 3]);
            if (b'0'..=b'7').contains(&d0)
                && (b'0'..=b'7').contains(&d1)
                && (b'0'..=b'7').contains(&d2)
            {
                let v = ((d0 - b'0') << 6) | ((d1 - b'0') << 3) | (d2 - b'0');
                out.push(v);
                i += 4;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn btrfs_mounts_for_fsid(target_fsid: &[u8; 16]) -> Vec<BtrfsMount> {
    let Ok(text) = fs::read_to_string("/proc/mounts") else {
        return Vec::new();
    };
    let mut mounts = Vec::new();
    let mut seen_targets: FxHashSet<String> = FxHashSet::default();
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let (_dev, Some(raw_target), Some(fstype), Some(opts)) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        if fstype != "btrfs" {
            continue;
        }
        let target = unescape_proc_mounts(raw_target);
        if !seen_targets.insert(target.clone()) {
            continue;
        }
        let Ok(f) = File::open(&target) else {
            continue;
        };
        let Ok(fi) = btrfs_sys::fs_info(&f) else {
            continue;
        };
        if &fi.fsid != target_fsid {
            continue;
        }
        let mut subvol_norm = String::new();
        let mut subvolid = None;
        for opt in opts.split(',') {
            if let Some(sv) = opt.strip_prefix("subvol=") {
                subvol_norm = unescape_proc_mounts(sv).trim_start_matches('/').to_string();
            } else if let Some(id) = opt.strip_prefix("subvolid=") {
                subvolid = id.parse::<u64>().ok();
            }
        }
        mounts.push(BtrfsMount {
            target,
            subvol_norm,
            subvolid,
        });
    }
    mounts
}

fn resolve_mount_path(root_id: u64, toprel: &str, mounts: &[BtrfsMount]) -> Option<String> {
    for m in mounts {
        if m.subvolid == Some(root_id) {
            return Some(m.target.clone());
        }
    }
    let toprel = toprel.trim_start_matches('/');
    let mut best: Option<(usize, String)> = None;
    let mut toplevel_target: Option<&str> = None;
    for m in mounts {
        if m.subvol_norm.is_empty() {
            toplevel_target = Some(&m.target);
            continue;
        }
        if toprel == m.subvol_norm || toprel.starts_with(&format!("{}/", m.subvol_norm)) {
            let rest = toprel[m.subvol_norm.len()..].trim_start_matches('/');
            let cand = if rest.is_empty() {
                m.target.clone()
            } else if m.target == "/" {
                format!("/{rest}")
            } else {
                format!("{}/{rest}", m.target.trim_end_matches('/'))
            };
            if best
                .as_ref()
                .is_none_or(|(len, _)| m.subvol_norm.len() > *len)
            {
                best = Some((m.subvol_norm.len(), cand));
            }
        }
    }
    if let Some((_, p)) = best {
        return Some(p);
    }
    toplevel_target.map(|t| {
        if toprel.is_empty() {
            t.to_string()
        } else if t == "/" {
            format!("/{toprel}")
        } else {
            format!("{}/{toprel}", t.trim_end_matches('/'))
        }
    })
}

fn parse_snapper_meta(toprel: &str, mount_path: Option<&str>) -> Option<SnapperMeta> {
    let (prefix, rest) = toprel.split_once(".snapshots/")?;
    let num_str = rest.strip_suffix("/snapshot")?;
    let num: u64 = num_str.parse().ok()?;

    let config = match prefix.trim_matches('/') {
        "@" | "" => "root".to_string(),
        "@home" => "home".to_string(),
        other => other.trim_start_matches('@').to_string(),
    };

    let mut date = String::new();
    let mut cleanup = String::new();
    let mut description = String::new();

    if let Some(mp) = mount_path {
        let info_xml = Path::new(mp).parent()?.join("info.xml");
        if let Ok(xml) = fs::read_to_string(&info_xml) {
            date = extract_xml_tag(&xml, "date").unwrap_or_default();
            cleanup = extract_xml_tag(&xml, "cleanup").unwrap_or_default();
            description = extract_xml_tag(&xml, "description").unwrap_or_default();
        }
    }

    Some(SnapperMeta {
        config,
        num,
        date,
        cleanup,
        description,
    })
}

fn extract_xml_tag(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = xml.find(&open)? + open.len();
    let end = xml[start..].find(&close)? + start;
    Some(xml[start..end].trim().to_string())
}

fn group_into_families(
    discovered: Vec<DiscoveredSubvol>,
) -> io::Result<(
    Vec<Option<SubvolInfo>>,
    FxHashMap<u64, usize>,
    Vec<FamilyTree>,
)> {
    let n = discovered.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    fn union(p: &mut [usize], a: usize, b: usize) {
        let ra = find(p, a);
        let rb = find(p, b);
        if ra != rb {
            p[rb] = ra;
        }
    }

    let mut uuid_to_idx: FxHashMap<[u8; 16], usize> = FxHashMap::default();
    for (i, d) in discovered.iter().enumerate() {
        if d.uuid != NIL_UUID {
            uuid_to_idx.insert(d.uuid, i);
        }
    }
    for (i, d) in discovered.iter().enumerate() {
        if d.parent_uuid != NIL_UUID
            && let Some(&j) = uuid_to_idx.get(&d.parent_uuid)
        {
            union(&mut parent, i, j);
        }
    }

    let mut comp_members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..n {
        let r = find(&mut parent, i);
        comp_members.entry(r).or_default().push(i);
    }

    if comp_members.len() > MAX_FAMILIES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "filesystem has {} subvolume families, exceeding cap of {MAX_FAMILIES}",
                comp_members.len()
            ),
        ));
    }

    let mut subvols: Vec<Option<SubvolInfo>> = Vec::with_capacity(n);
    let mut root_id_to_slot: FxHashMap<u64, usize> = FxHashMap::default();
    let mut families: Vec<FamilyTree> = Vec::new();

    for (_, members) in comp_members {
        let fam_id = families.len() as u16;
        let mut fam = FamilyTree::new_empty(fam_id, String::new());

        let mut ordered = members;
        ordered.sort_by_key(|&i| {
            let d = &discovered[i];
            (if d.is_snapshot { 0u8 } else { 1u8 }, d.otransid, d.root_id)
        });

        for idx_in_disc in ordered {
            let d = &discovered[idx_in_disc];
            let slot = subvols.len();
            let info = SubvolInfo {
                slot,
                root_id: d.root_id,
                parent_root_id: d.parent_root_id,
                family_id: fam_id,
                toprel: d.toprel.clone(),
                mount_path: d.mount_path.clone(),
                uuid: d.uuid,
                parent_uuid: d.parent_uuid,
                received_uuid: d.received_uuid,
                is_readonly: d.is_readonly,
                is_snapshot: d.is_snapshot,
                generation: d.generation,
                ctransid: d.ctransid,
                otransid: d.otransid,
                otime_sec: d.otime_sec,
                indexed_gen: 0,
                snapper: d.snapper.clone(),
            };

            fam.register_local_slot(slot)?;
            if d.is_snapshot {
                fam.snapshot_slots.push(slot);
            } else {
                fam.live_slots.push(slot);
                if fam.name.is_empty() {
                    fam.name = info.display_name();
                }
            }
            root_id_to_slot.insert(d.root_id, slot);
            subvols.push(Some(info));
        }

        if fam.name.is_empty()
            && let Some(&first_slot) = fam.snapshot_slots.first()
        {
            fam.name = subvols[first_slot].as_ref().unwrap().display_name();
        }
        fam.recompute_local_masks();
        families.push(fam);
    }

    Ok((subvols, root_id_to_slot, families))
}
