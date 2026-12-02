//! Parallel sharded Btrfs tree scanner & concurrent sharded delta prefetcher over
//! `btrfs-ro-proxyd`.
//!
//! Both `ShardData` (full scans) and `FetchedDelta` (incremental `min_transid` deltas)
//! use flat zero-per-item-allocation arenas (`Vec<u8>` name buffers + packed integer spans)
//! so worker threads never fragment glibc per-thread heaps with millions of `String`s.

use std::io;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

use crate::btrfs_sys::{
    self, BTRFS_DIR_INDEX_KEY, BTRFS_EXTENT_DATA_KEY, BTRFS_FILE_EXTENT_INLINE,
    BTRFS_FIRST_FREE_OBJECTID, BTRFS_INODE_ITEM_KEY, BTRFS_LAST_FREE_OBJECTID,
    parse_dir_item_raw,
};
use crate::fxhash::FxHashMap;
use crate::proxy_client::ProxyClient;

pub fn default_workers() -> usize {
    if let Ok(s) = std::env::var("BTRFS_IDX_WORKERS")
        && let Ok(n) = s.parse::<usize>()
    {
        return n.clamp(1, 64);
    }
    thread::available_parallelism()
        .map(|n| ((n.get() * 3) / 4).clamp(8, 24))
        .unwrap_or(16)
}

/// Compact, zero-per-item-allocation representation of a full-scan shard.
#[derive(Default)]
pub struct ShardData {
    pub shard_idx: usize,
    /// Packed `(inum | (is_dir << 63))`, strictly ascending by `inum`.
    pub inodes: Vec<u64>,
    /// Contiguous UTF-8 bytes of all edge names in this shard.
    pub name_buf: Vec<u8>,
    /// `(dir_inum, target_raw, name_len)` where `target_raw` has bit 63 set for
    /// `NestedSubvol(root_id)` and clear for `Inode(child_inum)`.
    pub edges: Vec<(u64, u64, u16)>,
    /// `(file_inum, start_idx_in_ext_vecs, count)` — sorted ascending by `file_inum`.
    pub file_ext_spans: Vec<(u64, u32, u32)>,
    /// Flat extent `disk_bytenr` values (sorted & deduped within each file span).
    pub file_ext_bytenrs: Vec<u64>,
    /// Flat extent `disk_num_bytes >> 12` (4 KiB sectors) aligned 1:1 with `file_ext_bytenrs`.
    pub file_ext_sectors: Vec<u32>,
    pub inline_bytes: u64,
}

impl ShardData {
    #[inline]
    pub fn pack_inode(inum: u64, is_dir: bool) -> u64 {
        inum | ((is_dir as u64) << 63)
    }

    #[inline]
    pub fn unpack_inode(packed: u64) -> (u64, bool) {
        (packed & !(1u64 << 63), (packed >> 63) != 0)
    }
}

/// Compact, zero-`String`-allocation representation of a `min_transid` delta shard.
#[derive(Default)]
pub struct FetchedDelta {
    /// Packed `(inum | (is_dir << 63))`.
    pub dirty_inodes: Vec<u64>,
    /// `(dir_inum, start_in_dir_edges, edge_count, start_in_dir_name_buf)`.
    pub dirty_dir_spans: Vec<(u64, u32, u32, u32)>,
    /// Flat `(target_raw, name_len)` aligned sequentially with `dir_name_buf`.
    pub dir_edges: Vec<(u64, u16)>,
    /// Contiguous UTF-8 bytes for all dirty-directory child names in this delta shard.
    pub dir_name_buf: Vec<u8>,
    /// `(file_inum, start_in_ext_vecs, ext_count)`.
    pub dirty_file_spans: Vec<(u64, u32, u32)>,
    /// Sorted & deduped per file span.
    pub file_ext_bytenrs: Vec<u64>,
    pub file_ext_sectors: Vec<u32>,
    pub dir_fallbacks: usize,
    pub file_fallbacks: usize,
}

pub enum ScanJob {
    FullShard {
        key: (usize, usize), // (fam_idx, scan_id)
        shard_idx: usize,
        tree_id: u64,
        min_obj: u64,
        max_obj: u64,
    },
    DeltaShard {
        key: (usize, usize), // (fam_idx, delta_idx)
        tree_id: u64,
        min_obj: u64,
        max_obj: u64,
        min_transid: u64,
    },
    /// 2-sided CoW diff for a pre-modified (e.g. scrubbed) snapshot `s_tree_id` against
    /// an unmodified later base snapshot `b_tree_id` (`min_transid = s.otransid + 1`).
    TwoSidedDiffShard {
        key: (usize, usize), // (fam_idx, delta_idx)
        s_tree_id: u64,
        b_tree_id: u64,
        s_max_obj: u64,
        min_obj: u64,
        max_obj: u64,
        min_transid: u64,
    },
}

pub enum ScanOutput {
    FullShard {
        key: (usize, usize),
        tree_id: u64,
        elapsed_ms: f64,
        data: ShardData,
    },
    DeltaShard {
        key: (usize, usize),
        tree_id: u64,
        elapsed_ms: f64,
        delta: FetchedDelta,
    },
}

/// Partition `[start..=end]` into up to `shard_count` disjoint ranges, extending the final
/// range up to `final_end` (typically `BTRFS_LAST_FREE_OBJECTID` or `end`).
fn split_subrange(start: u64, end: u64, final_end: u64, shard_count: usize) -> Vec<(u64, u64)> {
    if shard_count <= 1 || end <= start {
        return vec![(start, final_end)];
    }
    let span = end - start;
    let step = (span / shard_count as u64).max(1);
    let mut ranges = Vec::with_capacity(shard_count);
    let mut lo = start;
    for s in 0..shard_count {
        let hi = if s + 1 == shard_count {
            final_end
        } else {
            lo.saturating_add(step).min(end)
        };
        if lo <= hi {
            ranges.push((lo, hi));
        }
        if hi >= end || s + 1 == shard_count {
            break;
        }
        lo = hi + 1;
    }
    ranges
}

fn split_objectid_ranges(max_obj: u64, shard_count: usize) -> Vec<(u64, u64)> {
    if shard_count <= 1 || max_obj <= BTRFS_FIRST_FREE_OBJECTID + 4096 {
        return vec![(BTRFS_FIRST_FREE_OBJECTID, BTRFS_LAST_FREE_OBJECTID)];
    }
    split_subrange(
        BTRFS_FIRST_FREE_OBJECTID,
        max_obj,
        BTRFS_LAST_FREE_OBJECTID,
        shard_count,
    )
}

pub fn make_full_shard_jobs_with_max(
    key: (usize, usize),
    tree_id: u64,
    max_obj: u64,
) -> Vec<ScanJob> {
    let shard_count = if max_obj > 500_000 {
        64
    } else if max_obj > 50_000 {
        12
    } else if max_obj > 4_096 {
        4
    } else {
        1
    };
    split_objectid_ranges(max_obj, shard_count)
        .into_iter()
        .enumerate()
        .map(|(shard_idx, (min_obj, max_obj))| ScanJob::FullShard {
            key,
            shard_idx,
            tree_id,
            min_obj,
            max_obj,
        })
        .collect()
}

pub fn make_two_sided_diff_jobs(
    key: (usize, usize),
    s_tree_id: u64,
    b_tree_id: u64,
    min_transid: u64,
    transid_gap: u64,
    s_max_obj: u64,
) -> Vec<ScanJob> {
    let shard_count = if s_max_obj <= 20_000 || transid_gap < 20 {
        1
    } else if transid_gap < 500 {
        4
    } else if transid_gap < 2_000 {
        8
    } else if s_max_obj > 500_000 {
        16
    } else {
        8
    };
    split_objectid_ranges(s_max_obj, shard_count)
        .into_iter()
        .map(|(min_obj, max_obj)| ScanJob::TwoSidedDiffShard {
            key,
            s_tree_id,
            b_tree_id,
            s_max_obj,
            min_obj,
            max_obj,
            min_transid,
        })
        .collect()
}

/// Split a delta into disjoint `objectid` shards, concentrating shards in the newly-allocated
/// `[prev_max_obj + 1 ..= delta_max_obj]` range where newly-created files cluster.
pub fn make_delta_shard_jobs(
    key: (usize, usize),
    tree_id: u64,
    min_transid: u64,
    transid_gap: u64,
    prev_max_obj: u64,
    delta_max_obj: u64,
) -> Vec<ScanJob> {
    if delta_max_obj <= 20_000 || transid_gap < 20 {
        return vec![ScanJob::DeltaShard {
            key,
            tree_id,
            min_obj: BTRFS_FIRST_FREE_OBJECTID,
            max_obj: BTRFS_LAST_FREE_OBJECTID,
            min_transid,
        }];
    }

    let ranges = if transid_gap >= 1_000 && delta_max_obj > prev_max_obj.saturating_add(8_192) {
        let mut r = split_subrange(BTRFS_FIRST_FREE_OBJECTID, prev_max_obj, prev_max_obj, 8);
        r.extend(split_subrange(
            prev_max_obj.saturating_add(1),
            delta_max_obj,
            BTRFS_LAST_FREE_OBJECTID,
            16,
        ));
        r
    } else {
        let shard_count = if transid_gap >= 2_000 {
            24
        } else if transid_gap >= 200 {
            8
        } else {
            4
        };
        split_objectid_ranges(delta_max_obj, shard_count)
    };

    ranges
        .into_iter()
        .map(|(min_obj, max_obj)| ScanJob::DeltaShard {
            key,
            tree_id,
            min_obj,
            max_obj,
            min_transid,
        })
        .collect()
}

/// Execute all `jobs` concurrently across `num_workers` threads, streaming each completed
/// `ScanOutput` immediately onto `tx` so downstream family apply threads overlap RAM work
/// with I/O and drop shards as soon as they are consumed.
pub fn run_scan_jobs_streaming(
    proxy_socket: &Path,
    jobs: &[ScanJob],
    num_workers: usize,
    tx: mpsc::Sender<ScanOutput>,
) -> io::Result<()> {
    if jobs.is_empty() {
        return Ok(());
    }
    let workers = num_workers.max(1).min(jobs.len());
    let next_idx = AtomicUsize::new(0);
    let first_err: Mutex<Option<io::Error>> = Mutex::new(None);
    let next_idx_ref = &next_idx;
    let first_err_ref = &first_err;

    thread::scope(|scope| {
        for _ in 0..workers {
            let tx_w = tx.clone();
            scope.spawn(move || {
                let mut client = match ProxyClient::connect(proxy_socket) {
                    Ok(c) => c,
                    Err(e) => {
                        record_first_err(first_err_ref, e);
                        return;
                    }
                };
                loop {
                    let i = next_idx_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= jobs.len() || first_err_ref.lock().unwrap().is_some() {
                        break;
                    }
                    let t_job = Instant::now();
                    let res = match &jobs[i] {
                        ScanJob::FullShard {
                            key,
                            shard_idx,
                            tree_id,
                            min_obj,
                            max_obj,
                        } => fetch_full_shard(&mut client, *shard_idx, *tree_id, *min_obj, *max_obj)
                            .map(|data| ScanOutput::FullShard {
                                key: *key,
                                tree_id: *tree_id,
                                elapsed_ms: t_job.elapsed().as_secs_f64() * 1000.0,
                                data,
                            }),
                        ScanJob::DeltaShard {
                            key,
                            tree_id,
                            min_obj,
                            max_obj,
                            min_transid,
                        } => fetch_delta_range(
                            &mut client,
                            *tree_id,
                            *min_obj,
                            *max_obj,
                            *min_transid,
                        )
                        .map(|delta| ScanOutput::DeltaShard {
                            key: *key,
                            tree_id: *tree_id,
                            elapsed_ms: t_job.elapsed().as_secs_f64() * 1000.0,
                            delta,
                        }),
                        ScanJob::TwoSidedDiffShard {
                            key,
                            s_tree_id,
                            b_tree_id,
                            s_max_obj,
                            min_obj,
                            max_obj,
                            min_transid,
                        } => fetch_two_sided_diff_range(
                            &mut client,
                            *s_tree_id,
                            *b_tree_id,
                            *s_max_obj,
                            *min_obj,
                            *max_obj,
                            *min_transid,
                        )
                        .map(|delta| ScanOutput::DeltaShard {
                            key: *key,
                            tree_id: *s_tree_id,
                            elapsed_ms: t_job.elapsed().as_secs_f64() * 1000.0,
                            delta,
                        }),
                    };
                    match res {
                        Ok(out) => {
                            if tx_w.send(out).is_err() {
                                break;
                            }
                        }
                        Err(e) => {
                            record_first_err(first_err_ref, e);
                            break;
                        }
                    }
                }
            });
        }
    });
    drop(tx);

    if let Some(err) = first_err.into_inner().unwrap() {
        return Err(err);
    }
    Ok(())
}

fn record_first_err(slot: &Mutex<Option<io::Error>>, err: io::Error) {
    let mut g = slot.lock().unwrap();
    if g.is_none() {
        *g = Some(err);
    }
}

#[inline]
fn push_raw_name(buf: &mut Vec<u8>, raw: &[u8]) -> Option<u16> {
    let len = u16::try_from(raw.len()).ok()?;
    buf.extend_from_slice(raw);
    Some(len)
}

/// Sort, deduplicate by `bytenr`, and append `tmp_exts` into flat `(bytenrs, sectors)` vectors.
/// Returns `(start, len)`.
#[inline]
fn flush_sorted_extents(
    tmp_exts: &mut Vec<(u64, u32)>,
    bytenrs: &mut Vec<u64>,
    sectors: &mut Vec<u32>,
) -> (u32, u32) {
    if tmp_exts.len() > 1 {
        tmp_exts.sort_unstable_by_key(|&(b, _)| b);
        tmp_exts.dedup_by_key(|(b, _)| *b);
    }
    let start = bytenrs.len() as u32;
    let len = tmp_exts.len() as u32;
    for &(b, sec) in tmp_exts.iter() {
        bytenrs.push(b);
        sectors.push(sec);
    }
    tmp_exts.clear();
    (start, len)
}

fn fetch_full_shard(
    client: &mut ProxyClient,
    shard_idx: usize,
    tree_id: u64,
    min_obj: u64,
    max_obj: u64,
) -> io::Result<ShardData> {
    let mut out = ShardData {
        shard_idx,
        ..Default::default()
    };
    let mut cur_file_inum: u64 = 0;
    let mut cur_file_exts: Vec<(u64, u32)> = Vec::new();

    client.search_types(
        tree_id,
        min_obj,
        max_obj,
        0,
        &[BTRFS_INODE_ITEM_KEY, BTRFS_DIR_INDEX_KEY, BTRFS_EXTENT_DATA_KEY],
        |sh, data| {
            let inum = sh.objectid;
            if inum != cur_file_inum {
                if cur_file_inum != 0 && !cur_file_exts.is_empty() {
                    let (start, len) = flush_sorted_extents(
                        &mut cur_file_exts,
                        &mut out.file_ext_bytenrs,
                        &mut out.file_ext_sectors,
                    );
                    out.file_ext_spans.push((cur_file_inum, start, len));
                } else {
                    cur_file_exts.clear();
                }
                cur_file_inum = inum;
            }
            match sh.ty {
                BTRFS_INODE_ITEM_KEY => {
                    if inum < (1u64 << 63)
                        && let Some(ii) = btrfs_sys::parse_inode_item(data)
                    {
                        out.inodes.push(ShardData::pack_inode(inum, ii.is_dir()));
                    }
                }
                BTRFS_DIR_INDEX_KEY => {
                    if let Some((target_raw, raw_name)) = parse_dir_item_raw(data)
                        && let Some(nlen) = push_raw_name(&mut out.name_buf, raw_name)
                    {
                        out.edges.push((inum, target_raw, nlen));
                    }
                }
                BTRFS_EXTENT_DATA_KEY => {
                    if let Some(fe) = btrfs_sys::parse_file_extent(data) {
                        if fe.ty == BTRFS_FILE_EXTENT_INLINE {
                            out.inline_bytes += fe.ram_bytes;
                        } else if fe.disk_bytenr != 0 && fe.disk_num_bytes != 0 {
                            cur_file_exts.push((fe.disk_bytenr, (fe.disk_num_bytes >> 12) as u32));
                        }
                    }
                }
                _ => {}
            }
        },
    )?;

    if cur_file_inum != 0 && !cur_file_exts.is_empty() {
        let (start, len) = flush_sorted_extents(
            &mut cur_file_exts,
            &mut out.file_ext_bytenrs,
            &mut out.file_ext_sectors,
        );
        out.file_ext_spans.push((cur_file_inum, start, len));
    }
    Ok(out)
}

/// Fetch an incremental delta for `tree_id` since `min_transid`, optionally checking
/// old-generation `EXTENT_DATA` items in changed leaves against `is_extent_known(inum, bytenr)`
/// so `btrfs balance` extent relocations (which rewrite `disk_bytenr` without updating
/// `fe.generation`) are caught and reconciled.
pub fn fetch_delta_with_reloc_check<F>(
    client: &mut ProxyClient,
    tree_id: u64,
    min_transid: u64,
    is_extent_known: Option<F>,
) -> io::Result<FetchedDelta>
where
    F: Fn(u64, u64) -> bool,
{
    let mut acc = DeltaAccumulator::default();
    scan_dirty_pass(
        client,
        tree_id,
        BTRFS_FIRST_FREE_OBJECTID,
        BTRFS_LAST_FREE_OBJECTID,
        min_transid,
        true,
        &mut acc,
        is_extent_known.as_ref(),
    )?;
    finalize_delta(client, tree_id, acc, false)
}

/// Scratch accumulator shared between `fetch_delta_range` and `fetch_two_sided_diff_range`.
#[derive(Default)]
struct DeltaAccumulator {
    dirty_inodes: Vec<u64>,
    dirty_dirs: FxHashMap<u64, Option<u64>>,
    dirty_files: FxHashMap<u64, Option<u64>>,
    tmp_names: Vec<u8>,
    seen_dirs: FxHashMap<u64, (u64, Vec<(u64, u32, u16)>)>,
    seen_files: FxHashMap<u64, (u64, Vec<(u64, u32)>)>,
}

/// Scan `tree_id` for items modified at `transid >= min_transid`.
/// When `capture_state` is `true`, also record `dirty_inodes`, expected dir/file sizes, and
/// inline fast-path items (`seen_dirs` / `seen_files`). When `false` (Pass A of a 2-sided diff
/// on base `B`), only record which dir/file objectids changed.
#[allow(clippy::too_many_arguments)]
fn scan_dirty_pass<F>(
    client: &mut ProxyClient,
    tree_id: u64,
    min_obj: u64,
    max_obj: u64,
    min_transid: u64,
    capture_state: bool,
    acc: &mut DeltaAccumulator,
    is_extent_known: Option<&F>,
) -> io::Result<()>
where
    F: Fn(u64, u64) -> bool,
{
    if min_obj > max_obj {
        return Ok(());
    }
    client.search_types(
        tree_id,
        min_obj,
        max_obj,
        min_transid,
        &[BTRFS_INODE_ITEM_KEY, BTRFS_DIR_INDEX_KEY, BTRFS_EXTENT_DATA_KEY],
        |sh, data| {
            let inum = sh.objectid;
            match sh.ty {
                BTRFS_INODE_ITEM_KEY => {
                    if inum < (1u64 << 63)
                        && let Some(ii) = btrfs_sys::parse_inode_item(data)
                        && ii.transid >= min_transid
                    {
                        if capture_state {
                            acc.dirty_inodes.push(ShardData::pack_inode(inum, ii.is_dir()));
                            if ii.is_dir() {
                                acc.dirty_dirs.insert(inum, Some(ii.size));
                            } else {
                                acc.dirty_files.insert(inum, Some(ii.nbytes));
                            }
                        } else if ii.is_dir() {
                            acc.dirty_dirs.entry(inum).or_insert(None);
                        } else {
                            acc.dirty_files.entry(inum).or_insert(None);
                        }
                    }
                }
                BTRFS_DIR_INDEX_KEY => {
                    let mut is_dirty = acc.dirty_dirs.contains_key(&inum);
                    if !is_dirty && data.len() >= 25 {
                        let di_transid = u64::from_le_bytes(data[17..25].try_into().unwrap());
                        if di_transid >= min_transid {
                            acc.dirty_dirs.entry(inum).or_insert(None);
                            is_dirty = true;
                        }
                    }
                    if capture_state
                        && is_dirty
                        && let Some((target_raw, raw_name)) = parse_dir_item_raw(data)
                        && let Some(nlen) = push_raw_name(&mut acc.tmp_names, raw_name)
                    {
                        let off = acc.tmp_names.len() as u32 - nlen as u32;
                        let entry = acc.seen_dirs.entry(inum).or_default();
                        // Btrfs `inode.size` for dirs counts `2 * raw_name.len()`.
                        entry.0 = entry.0.saturating_add((raw_name.len() as u64) * 2);
                        entry.1.push((target_raw, off, nlen));
                    }
                }
                BTRFS_EXTENT_DATA_KEY => {
                    let mut is_dirty = acc.dirty_files.contains_key(&inum);
                    let mut parsed_fe = None;
                    if !is_dirty && data.len() >= 8 {
                        let fe_gen = u64::from_le_bytes(data[0..8].try_into().unwrap());
                        if fe_gen >= min_transid {
                            acc.dirty_files.entry(inum).or_insert(None);
                            is_dirty = true;
                        } else if let Some(check_known) = is_extent_known
                            && let Some(fe) = btrfs_sys::parse_file_extent(data)
                        {
                            parsed_fe = Some(fe);
                            if fe.ty != BTRFS_FILE_EXTENT_INLINE
                                && fe.disk_bytenr != 0
                                && fe.disk_num_bytes != 0
                                && !check_known(inum, fe.disk_bytenr)
                            {
                                // Relocated by `btrfs balance` without updating `fe.generation`.
                                acc.dirty_files.entry(inum).or_insert(None);
                                is_dirty = true;
                            }
                        }
                    }
                    if capture_state
                        && is_dirty
                        && let Some(fe) = parsed_fe.or_else(|| btrfs_sys::parse_file_extent(data))
                    {
                        let entry = acc.seen_files.entry(inum).or_default();
                        if fe.ty == BTRFS_FILE_EXTENT_INLINE {
                            entry.0 = entry.0.saturating_add(fe.ram_bytes);
                        } else if fe.disk_bytenr != 0 && fe.disk_num_bytes != 0 {
                            entry.0 = entry.0.saturating_add(fe.num_bytes);
                            entry
                                .1
                                .push((fe.disk_bytenr, (fe.disk_num_bytes >> 12) as u32));
                        }
                    }
                }
                _ => {}
            }
        },
    )
}

/// Reconcile accumulated dirty directories and files against `tree_id`, running targeted
/// single-inode fallbacks only when the fast `size`/`nbytes` completeness check didn't match.
/// When `verify_exists` is `true` (2-sided diff), fallbacks also read `INODE_ITEM` and skip
/// objectids that don't exist in `tree_id`.
fn finalize_delta(
    client: &mut ProxyClient,
    tree_id: u64,
    mut acc: DeltaAccumulator,
    verify_exists: bool,
) -> io::Result<FetchedDelta> {
    let mut out = FetchedDelta {
        dirty_inodes: acc.dirty_inodes,
        dirty_dir_spans: Vec::with_capacity(acc.dirty_dirs.len()),
        dir_edges: Vec::new(),
        dir_name_buf: Vec::new(),
        dirty_file_spans: Vec::with_capacity(acc.dirty_files.len()),
        file_ext_bytenrs: Vec::new(),
        file_ext_sectors: Vec::new(),
        dir_fallbacks: 0,
        file_fallbacks: 0,
    };

    let mut dirs_sorted: Vec<(u64, Option<u64>)> = acc.dirty_dirs.into_iter().collect();
    dirs_sorted.sort_unstable_by_key(|&(d, _)| d);
    let dir_fallback_keys: &[u32] = if verify_exists {
        &[BTRFS_INODE_ITEM_KEY, BTRFS_DIR_INDEX_KEY]
    } else {
        &[BTRFS_DIR_INDEX_KEY]
    };
    for (dir_inum, expected_size) in dirs_sorted {
        let edge_start = out.dir_edges.len() as u32;
        let name_start = out.dir_name_buf.len() as u32;
        let mut emit_dir = true;
        match expected_size {
            Some(0) => {}
            Some(exp)
                if acc
                    .seen_dirs
                    .get(&dir_inum)
                    .is_some_and(|(seen_sz, _)| *seen_sz == exp) =>
            {
                let (_, items) = acc.seen_dirs.remove(&dir_inum).unwrap();
                for (target_raw, off, nlen) in items {
                    let s = off as usize;
                    let e = s + nlen as usize;
                    out.dir_name_buf.extend_from_slice(&acc.tmp_names[s..e]);
                    out.dir_edges.push((target_raw, nlen));
                }
            }
            _ => {
                out.dir_fallbacks += 1;
                let mut exists_as_dir = !verify_exists;
                client.search_types(tree_id, dir_inum, dir_inum, 0, dir_fallback_keys, |sh, data| {
                    match sh.ty {
                        BTRFS_INODE_ITEM_KEY => {
                            if let Some(ii) = btrfs_sys::parse_inode_item(data)
                                && ii.is_dir()
                            {
                                exists_as_dir = true;
                            }
                        }
                        BTRFS_DIR_INDEX_KEY => {
                            if let Some((target_raw, raw_name)) = parse_dir_item_raw(data)
                                && let Some(nlen) = push_raw_name(&mut out.dir_name_buf, raw_name)
                            {
                                out.dir_edges.push((target_raw, nlen));
                            }
                        }
                        _ => {}
                    }
                })?;
                if verify_exists {
                    if exists_as_dir {
                        out.dirty_inodes.push(ShardData::pack_inode(dir_inum, true));
                    } else {
                        out.dir_edges.truncate(edge_start as usize);
                        out.dir_name_buf.truncate(name_start as usize);
                        emit_dir = false;
                    }
                }
            }
        }
        if emit_dir {
            let count = out.dir_edges.len() as u32 - edge_start;
            out.dirty_dir_spans
                .push((dir_inum, edge_start, count, name_start));
        }
    }
    drop(acc.seen_dirs);
    drop(acc.tmp_names);

    let mut files_sorted: Vec<(u64, Option<u64>)> = acc.dirty_files.into_iter().collect();
    files_sorted.sort_unstable_by_key(|&(f, _)| f);
    let file_fallback_keys: &[u32] = if verify_exists {
        &[BTRFS_INODE_ITEM_KEY, BTRFS_EXTENT_DATA_KEY]
    } else {
        &[BTRFS_EXTENT_DATA_KEY]
    };
    let mut tmp_exts: Vec<(u64, u32)> = Vec::new();
    for (file_inum, expected_nbytes) in files_sorted {
        tmp_exts.clear();
        let mut emit_file = true;
        match expected_nbytes {
            Some(0) => {}
            Some(exp)
                if acc
                    .seen_files
                    .get(&file_inum)
                    .is_some_and(|(seen_nb, _)| *seen_nb == exp) =>
            {
                let (_, mut v) = acc.seen_files.remove(&file_inum).unwrap();
                tmp_exts.append(&mut v);
            }
            _ => {
                out.file_fallbacks += 1;
                let mut exists_as_file = !verify_exists;
                client.search_types(
                    tree_id,
                    file_inum,
                    file_inum,
                    0,
                    file_fallback_keys,
                    |sh, data| match sh.ty {
                        BTRFS_INODE_ITEM_KEY => {
                            if let Some(ii) = btrfs_sys::parse_inode_item(data)
                                && !ii.is_dir()
                            {
                                exists_as_file = true;
                            }
                        }
                        BTRFS_EXTENT_DATA_KEY => {
                            if let Some(fe) = btrfs_sys::parse_file_extent(data)
                                && fe.ty != BTRFS_FILE_EXTENT_INLINE
                                && fe.disk_bytenr != 0
                                && fe.disk_num_bytes != 0
                            {
                                tmp_exts.push((fe.disk_bytenr, (fe.disk_num_bytes >> 12) as u32));
                            }
                        }
                        _ => {}
                    },
                )?;
                if verify_exists {
                    if exists_as_file {
                        out.dirty_inodes
                            .push(ShardData::pack_inode(file_inum, false));
                    } else {
                        emit_file = false;
                    }
                }
            }
        }
        if emit_file {
            let (start, len) = flush_sorted_extents(
                &mut tmp_exts,
                &mut out.file_ext_bytenrs,
                &mut out.file_ext_sectors,
            );
            out.dirty_file_spans.push((file_inum, start, len));
        }
    }

    Ok(out)
}

pub fn fetch_delta_range(
    client: &mut ProxyClient,
    tree_id: u64,
    min_obj: u64,
    max_obj: u64,
    min_transid: u64,
) -> io::Result<FetchedDelta> {
    let mut acc = DeltaAccumulator::default();
    let no_check: Option<&fn(u64, u64) -> bool> = None;
    scan_dirty_pass(
        client,
        tree_id,
        min_obj,
        max_obj,
        min_transid,
        true,
        &mut acc,
        no_check,
    )?;
    finalize_delta(client, tree_id, acc, false)
}

/// 2-sided CoW diff for a pre-modified (e.g. scrubbed) snapshot `s_tree_id` against an
/// unmodified later base snapshot `b_tree_id`, using `min_transid = s.otransid + 1`.
fn fetch_two_sided_diff_range(
    client: &mut ProxyClient,
    s_tree_id: u64,
    b_tree_id: u64,
    s_max_obj: u64,
    min_obj: u64,
    max_obj: u64,
    min_transid: u64,
) -> io::Result<FetchedDelta> {
    let mut acc = DeltaAccumulator::default();
    let no_check: Option<&fn(u64, u64) -> bool> = None;
    // Pass A: dirty objectids from base `B`, capped at `s_max_obj` (higher objectids cannot exist
    // in `S` and will be orphan-cascaded from their surviving parent directory).
    scan_dirty_pass(
        client,
        b_tree_id,
        min_obj,
        max_obj.min(s_max_obj),
        min_transid,
        false,
        &mut acc,
        no_check,
    )?;
    // Pass B: dirty items from `S` itself (e.g. scrub edits), capturing fast-path state.
    scan_dirty_pass(
        client,
        s_tree_id,
        min_obj,
        max_obj,
        min_transid,
        true,
        &mut acc,
        no_check,
    )?;
    // Pass C: reconcile the union against `s_tree_id`, verifying existence in `S`.
    finalize_delta(client, s_tree_id, acc, true)
}

/// Fetch one batch of missing inodes (deleted in base `B`, still alive in pre-modified
/// snapshot `s_tree_id`) concurrently across up to 8 proxy connections.
pub fn fetch_inodes_batch_parallel(
    proxy_socket: &Path,
    s_tree_id: u64,
    inums: &[u64],
) -> io::Result<Vec<FetchedDelta>> {
    if inums.is_empty() {
        return Ok(Vec::new());
    }
    let workers = 8usize.min(inums.len().div_ceil(16).max(1));
    let next_idx = AtomicUsize::new(0);
    let next_idx_ref = &next_idx;
    let first_err: Mutex<Option<io::Error>> = Mutex::new(None);
    let first_err_ref = &first_err;

    let per_worker: Vec<FetchedDelta> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            handles.push(scope.spawn(move || {
                let mut out = FetchedDelta::default();
                let mut client = match ProxyClient::connect(proxy_socket) {
                    Ok(c) => c,
                    Err(e) => {
                        record_first_err(first_err_ref, e);
                        return out;
                    }
                };
                let mut tmp_exts: Vec<(u64, u32)> = Vec::new();
                loop {
                    let i = next_idx_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= inums.len() || first_err_ref.lock().unwrap().is_some() {
                        break;
                    }
                    let inum = inums[i];
                    let mut is_dir_opt: Option<bool> = None;
                    let edge_start = out.dir_edges.len() as u32;
                    let name_start = out.dir_name_buf.len() as u32;
                    tmp_exts.clear();

                    let res = client.search_types(
                        s_tree_id,
                        inum,
                        inum,
                        0,
                        &[BTRFS_INODE_ITEM_KEY, BTRFS_DIR_INDEX_KEY, BTRFS_EXTENT_DATA_KEY],
                        |sh, data| match sh.ty {
                            BTRFS_INODE_ITEM_KEY => {
                                if let Some(ii) = btrfs_sys::parse_inode_item(data) {
                                    is_dir_opt = Some(ii.is_dir());
                                }
                            }
                            BTRFS_DIR_INDEX_KEY => {
                                if let Some((target_raw, raw_name)) = parse_dir_item_raw(data)
                                    && let Some(nlen) =
                                        push_raw_name(&mut out.dir_name_buf, raw_name)
                                {
                                    out.dir_edges.push((target_raw, nlen));
                                }
                            }
                            BTRFS_EXTENT_DATA_KEY => {
                                if let Some(fe) = btrfs_sys::parse_file_extent(data)
                                    && fe.ty != BTRFS_FILE_EXTENT_INLINE
                                    && fe.disk_bytenr != 0
                                    && fe.disk_num_bytes != 0
                                {
                                    tmp_exts
                                        .push((fe.disk_bytenr, (fe.disk_num_bytes >> 12) as u32));
                                }
                            }
                            _ => {}
                        },
                    );
                    if let Err(e) = res {
                        record_first_err(first_err_ref, e);
                        break;
                    }
                    match is_dir_opt {
                        Some(true) => {
                            out.dirty_inodes.push(ShardData::pack_inode(inum, true));
                            let cnt = out.dir_edges.len() as u32 - edge_start;
                            out.dirty_dir_spans
                                .push((inum, edge_start, cnt, name_start));
                        }
                        Some(false) => {
                            out.dir_edges.truncate(edge_start as usize);
                            out.dir_name_buf.truncate(name_start as usize);
                            out.dirty_inodes.push(ShardData::pack_inode(inum, false));
                            let (estart, elen) = flush_sorted_extents(
                                &mut tmp_exts,
                                &mut out.file_ext_bytenrs,
                                &mut out.file_ext_sectors,
                            );
                            out.dirty_file_spans.push((inum, estart, elen));
                        }
                        None => {
                            out.dir_edges.truncate(edge_start as usize);
                            out.dir_name_buf.truncate(name_start as usize);
                        }
                    }
                }
                out
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    if let Some(err) = first_err.into_inner().unwrap() {
        return Err(err);
    }
    Ok(per_worker)
}
