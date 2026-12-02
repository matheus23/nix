//! Builders that turn scanned `ShardData` / `FetchedDelta` streams into compact CSR `FamilyTree`s.
//!
//! - `build_single_slot_family_fast`: zero-hashmap parallel CSR builder for unsnapshotted 1-slot
//!   families (`/nix/store`, `kache`, `/tmp`, models).
//! - `FamilyBuilder`: temporary dense-`u32` mutable builder for multi-slot snapshotted families
//!   (`/` and `/home`), supporting full scans, chronological `min_transid` delta chains, and
//!   2-sided CoW diffs (for pre-modified/scrubbed snapshots), then freezing into compact CSR.

use std::io;
use std::path::Path;
use std::thread;

use crate::bitset::LocalBits;
use crate::extents::RawExtRef;
use crate::family::{
    FamilyTree, HAS_EXTRA_PARENTS_BIT, INVALID_IDX, MAX_FAMILY_INODES, NESTED_SUBVOL_BIT,
    PARENT_IDX_MASK,
};
use crate::fxhash::{FxHashMap, FxHashSet};
use crate::index::ROOT_DIR_INUM;
use crate::parallel_scan::{FetchedDelta, ShardData, fetch_inodes_batch_parallel};

// ---------------------------------------------------------------------------
// Shared Base-Shard Resolution
// ---------------------------------------------------------------------------

struct ResolvedBaseShard {
    edges: Vec<(u32, u32)>,
    nested_roots: Vec<u64>,
    file_spans: Vec<(u32, u32, u32)>,
}

/// Resolve shard-local directory edges and file extent spans against the family's sorted
/// base `all_inums` slice. Safe to run in parallel across shards.
fn resolve_base_shard(
    shard: &ShardData,
    all_inums: &[u64],
    lo_idx: usize,
    hi_idx: usize,
) -> ResolvedBaseShard {
    let mut edges = Vec::with_capacity(shard.edges.len());
    let mut nested_roots: Vec<u64> = Vec::new();
    let mut dir_cursor = lo_idx;

    for &(dir_inum, target_raw, _name_len) in &shard.edges {
        while dir_cursor < hi_idx && all_inums[dir_cursor] < dir_inum {
            dir_cursor += 1;
        }
        let dir_idx = if dir_cursor < hi_idx && all_inums[dir_cursor] == dir_inum {
            dir_cursor as u32
        } else {
            INVALID_IDX
        };
        let resolved_tgt = if (target_raw >> 63) != 0 {
            let rid = target_raw & !(1u64 << 63);
            if let Some(pos) = nested_roots.iter().position(|&r| r == rid) {
                NESTED_SUBVOL_BIT | (pos as u32)
            } else {
                let pos = nested_roots.len() as u32;
                nested_roots.push(rid);
                NESTED_SUBVOL_BIT | pos
            }
        } else {
            match all_inums.binary_search(&target_raw) {
                Ok(pos) => pos as u32,
                Err(_) => INVALID_IDX,
            }
        };
        edges.push((dir_idx, resolved_tgt));
    }

    let mut file_spans = Vec::with_capacity(shard.file_ext_spans.len());
    let mut file_cursor = lo_idx;
    for &(file_inum, start, len) in &shard.file_ext_spans {
        while file_cursor < hi_idx && all_inums[file_cursor] < file_inum {
            file_cursor += 1;
        }
        if file_cursor < hi_idx && all_inums[file_cursor] == file_inum {
            file_spans.push((file_cursor as u32, start, len));
        }
    }

    ResolvedBaseShard {
        edges,
        nested_roots,
        file_spans,
    }
}

fn resolve_base_shards(
    shards: &[ShardData],
    all_inums: &[u64],
    shard_starts: &[usize],
) -> Vec<ResolvedBaseShard> {
    if shards.len() >= 4 && all_inums.len() >= 50_000 {
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(shards.len());
            for (s_i, shard) in shards.iter().enumerate() {
                let lo = shard_starts[s_i];
                let hi = shard_starts[s_i + 1];
                handles.push(scope.spawn(move || resolve_base_shard(shard, all_inums, lo, hi)));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    } else {
        shards
            .iter()
            .enumerate()
            .map(|(s_i, shard)| {
                resolve_base_shard(shard, all_inums, shard_starts[s_i], shard_starts[s_i + 1])
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Fast Path 1: Zero-Hashmap Parallel CSR Builder for 1-Slot Unsnapshotted Families
// ---------------------------------------------------------------------------

/// Build a 1-slot unsnapshotted family (`/nix/store`, `kache`, `/tmp`, models) directly into
/// compact CSR `FamilyTree` + `Vec<RawExtRef>` with zero hash maps and parallel shard resolution.
pub fn build_single_slot_family_fast(
    fam: &mut FamilyTree,
    mut shards: Vec<ShardData>,
) -> (Vec<RawExtRef>, u64) {
    shards.sort_unstable_by_key(|s| s.shard_idx);

    let total_inodes: usize = shards.iter().map(|s| s.inodes.len()).sum();
    let total_edges: usize = shards.iter().map(|s| s.edges.len()).sum();
    let total_name_bytes: usize = shards.iter().map(|s| s.name_buf.len()).sum();
    let total_ext_refs: usize = shards.iter().map(|s| s.file_ext_bytenrs.len()).sum();
    let inline_bytes: u64 = shards.iter().map(|s| s.inline_bytes).sum();

    // Pass 1: Concatenate strictly-ascending `inodes` directly into `fam.inums` + `is_dir_bits`.
    let mut inums = Vec::with_capacity(total_inodes);
    let mut is_dir_bits = vec![0u64; total_inodes.div_ceil(64)];
    let mut shard_inode_starts = Vec::with_capacity(shards.len() + 1);
    for shard in &shards {
        shard_inode_starts.push(inums.len());
        for &packed in &shard.inodes {
            let (inum, is_dir) = ShardData::unpack_inode(packed);
            let idx = inums.len();
            inums.push(inum);
            if is_dir {
                is_dir_bits[idx >> 6] |= 1u64 << (idx & 63);
            }
        }
    }
    shard_inode_starts.push(inums.len());

    let root_idx = inums
        .binary_search(&ROOT_DIR_INUM)
        .map(|p| p as u32)
        .unwrap_or(INVALID_IDX);

    // Pass 2: Resolve `dir_idx`, `child_idx`, and `file_spans` in parallel across shards.
    let resolved = resolve_base_shards(&shards, &inums, &shard_inode_starts);

    // Pass 3: Assemble contiguous CSR `dir_offsets`, `edge_target`, `edge_name_off`, `name_arena`,
    // `parent_idx`, and `raw_exts` in one linear pass (dropping each shard as we go).
    let fam_id = fam.family_id;
    let mut dir_offsets = vec![0u32; total_inodes + 1];
    let mut edge_target = Vec::with_capacity(total_edges);
    let mut edge_name_off = Vec::with_capacity(total_edges + 1);
    let mut name_arena = Vec::with_capacity(total_name_bytes);
    let mut parent_idx = vec![INVALID_IDX; total_inodes];
    let mut extra_parents: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
    let mut nested_subvol_roots: Vec<u64> = Vec::new();
    let mut raw_exts = Vec::with_capacity(total_ext_refs);

    edge_name_off.push(0);
    let mut cur_dir_cursor = 0usize;

    for (shard, res) in shards.into_iter().zip(resolved.into_iter()) {
        let nested_map: Vec<u32> = res
            .nested_roots
            .into_iter()
            .map(|rid| {
                if let Some(pos) = nested_subvol_roots.iter().position(|&r| r == rid) {
                    NESTED_SUBVOL_BIT | (pos as u32)
                } else {
                    let idx = nested_subvol_roots.len() as u32;
                    nested_subvol_roots.push(rid);
                    NESTED_SUBVOL_BIT | idx
                }
            })
            .collect();

        let mut name_rel = 0usize;
        for ((dir_idx, tgt), &(_, _, name_len)) in res.edges.into_iter().zip(shard.edges.iter()) {
            let nlen = name_len as usize;
            let ns = name_rel;
            let ne = name_rel + nlen;
            name_rel = ne;
            if dir_idx == INVALID_IDX || tgt == INVALID_IDX {
                continue;
            }
            let d = dir_idx as usize;
            let cur_edge_pos = edge_target.len() as u32;
            while cur_dir_cursor <= d {
                dir_offsets[cur_dir_cursor] = cur_edge_pos;
                cur_dir_cursor += 1;
            }
            let final_tgt = if (tgt & NESTED_SUBVOL_BIT) != 0 {
                nested_map[(tgt & !NESTED_SUBVOL_BIT) as usize]
            } else {
                let ci = tgt as usize;
                let raw = parent_idx[ci];
                if raw == INVALID_IDX {
                    parent_idx[ci] = dir_idx;
                } else if (raw & PARENT_IDX_MASK) != dir_idx {
                    parent_idx[ci] = raw | HAS_EXTRA_PARENTS_BIT;
                    let v = extra_parents.entry(tgt).or_default();
                    if !v.contains(&dir_idx) {
                        v.push(dir_idx);
                    }
                }
                tgt
            };
            edge_target.push(final_tgt);
            name_arena.extend_from_slice(&shard.name_buf[ns..ne]);
            edge_name_off.push(name_arena.len() as u32);
        }

        for (file_idx, start, len) in res.file_spans {
            let s = start as usize;
            let e = s + len as usize;
            for i in s..e {
                raw_exts.push(RawExtRef {
                    bytenr: shard.file_ext_bytenrs[i],
                    sectors: shard.file_ext_sectors[i],
                    inode_idx: file_idx,
                    family: fam_id,
                    local_lo: 1,
                    local_hi: 0,
                });
            }
        }
    }

    let final_edge_pos = edge_target.len() as u32;
    while cur_dir_cursor <= total_inodes {
        dir_offsets[cur_dir_cursor] = final_edge_pos;
        cur_dir_cursor += 1;
    }

    fam.sorted_base_len = inums.len();
    fam.inums = inums;
    fam.root_idx = root_idx;
    fam.is_dir_bits = is_dir_bits;
    fam.parent_idx = parent_idx;
    fam.extra_parents = extra_parents;
    fam.dir_offsets = dir_offsets;
    fam.edge_target = edge_target;
    fam.nested_subvol_roots = nested_subvol_roots;
    fam.name_arena = name_arena;
    fam.edge_name_off = edge_name_off;
    // `inode_slots_lo` and `edge_slots_lo` remain empty (0 bytes) for 1-slot families.

    (raw_exts, inline_bytes)
}

// ---------------------------------------------------------------------------
// Fast Path 2: Dense-Inode Mutable Builder for Multi-Slot Families (`/` & `/home`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct BuilderEdge {
    target: u32,
    name_off: u32,
    name_len: u16,
    slots: LocalBits,
}

#[derive(Clone)]
enum BuilderFileExts {
    Empty,
    Single(u64, u32, LocalBits),
    Multi(Vec<(u64, u32, LocalBits)>),
}

impl BuilderFileExts {
    #[inline]
    fn clone_if_trivial(&self) -> Option<Option<(u64, u32, LocalBits)>> {
        match *self {
            Self::Empty => Some(None),
            Self::Single(b, sec, s) => Some(Some((b, sec, s))),
            Self::Multi(_) => None,
        }
    }

    fn clear_mask(&mut self, mask: LocalBits) {
        match self {
            Self::Empty => {}
            Self::Single(_, _, s) => {
                *s = s.and_not(mask);
                if s.is_empty() {
                    *self = Self::Empty;
                }
            }
            Self::Multi(v) => {
                v.retain_mut(|(_, _, s)| {
                    *s = s.and_not(mask);
                    !s.is_empty()
                });
                match v.len() {
                    0 => *self = Self::Empty,
                    1 => {
                        let o = v[0];
                        *self = Self::Single(o.0, o.1, o.2);
                    }
                    _ => {}
                }
            }
        }
    }

    fn copy_bit(&mut self, from: u8, to: u8) {
        match self {
            Self::Empty => {}
            Self::Single(_, _, s) => s.copy_bit(from, to),
            Self::Multi(v) => {
                for (_, _, s) in v {
                    s.copy_bit(from, to);
                }
            }
        }
    }
}

/// Temporary dense-`u32` builder for snapshotted families (`/` and `/home`).
/// Uses flat `name_arena` + plain `Vec`s indexed by `inode_idx` (no per-inode `FxHashMap`,
/// no `Box<str>`) and freezes directly into a compact CSR `FamilyTree` + `Vec<RawExtRef>`.
pub struct FamilyBuilder {
    fam_id: u16,
    inums: Vec<u64>,
    sorted_base_len: usize,
    max_base_inum: u64,
    extra_inum_to_idx: FxHashMap<u64, u32>,
    /// Sparse override table populated only if an inode number is reused with a flipped
    /// `is_dir` type across snapshots.
    reused_inums: FxHashMap<u64, u32>,
    is_dir: Vec<u8>,
    inode_slots: Vec<LocalBits>,
    parent_idx: Vec<u32>,
    extra_parents: FxHashMap<u32, Vec<u32>>,
    /// `dir_slot[inode_idx]` = index into `dir_lists`, or `INVALID_IDX`.
    dir_slot: Vec<u32>,
    dir_lists: Vec<Vec<BuilderEdge>>,
    nested_subvol_roots: Vec<u64>,
    name_arena: Vec<u8>,
    file_exts: Vec<BuilderFileExts>,
}

impl FamilyBuilder {
    pub fn new(fam_id: u16) -> Self {
        Self {
            fam_id,
            inums: Vec::new(),
            sorted_base_len: 0,
            max_base_inum: 0,
            extra_inum_to_idx: FxHashMap::default(),
            reused_inums: FxHashMap::default(),
            is_dir: Vec::new(),
            inode_slots: Vec::new(),
            parent_idx: Vec::new(),
            extra_parents: FxHashMap::default(),
            dir_slot: Vec::new(),
            dir_lists: Vec::new(),
            nested_subvol_roots: Vec::new(),
            name_arena: Vec::new(),
            file_exts: Vec::new(),
        }
    }

    #[inline]
    fn inum_to_idx(&self, inum: u64) -> Option<u32> {
        if !self.reused_inums.is_empty()
            && let Some(&idx) = self.reused_inums.get(&inum)
        {
            return Some(idx);
        }
        if inum <= self.max_base_inum
            && let Ok(pos) = self.inums[..self.sorted_base_len].binary_search(&inum)
        {
            return Some(pos as u32);
        }
        self.extra_inum_to_idx.get(&inum).copied()
    }

    /// Galloping finger-search variant of `inum_to_idx` for ascending `inum` streams.
    #[inline]
    fn inum_to_idx_hint(&self, inum: u64, cursor: &mut usize) -> Option<u32> {
        if !self.reused_inums.is_empty()
            && let Some(&idx) = self.reused_inums.get(&inum)
        {
            return Some(idx);
        }
        if inum <= self.max_base_inum && self.sorted_base_len > 0 {
            let base = &self.inums[..self.sorted_base_len];
            let mut c = (*cursor).min(base.len() - 1);
            if base[c] == inum {
                return Some(c as u32);
            }
            if base[c] < inum {
                let mut step = 1usize;
                while c + step < base.len() && base[c + step] < inum {
                    c += step;
                    step <<= 1;
                }
                let hi = (c + step + 1).min(base.len());
                match base[c..hi].binary_search(&inum) {
                    Ok(off) => {
                        *cursor = c + off;
                        return Some((c + off) as u32);
                    }
                    Err(off) => {
                        *cursor = (c + off).min(base.len() - 1);
                        return self.extra_inum_to_idx.get(&inum).copied();
                    }
                }
            } else {
                match base[..c].binary_search(&inum) {
                    Ok(pos) => {
                        *cursor = pos;
                        return Some(pos as u32);
                    }
                    Err(pos) => {
                        *cursor = pos.min(base.len() - 1);
                        return self.extra_inum_to_idx.get(&inum).copied();
                    }
                }
            }
        }
        self.extra_inum_to_idx.get(&inum).copied()
    }

    #[inline]
    fn push_new_inode(&mut self, inum: u64, is_dir: bool, mask: LocalBits, is_reuse: bool) -> u32 {
        assert!(
            self.inums.len() < MAX_FAMILY_INODES,
            "family builder exceeded dense u32 inode limit"
        );
        let idx = self.inums.len() as u32;
        self.inums.push(inum);
        if is_reuse {
            self.reused_inums.insert(inum, idx);
        } else {
            self.extra_inum_to_idx.insert(inum, idx);
        }
        self.is_dir.push(is_dir as u8);
        self.inode_slots.push(mask);
        self.parent_idx.push(INVALID_IDX);
        self.dir_slot.push(INVALID_IDX);
        self.file_exts.push(BuilderFileExts::Empty);
        idx
    }

    #[inline]
    fn update_or_reuse_inode(&mut self, idx: u32, inum: u64, is_dir: bool, mask: LocalBits) -> u32 {
        let i = idx as usize;
        if (self.is_dir[i] != 0) == is_dir || self.inode_slots[i].is_empty() {
            self.is_dir[i] = is_dir as u8;
            self.inode_slots[i] = self.inode_slots[i].or(mask);
            return idx;
        }
        // Inode number was reused with a different type (dir <-> file): keep historical inode
        // intact for earlier snapshots and allocate a fresh dense index for the new lifetime.
        self.push_new_inode(inum, is_dir, mask, true)
    }

    #[inline]
    fn get_or_insert_inode_hint(
        &mut self,
        inum: u64,
        is_dir: bool,
        mask: LocalBits,
        cursor: &mut usize,
    ) -> u32 {
        if let Some(idx) = self.inum_to_idx_hint(inum, cursor) {
            return self.update_or_reuse_inode(idx, inum, is_dir, mask);
        }
        self.push_new_inode(inum, is_dir, mask, false)
    }

    #[inline]
    fn get_or_insert_inode(&mut self, inum: u64, is_dir: bool, mask: LocalBits) -> u32 {
        if let Some(idx) = self.inum_to_idx(inum) {
            return self.update_or_reuse_inode(idx, inum, is_dir, mask);
        }
        self.push_new_inode(inum, is_dir, mask, false)
    }

    #[inline]
    fn intern_nested(&mut self, rid: u64) -> u32 {
        if let Some(pos) = self.nested_subvol_roots.iter().position(|&r| r == rid) {
            return NESTED_SUBVOL_BIT | (pos as u32);
        }
        let pos = self.nested_subvol_roots.len() as u32;
        self.nested_subvol_roots.push(rid);
        NESTED_SUBVOL_BIT | pos
    }

    #[inline]
    fn add_parent(&mut self, child_idx: u32, parent_dir_idx: u32) {
        let i = child_idx as usize;
        let raw = self.parent_idx[i];
        if raw == INVALID_IDX {
            self.parent_idx[i] = parent_dir_idx;
        } else if (raw & PARENT_IDX_MASK) != parent_dir_idx {
            self.parent_idx[i] = raw | HAS_EXTRA_PARENTS_BIT;
            let v = self.extra_parents.entry(child_idx).or_default();
            if !v.contains(&parent_dir_idx) {
                v.push(parent_dir_idx);
            }
        }
    }

    #[inline]
    fn ensure_dir_list(&mut self, dir_idx: u32) -> usize {
        let di = dir_idx as usize;
        if self.dir_slot[di] == INVALID_IDX {
            let slot = self.dir_lists.len() as u32;
            self.dir_slot[di] = slot;
            self.dir_lists.push(Vec::new());
            slot as usize
        } else {
            self.dir_slot[di] as usize
        }
    }

    #[inline]
    fn push_name(&mut self, bytes: &[u8]) -> (u32, u16) {
        let off = self.name_arena.len() as u32;
        self.name_arena.extend_from_slice(bytes);
        (off, bytes.len() as u16)
    }

    /// Apply the first full scan of a multi-slot family directly from sorted shards (zero hash
    /// map for base inodes, parallel child lookup, `O(1)` edge append).
    pub fn apply_first_full_scan(&mut self, mut shards: Vec<ShardData>, mask: LocalBits) -> u64 {
        shards.sort_unstable_by_key(|s| s.shard_idx);
        let total_inodes: usize = shards.iter().map(|s| s.inodes.len()).sum();
        let total_name_bytes: usize = shards.iter().map(|s| s.name_buf.len()).sum();
        let inline_bytes: u64 = shards.iter().map(|s| s.inline_bytes).sum();

        self.inums.reserve(total_inodes);
        self.is_dir.reserve(total_inodes);
        self.inode_slots.resize(total_inodes, mask);
        self.parent_idx.resize(total_inodes, INVALID_IDX);
        self.dir_slot.resize(total_inodes, INVALID_IDX);
        self.file_exts.resize(total_inodes, BuilderFileExts::Empty);
        self.name_arena.reserve(total_name_bytes);

        let mut shard_starts = Vec::with_capacity(shards.len() + 1);
        for shard in &shards {
            shard_starts.push(self.inums.len());
            for &packed in &shard.inodes {
                let (inum, is_d) = ShardData::unpack_inode(packed);
                self.inums.push(inum);
                self.is_dir.push(is_d as u8);
            }
        }
        shard_starts.push(self.inums.len());
        self.sorted_base_len = self.inums.len();
        self.max_base_inum = self.inums.last().copied().unwrap_or(0);

        let resolved = resolve_base_shards(&shards, &self.inums, &shard_starts);

        for (shard, res) in shards.into_iter().zip(resolved.into_iter()) {
            let nested_map: Vec<u32> = res
                .nested_roots
                .into_iter()
                .map(|rid| self.intern_nested(rid))
                .collect();

            let name_base = self.name_arena.len() as u32;
            self.name_arena.extend_from_slice(&shard.name_buf);

            let mut name_rel = 0u32;
            for ((dir_idx, tgt), &(_, _, name_len)) in res.edges.into_iter().zip(shard.edges.iter())
            {
                let nlen = name_len as u32;
                if dir_idx == INVALID_IDX || tgt == INVALID_IDX {
                    name_rel += nlen;
                    continue;
                }
                let final_tgt = if (tgt & NESTED_SUBVOL_BIT) != 0 {
                    nested_map[(tgt & !NESTED_SUBVOL_BIT) as usize]
                } else {
                    self.add_parent(tgt, dir_idx);
                    tgt
                };
                let dslot = self.ensure_dir_list(dir_idx);
                self.dir_lists[dslot].push(BuilderEdge {
                    target: final_tgt,
                    name_off: name_base + name_rel,
                    name_len,
                    slots: mask,
                });
                name_rel += nlen;
            }

            for (file_idx, start, len) in res.file_spans {
                if len == 0 {
                    continue;
                }
                let s = start as usize;
                let e = s + len as usize;
                if len == 1 {
                    self.file_exts[file_idx as usize] = BuilderFileExts::Single(
                        shard.file_ext_bytenrs[s],
                        shard.file_ext_sectors[s],
                        mask,
                    );
                } else {
                    let v: Vec<(u64, u32, LocalBits)> = (s..e)
                        .map(|k| (shard.file_ext_bytenrs[k], shard.file_ext_sectors[k], mask))
                        .collect();
                    self.file_exts[file_idx as usize] = BuilderFileExts::Multi(v);
                }
            }
        }

        inline_bytes
    }

    /// Apply a subsequent full scan using dense `inode_idx`, sorted base cursor, and `O(N)` merges.
    pub fn apply_subsequent_full_scan(
        &mut self,
        mut shards: Vec<ShardData>,
        mask: LocalBits,
    ) -> u64 {
        shards.sort_unstable_by_key(|s| s.shard_idx);
        let inline_bytes: u64 = shards.iter().map(|s| s.inline_bytes).sum();

        for shard in &shards {
            let mut base_cursor = 0usize;
            for &packed in &shard.inodes {
                let (inum, is_d) = ShardData::unpack_inode(packed);
                while base_cursor < self.sorted_base_len && self.inums[base_cursor] < inum {
                    base_cursor += 1;
                }
                if base_cursor < self.sorted_base_len && self.inums[base_cursor] == inum {
                    self.is_dir[base_cursor] = is_d as u8;
                    self.inode_slots[base_cursor] = self.inode_slots[base_cursor].or(mask);
                } else {
                    self.get_or_insert_inode(inum, is_d, mask);
                }
            }
        }

        for shard in shards {
            let name_buf = &shard.name_buf;
            let mut name_pos = 0usize;
            let mut cur_dir_inum = 0u64;
            let mut batch: Vec<(u32, usize, usize)> = Vec::new();

            for (dir_inum, target_raw, name_len) in shard.edges {
                let nstart = name_pos;
                let nend = name_pos + name_len as usize;
                name_pos = nend;

                if dir_inum != cur_dir_inum {
                    if cur_dir_inum != 0 && !batch.is_empty() {
                        if let Some(dir_idx) = self.inum_to_idx(cur_dir_inum) {
                            self.merge_dir_batch(dir_idx, name_buf, &batch, mask);
                        }
                        batch.clear();
                    }
                    cur_dir_inum = dir_inum;
                }

                let target_u32 = if (target_raw >> 63) != 0 {
                    self.intern_nested(target_raw & !(1u64 << 63))
                } else {
                    match self.inum_to_idx(target_raw) {
                        Some(c) => c,
                        None => self.get_or_insert_inode(target_raw, false, LocalBits::EMPTY),
                    }
                };
                batch.push((target_u32, nstart, nend));
            }
            if cur_dir_inum != 0 && !batch.is_empty() {
                if let Some(dir_idx) = self.inum_to_idx(cur_dir_inum) {
                    self.merge_dir_batch(dir_idx, name_buf, &batch, mask);
                }
            }

            let mut base_cursor = 0usize;
            for (file_inum, start, len) in shard.file_ext_spans {
                if len == 0 {
                    continue;
                }
                while base_cursor < self.sorted_base_len && self.inums[base_cursor] < file_inum {
                    base_cursor += 1;
                }
                let file_idx = if base_cursor < self.sorted_base_len
                    && self.inums[base_cursor] == file_inum
                {
                    base_cursor as u32
                } else if let Some(idx) = self.inum_to_idx(file_inum) {
                    idx
                } else {
                    continue;
                };
                let s = start as usize;
                let e = s + len as usize;
                self.merge_file_exts_add(
                    file_idx,
                    &shard.file_ext_bytenrs[s..e],
                    &shard.file_ext_sectors[s..e],
                    mask,
                );
            }
        }

        inline_bytes
    }

    pub fn inherit_local_slot(&mut self, from: u8, to: u8) {
        for s in &mut self.inode_slots {
            s.copy_bit(from, to);
        }
        for edges in &mut self.dir_lists {
            for e in edges {
                e.slots.copy_bit(from, to);
            }
        }
        for fe in &mut self.file_exts {
            fe.copy_bit(from, to);
        }
    }

    /// Apply pre-fetched shards of a normal forward `min_transid` snapshot delta.
    pub fn apply_delta_shards(
        &mut self,
        check_local: u8,
        mutate_mask: LocalBits,
        shards: Vec<FetchedDelta>,
    ) -> (usize, usize) {
        self.apply_delta_core(None, check_local, mutate_mask, shards)
            .expect("one-sided delta apply cannot fail with I/O error")
    }

    /// Apply pre-fetched shards of a 2-sided CoW diff for a pre-modified (e.g. scrubbed)
    /// snapshot `s_tree_id` that inherited base snapshot `B`. Any subtrees deleted in `B`
    /// after `S` branched off are discovered in Step 2A and fetched via parallel BFS.
    pub fn apply_two_sided_delta_shards(
        &mut self,
        proxy_socket: &Path,
        s_tree_id: u64,
        check_local: u8,
        mutate_mask: LocalBits,
        shards: Vec<FetchedDelta>,
    ) -> io::Result<(usize, usize)> {
        self.apply_delta_core(Some((proxy_socket, s_tree_id)), check_local, mutate_mask, shards)
    }

    /// Unified delta reconciler for both forward deltas (`two_sided = None`) and 2-sided
    /// CoW diffs (`two_sided = Some((proxy_socket, s_tree_id))`).
    fn apply_delta_core(
        &mut self,
        two_sided: Option<(&Path, u64)>,
        check_local: u8,
        mutate_mask: LocalBits,
        shards: Vec<FetchedDelta>,
    ) -> io::Result<(usize, usize)> {
        let mut dirty_dirs_count = 0usize;
        let mut dirty_files_count = 0usize;
        let mut maybe_orphaned: Vec<u32> = Vec::new();
        let mut batch: Vec<(u32, usize, usize)> = Vec::new();
        let mut all_file_deltas: Vec<FetchedDelta> = Vec::with_capacity(shards.len());
        let mut fetched_missing: FxHashSet<u64> = FxHashSet::default();

        let mut wave = shards;
        while !wave.is_empty() {
            // Step 1: Register dirty inodes for this wave.
            for delta in &wave {
                dirty_dirs_count += delta.dirty_dir_spans.len();
                dirty_files_count += delta.dirty_file_spans.len();
                let mut cur = 0usize;
                for &packed in &delta.dirty_inodes {
                    let (inum, is_dir) = ShardData::unpack_inode(packed);
                    self.get_or_insert_inode_hint(inum, is_dir, mutate_mask, &mut cur);
                }
            }

            // Step 2A: Reconcile dirty directories across the wave before orphan cascade.
            let mut missing_inums: Vec<u64> = Vec::new();
            let mut cur_set: FxHashSet<(u32, &[u8])> = FxHashSet::default();
            for delta in &wave {
                let name_buf = &delta.dir_name_buf;
                let mut dir_cur = 0usize;
                for &(dir_inum, edge_start, edge_count, name_start) in &delta.dirty_dir_spans {
                    let dir_idx =
                        self.get_or_insert_inode_hint(dir_inum, true, mutate_mask, &mut dir_cur);
                    batch.clear();
                    batch.reserve(edge_count as usize);

                    let es = edge_start as usize;
                    let ee = es + edge_count as usize;
                    let mut npos = name_start as usize;
                    for &(target_raw, nlen) in &delta.dir_edges[es..ee] {
                        let ns = npos;
                        let ne = npos + nlen as usize;
                        npos = ne;
                        let t_u32 = if (target_raw >> 63) != 0 {
                            self.intern_nested(target_raw & !(1u64 << 63))
                        } else {
                            let existing = self.inum_to_idx(target_raw);
                            if two_sided.is_some() {
                                let active_in_s = existing.is_some_and(|ci| {
                                    self.inode_slots[ci as usize].has(check_local)
                                });
                                if !active_in_s && fetched_missing.insert(target_raw) {
                                    missing_inums.push(target_raw);
                                }
                            }
                            match existing {
                                Some(ci) => ci,
                                None => {
                                    self.get_or_insert_inode(target_raw, false, LocalBits::EMPTY)
                                }
                            }
                        };
                        batch.push((t_u32, ns, ne));
                    }

                    self.reconcile_dir_removals(
                        dir_idx,
                        check_local,
                        mutate_mask,
                        name_buf,
                        &batch,
                        &mut cur_set,
                        &mut maybe_orphaned,
                    );
                    self.merge_dir_batch(dir_idx, name_buf, &batch, mutate_mask);
                }
            }
            drop(cur_set);
            all_file_deltas.extend(wave);

            match two_sided {
                Some((proxy_socket, s_tree_id)) if !missing_inums.is_empty() => {
                    wave = fetch_inodes_batch_parallel(proxy_socket, s_tree_id, &missing_inums)?;
                }
                _ => break,
            }
        }

        // Step 2B: Cascade-remove orphaned inodes (zero active incoming edges in `check_local`).
        self.cascade_orphans(check_local, mutate_mask, &mut maybe_orphaned);

        // Step 3: Reconcile dirty files with O(E) sorted two-pointer merge.
        for delta in all_file_deltas {
            let mut fcur = 0usize;
            for (file_inum, start, len) in delta.dirty_file_spans {
                let Some(file_idx) = self.inum_to_idx_hint(file_inum, &mut fcur) else {
                    continue;
                };
                let fi = file_idx as usize;
                if self.is_dir[fi] != 0 || !self.inode_slots[fi].has(check_local) {
                    continue;
                }
                let s = start as usize;
                let e = s + len as usize;
                self.reconcile_file_exts_delta(
                    file_idx,
                    check_local,
                    mutate_mask,
                    &delta.file_ext_bytenrs[s..e],
                    &delta.file_ext_sectors[s..e],
                );
            }
        }

        Ok((dirty_dirs_count, dirty_files_count))
    }

    #[allow(clippy::too_many_arguments)]
    fn reconcile_dir_removals<'a>(
        &mut self,
        dir_idx: u32,
        check_local: u8,
        mutate_mask: LocalBits,
        name_buf: &'a [u8],
        batch: &[(u32, usize, usize)],
        cur_set: &mut FxHashSet<(u32, &'a [u8])>,
        maybe_orphaned: &mut Vec<u32>,
    ) {
        let dslot = self.dir_slot[dir_idx as usize];
        if dslot == INVALID_IDX {
            return;
        }
        let arena = &self.name_arena;
        let edges = &mut self.dir_lists[dslot as usize];
        if batch.len() <= 24 && edges.len() <= 24 {
            for e in edges.iter_mut() {
                if e.slots.has(check_local) {
                    let ebytes =
                        &arena[e.name_off as usize..e.name_off as usize + e.name_len as usize];
                    let still_here = batch
                        .iter()
                        .any(|&(t, ns, ne)| t == e.target && &name_buf[ns..ne] == ebytes);
                    if !still_here {
                        e.slots = e.slots.and_not(mutate_mask);
                        if (e.target & NESTED_SUBVOL_BIT) == 0 {
                            maybe_orphaned.push(e.target);
                        }
                    }
                }
            }
        } else {
            cur_set.clear();
            cur_set.reserve(batch.len());
            for &(t, ns, ne) in batch {
                cur_set.insert((t, &name_buf[ns..ne]));
            }
            for e in edges.iter_mut() {
                if e.slots.has(check_local) {
                    let ebytes =
                        &arena[e.name_off as usize..e.name_off as usize + e.name_len as usize];
                    if !cur_set.contains(&(e.target, ebytes)) {
                        e.slots = e.slots.and_not(mutate_mask);
                        if (e.target & NESTED_SUBVOL_BIT) == 0 {
                            maybe_orphaned.push(e.target);
                        }
                    }
                }
            }
        }
        edges.retain(|e| !e.slots.is_empty());
    }

    fn cascade_orphans(
        &mut self,
        check_local: u8,
        mutate_mask: LocalBits,
        maybe_orphaned: &mut Vec<u32>,
    ) {
        let root_idx = self.inum_to_idx(ROOT_DIR_INUM).unwrap_or(INVALID_IDX);
        // Only insert into `orphaned_set` AFTER confirming zero active parents, so a hardlinked
        // inode whose two parent directories are both deleted in the same delta is re-checked
        // after the second parent is removed!
        let mut orphaned_set: FxHashSet<u32> = FxHashSet::default();
        let mut large_dir_active: FxHashMap<u32, FxHashSet<u32>> = FxHashMap::default();
        while let Some(idx) = maybe_orphaned.pop() {
            if idx == root_idx || orphaned_set.contains(&idx) {
                continue;
            }
            if self.has_active_parent_in_local(idx, check_local, &mut large_dir_active) {
                continue;
            }
            orphaned_set.insert(idx);
            let i = idx as usize;
            let was_dir = self.is_dir[i] != 0;
            self.inode_slots[i] = self.inode_slots[i].and_not(mutate_mask);
            self.file_exts[i].clear_mask(mutate_mask);

            if was_dir {
                let dslot = self.dir_slot[i];
                if dslot != INVALID_IDX {
                    large_dir_active.remove(&idx);
                    let edges = &mut self.dir_lists[dslot as usize];
                    for e in edges.iter_mut() {
                        if e.slots.has(check_local) {
                            e.slots = e.slots.and_not(mutate_mask);
                            if (e.target & NESTED_SUBVOL_BIT) == 0 {
                                maybe_orphaned.push(e.target);
                            }
                        }
                    }
                    edges.retain(|e| !e.slots.is_empty());
                }
            }
        }
    }

    fn merge_dir_batch(
        &mut self,
        dir_idx: u32,
        src_name_buf: &[u8],
        batch: &[(u32, usize, usize)],
        mask: LocalBits,
    ) {
        let dslot = self.ensure_dir_list(dir_idx);
        if self.dir_lists[dslot].is_empty() {
            self.dir_lists[dslot].reserve(batch.len());
            for &(target, ns, ne) in batch {
                if (target & NESTED_SUBVOL_BIT) == 0 {
                    self.add_parent(target, dir_idx);
                }
                let (name_off, name_len) = self.push_name(&src_name_buf[ns..ne]);
                self.dir_lists[dslot].push(BuilderEdge {
                    target,
                    name_off,
                    name_len,
                    slots: mask,
                });
            }
            return;
        }

        if self.dir_lists[dslot].len() <= 24 && batch.len() <= 24 {
            for &(target, ns, ne) in batch {
                if (target & NESTED_SUBVOL_BIT) == 0 {
                    self.add_parent(target, dir_idx);
                }
                let nbytes = &src_name_buf[ns..ne];
                let mut found = None;
                for (i, e) in self.dir_lists[dslot].iter().enumerate() {
                    if e.target == target
                        && &self.name_arena
                            [e.name_off as usize..e.name_off as usize + e.name_len as usize]
                            == nbytes
                    {
                        found = Some(i);
                        break;
                    }
                }
                if let Some(i) = found {
                    self.dir_lists[dslot][i].slots = self.dir_lists[dslot][i].slots.or(mask);
                } else {
                    let (name_off, name_len) = self.push_name(nbytes);
                    self.dir_lists[dslot].push(BuilderEdge {
                        target,
                        name_off,
                        name_len,
                        slots: mask,
                    });
                }
            }
            return;
        }

        // O(N) hash-indexed merge keyed by `target: u32` with zero per-entry `Vec` allocs for
        // unique targets and O(1) bucket lookup for same-directory hardlink duplicates.
        let mut by_target: FxHashMap<u32, u32> =
            FxHashMap::with_capacity_and_hasher(self.dir_lists[dslot].len(), Default::default());
        let mut dup_targets: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        for (i, e) in self.dir_lists[dslot].iter().enumerate() {
            let idx = i as u32;
            match by_target.entry(e.target) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert(idx);
                }
                std::collections::hash_map::Entry::Occupied(mut o) => {
                    let prev = *o.get();
                    if prev != INVALID_IDX {
                        dup_targets.entry(e.target).or_default().push(prev);
                        *o.get_mut() = INVALID_IDX;
                    }
                    dup_targets.entry(e.target).or_default().push(idx);
                }
            }
        }
        for &(target, ns, ne) in batch {
            if (target & NESTED_SUBVOL_BIT) == 0 {
                self.add_parent(target, dir_idx);
            }
            let nbytes = &src_name_buf[ns..ne];
            let mut found = None;
            if let Some(&slot_or_dup) = by_target.get(&target) {
                if slot_or_dup != INVALID_IDX {
                    let e = self.dir_lists[dslot][slot_or_dup as usize];
                    if &self.name_arena
                        [e.name_off as usize..e.name_off as usize + e.name_len as usize]
                        == nbytes
                    {
                        found = Some(slot_or_dup as usize);
                    }
                } else if let Some(indices) = dup_targets.get(&target) {
                    for &idx in indices {
                        let e = self.dir_lists[dslot][idx as usize];
                        if &self.name_arena
                            [e.name_off as usize..e.name_off as usize + e.name_len as usize]
                            == nbytes
                        {
                            found = Some(idx as usize);
                            break;
                        }
                    }
                }
            }
            if let Some(i) = found {
                self.dir_lists[dslot][i].slots = self.dir_lists[dslot][i].slots.or(mask);
            } else {
                let (name_off, name_len) = self.push_name(nbytes);
                let new_i = self.dir_lists[dslot].len() as u32;
                match by_target.entry(target) {
                    std::collections::hash_map::Entry::Vacant(v) => {
                        v.insert(new_i);
                    }
                    std::collections::hash_map::Entry::Occupied(mut o) => {
                        let prev = *o.get();
                        if prev != INVALID_IDX {
                            dup_targets.entry(target).or_default().push(prev);
                            *o.get_mut() = INVALID_IDX;
                        }
                        dup_targets.entry(target).or_default().push(new_i);
                    }
                }
                self.dir_lists[dslot].push(BuilderEdge {
                    target,
                    name_off,
                    name_len,
                    slots: mask,
                });
            }
        }
    }

    fn has_active_parent_in_local(
        &self,
        child_idx: u32,
        check_local: u8,
        large_dir_active: &mut FxHashMap<u32, FxHashSet<u32>>,
    ) -> bool {
        let check_one = |p: u32,
                         dir_slot: &[u32],
                         dir_lists: &[Vec<BuilderEdge>],
                         large: &mut FxHashMap<u32, FxHashSet<u32>>|
         -> bool {
            let dslot = dir_slot[p as usize];
            if dslot == INVALID_IDX {
                return false;
            }
            let edges = &dir_lists[dslot as usize];
            if edges.len() <= 32 {
                edges
                    .iter()
                    .any(|e| e.target == child_idx && e.slots.has(check_local))
            } else {
                let set = large.entry(p).or_insert_with(|| {
                    edges
                        .iter()
                        .filter_map(|e| {
                            if (e.target & NESTED_SUBVOL_BIT) == 0 && e.slots.has(check_local) {
                                Some(e.target)
                            } else {
                                None
                            }
                        })
                        .collect()
                });
                set.contains(&child_idx)
            }
        };

        let raw0 = self.parent_idx[child_idx as usize];
        if raw0 != INVALID_IDX {
            let p0 = raw0 & PARENT_IDX_MASK;
            if check_one(p0, &self.dir_slot, &self.dir_lists, large_dir_active) {
                return true;
            }
            if (raw0 & HAS_EXTRA_PARENTS_BIT) != 0
                && let Some(extra) = self.extra_parents.get(&child_idx)
            {
                for &p in extra {
                    if check_one(p, &self.dir_slot, &self.dir_lists, large_dir_active) {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn merge_file_exts_add(
        &mut self,
        file_idx: u32,
        new_bytenrs: &[u64],
        new_sectors: &[u32],
        mask: LocalBits,
    ) {
        let slot = &mut self.file_exts[file_idx as usize];
        let old = std::mem::replace(slot, BuilderFileExts::Empty);
        let old_vec: Vec<(u64, u32, LocalBits)> = match old {
            BuilderFileExts::Empty => {
                *slot = match new_bytenrs.len() {
                    0 => BuilderFileExts::Empty,
                    1 => BuilderFileExts::Single(new_bytenrs[0], new_sectors[0], mask),
                    _ => BuilderFileExts::Multi(
                        new_bytenrs
                            .iter()
                            .zip(new_sectors.iter())
                            .map(|(&b, &sec)| (b, sec, mask))
                            .collect(),
                    ),
                };
                return;
            }
            BuilderFileExts::Single(b, sec, s) => vec![(b, sec, s)],
            BuilderFileExts::Multi(mut v) => {
                if !v.is_sorted_by_key(|&(b, _, _)| b) {
                    v.sort_unstable_by_key(|&(b, _, _)| b);
                }
                v
            }
        };

        let mut merged = Vec::with_capacity(old_vec.len().max(new_bytenrs.len()));
        let (mut i, mut j) = (0, 0);
        while i < old_vec.len() && j < new_bytenrs.len() {
            let (ob, osec, obits) = old_vec[i];
            let nb = new_bytenrs[j];
            let nsec = new_sectors[j];
            if ob < nb {
                merged.push((ob, osec, obits));
                i += 1;
            } else if ob == nb {
                merged.push((ob, if osec != 0 { osec } else { nsec }, obits.or(mask)));
                i += 1;
                j += 1;
            } else {
                merged.push((nb, nsec, mask));
                j += 1;
            }
        }
        merged.extend_from_slice(&old_vec[i..]);
        while j < new_bytenrs.len() {
            merged.push((new_bytenrs[j], new_sectors[j], mask));
            j += 1;
        }
        *slot = match merged.len() {
            0 => BuilderFileExts::Empty,
            1 => BuilderFileExts::Single(merged[0].0, merged[0].1, merged[0].2),
            _ => BuilderFileExts::Multi(merged),
        };
    }

    fn reconcile_file_exts_delta(
        &mut self,
        file_idx: u32,
        check_local: u8,
        mutate_mask: LocalBits,
        new_bytenrs: &[u64],
        new_sectors: &[u32],
    ) {
        let slot = &mut self.file_exts[file_idx as usize];

        // Zero-allocation fast paths for the ~90% common case (0 or 1 extent).
        match (slot.clone_if_trivial(), new_bytenrs.len()) {
            (Some(None), 0) => return,
            (Some(None), 1) => {
                *slot = BuilderFileExts::Single(new_bytenrs[0], new_sectors[0], mutate_mask);
                return;
            }
            (Some(Some((ob, osec, mut obits))), 0) => {
                if obits.has(check_local) {
                    obits = obits.and_not(mutate_mask);
                }
                *slot = if obits.is_empty() {
                    BuilderFileExts::Empty
                } else {
                    BuilderFileExts::Single(ob, osec, obits)
                };
                return;
            }
            (Some(Some((ob, osec, mut obits))), 1) => {
                let nb = new_bytenrs[0];
                let nsec = new_sectors[0];
                if ob == nb {
                    *slot = BuilderFileExts::Single(
                        ob,
                        if osec != 0 { osec } else { nsec },
                        obits.or(mutate_mask),
                    );
                    return;
                }
                if obits.has(check_local) {
                    obits = obits.and_not(mutate_mask);
                }
                if obits.is_empty() {
                    *slot = BuilderFileExts::Single(nb, nsec, mutate_mask);
                    return;
                }
                let pair = if ob < nb {
                    vec![(ob, osec, obits), (nb, nsec, mutate_mask)]
                } else {
                    vec![(nb, nsec, mutate_mask), (ob, osec, obits)]
                };
                *slot = BuilderFileExts::Multi(pair);
                return;
            }
            _ => {}
        }

        let old = std::mem::replace(slot, BuilderFileExts::Empty);
        let old_vec: Vec<(u64, u32, LocalBits)> = match old {
            BuilderFileExts::Empty => Vec::new(),
            BuilderFileExts::Single(b, sec, s) => vec![(b, sec, s)],
            BuilderFileExts::Multi(mut v) => {
                if !v.is_sorted_by_key(|&(b, _, _)| b) {
                    v.sort_unstable_by_key(|&(b, _, _)| b);
                }
                v
            }
        };

        let mut merged = Vec::with_capacity(old_vec.len().max(new_bytenrs.len()));
        let (mut i, mut j) = (0, 0);
        while i < old_vec.len() && j < new_bytenrs.len() {
            let (ob, osec, mut obits) = old_vec[i];
            let nb = new_bytenrs[j];
            let nsec = new_sectors[j];
            if ob < nb {
                if obits.has(check_local) {
                    obits = obits.and_not(mutate_mask);
                }
                if !obits.is_empty() {
                    merged.push((ob, osec, obits));
                }
                i += 1;
            } else if ob == nb {
                obits = obits.or(mutate_mask);
                merged.push((ob, if osec != 0 { osec } else { nsec }, obits));
                i += 1;
                j += 1;
            } else {
                merged.push((nb, nsec, mutate_mask));
                j += 1;
            }
        }
        while i < old_vec.len() {
            let (ob, osec, mut obits) = old_vec[i];
            if obits.has(check_local) {
                obits = obits.and_not(mutate_mask);
            }
            if !obits.is_empty() {
                merged.push((ob, osec, obits));
            }
            i += 1;
        }
        while j < new_bytenrs.len() {
            merged.push((new_bytenrs[j], new_sectors[j], mutate_mask));
            j += 1;
        }
        *slot = match merged.len() {
            0 => BuilderFileExts::Empty,
            1 => BuilderFileExts::Single(merged[0].0, merged[0].1, merged[0].2),
            _ => BuilderFileExts::Multi(merged),
        };
    }

    /// Freeze this `FamilyBuilder` into compact CSR `FamilyTree` + `Vec<RawExtRef>`,
    /// dropping all temporary `dir_lists` and `file_exts` immediately.
    pub fn freeze_into(self, fam: &mut FamilyTree) -> Vec<RawExtRef> {
        let num_inodes = self.inums.len();
        let needs_hi = fam.local_to_global.len() > 64;

        let mut is_dir_bits = vec![0u64; num_inodes.div_ceil(64)];
        for (i, &d) in self.is_dir.iter().enumerate() {
            if d != 0 {
                is_dir_bits[i >> 6] |= 1u64 << (i & 63);
            }
        }

        let mut inode_slots_lo = Vec::with_capacity(num_inodes);
        let mut inode_slots_hi = if needs_hi {
            Vec::with_capacity(num_inodes)
        } else {
            Vec::new()
        };
        for s in &self.inode_slots {
            inode_slots_lo.push(s.lo);
            if needs_hi {
                inode_slots_hi.push(s.hi);
            }
        }

        let total_edges: usize = self
            .dir_lists
            .iter()
            .map(|v| v.iter().filter(|e| !e.slots.is_empty()).count())
            .sum();
        let total_name_bytes: usize = self
            .dir_lists
            .iter()
            .flat_map(|v| v.iter())
            .filter(|e| !e.slots.is_empty())
            .map(|e| e.name_len as usize)
            .sum();

        let mut dir_offsets = Vec::with_capacity(num_inodes + 1);
        let mut edge_target = Vec::with_capacity(total_edges);
        let mut edge_name_off = Vec::with_capacity(total_edges + 1);
        let mut compact_names = Vec::with_capacity(total_name_bytes);
        let mut edge_slots_lo = Vec::with_capacity(total_edges);
        let mut edge_slots_hi = if needs_hi {
            Vec::with_capacity(total_edges)
        } else {
            Vec::new()
        };

        edge_name_off.push(0);
        for i in 0..num_inodes {
            dir_offsets.push(edge_target.len() as u32);
            let dslot = self.dir_slot[i];
            if dslot != INVALID_IDX {
                for e in &self.dir_lists[dslot as usize] {
                    if e.slots.is_empty() {
                        continue;
                    }
                    edge_target.push(e.target);
                    let ns = e.name_off as usize;
                    let ne = ns + e.name_len as usize;
                    compact_names.extend_from_slice(&self.name_arena[ns..ne]);
                    edge_name_off.push(compact_names.len() as u32);
                    edge_slots_lo.push(e.slots.lo);
                    if needs_hi {
                        edge_slots_hi.push(e.slots.hi);
                    }
                }
            }
        }
        dir_offsets.push(edge_target.len() as u32);

        let mut raw_exts = Vec::new();
        let fam_id = self.fam_id;
        for (i, fe) in self.file_exts.into_iter().enumerate() {
            let ino_idx = i as u32;
            match fe {
                BuilderFileExts::Empty => {}
                BuilderFileExts::Single(b, sec, s) => {
                    if !s.is_empty() {
                        raw_exts.push(RawExtRef {
                            bytenr: b,
                            sectors: sec,
                            inode_idx: ino_idx,
                            family: fam_id,
                            local_lo: s.lo,
                            local_hi: s.hi,
                        });
                    }
                }
                BuilderFileExts::Multi(v) => {
                    for (b, sec, s) in v {
                        if !s.is_empty() {
                            raw_exts.push(RawExtRef {
                                bytenr: b,
                                sectors: sec,
                                inode_idx: ino_idx,
                                family: fam_id,
                                local_lo: s.lo,
                                local_hi: s.hi,
                            });
                        }
                    }
                }
            }
        }

        let root_idx =
            if let Ok(pos) = self.inums[..self.sorted_base_len].binary_search(&ROOT_DIR_INUM) {
                pos as u32
            } else {
                self.extra_inum_to_idx
                    .get(&ROOT_DIR_INUM)
                    .copied()
                    .unwrap_or(INVALID_IDX)
            };

        fam.inums = self.inums;
        fam.inums.shrink_to_fit();
        fam.sorted_base_len = self.sorted_base_len;
        fam.extra_inum_to_idx = self.extra_inum_to_idx;
        fam.extra_inum_to_idx.shrink_to_fit();
        fam.reused_inums = self.reused_inums;
        fam.root_idx = root_idx;
        fam.is_dir_bits = is_dir_bits;
        fam.parent_idx = self.parent_idx;
        fam.parent_idx.shrink_to_fit();
        fam.extra_parents = self.extra_parents;
        fam.inode_slots_lo = inode_slots_lo;
        fam.inode_slots_hi = inode_slots_hi;
        fam.dir_offsets = dir_offsets;
        fam.edge_target = edge_target;
        fam.nested_subvol_roots = self.nested_subvol_roots;
        fam.name_arena = compact_names;
        fam.edge_name_off = edge_name_off;
        fam.edge_slots_lo = edge_slots_lo;
        fam.edge_slots_hi = edge_slots_hi;

        raw_exts
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extents::ExtentTable;

    fn make_shard(
        shard_idx: usize,
        inodes: &[(u64, bool)],
        edges: &[(u64, u64, &str)],
        file_exts: &[(u64, &[(u64, u32)])],
    ) -> ShardData {
        let mut s = ShardData {
            shard_idx,
            ..Default::default()
        };
        for &(inum, is_dir) in inodes {
            s.inodes.push(ShardData::pack_inode(inum, is_dir));
        }
        for &(dir, tgt, name) in edges {
            s.name_buf.extend_from_slice(name.as_bytes());
            s.edges.push((dir, tgt, name.len() as u16));
        }
        for &(finum, exts) in file_exts {
            let start = s.file_ext_bytenrs.len() as u32;
            for &(b, sec) in exts {
                s.file_ext_bytenrs.push(b);
                s.file_ext_sectors.push(sec);
            }
            s.file_ext_spans.push((finum, start, exts.len() as u32));
        }
        s
    }

    fn make_delta(
        dirty_inodes: &[(u64, bool)],
        dirty_dirs: &[(u64, &[(u64, &str)])],
        dirty_files: &[(u64, &[(u64, u32)])],
    ) -> FetchedDelta {
        let mut d = FetchedDelta::default();
        for &(inum, is_dir) in dirty_inodes {
            d.dirty_inodes.push(ShardData::pack_inode(inum, is_dir));
        }
        for &(dir, entries) in dirty_dirs {
            let es = d.dir_edges.len() as u32;
            let ns = d.dir_name_buf.len() as u32;
            for &(tgt, name) in entries {
                d.dir_name_buf.extend_from_slice(name.as_bytes());
                d.dir_edges.push((tgt, name.len() as u16));
            }
            d.dirty_dir_spans
                .push((dir, es, entries.len() as u32, ns));
        }
        for &(finum, exts) in dirty_files {
            let start = d.file_ext_bytenrs.len() as u32;
            for &(b, sec) in exts {
                d.file_ext_bytenrs.push(b);
                d.file_ext_sectors.push(sec);
            }
            d.dirty_file_spans.push((finum, start, exts.len() as u32));
        }
        d
    }

    #[test]
    fn single_slot_fast_builder_produces_zero_slot_vec_csr() {
        let mut fam = FamilyTree::new_empty(0, "/nix/store".to_string());
        fam.register_local_slot(0).unwrap();
        let s0 = make_shard(
            0,
            &[(256, true), (300, true)],
            &[
                (256, 300, "pkg"),
                (256, 999 | (1u64 << 63), "nested"),
                // DIR_INDEX items have objectid = dir_inum (300), so they live in s0 while
                // targeting child inode 400 in s1 (cross-shard child reference).
                (300, 400, "bin"),
            ],
            &[],
        );
        let s1 = make_shard(
            1,
            &[(400, false)],
            &[],
            &[(400, &[(4096 * 10, 4), (4096 * 20, 8)])],
        );
        // Deliberately pass shards out of order to verify sorting.
        let (raw_exts, _) = build_single_slot_family_fast(&mut fam, vec![s1, s0]);

        assert!(fam.inode_slots_lo.is_empty());
        assert!(fam.edge_slots_lo.is_empty());
        assert_eq!(fam.num_inodes(), 3);
        assert_eq!(fam.root_idx, 0);
        assert_eq!(fam.nested_subvol_roots, vec![999]);
        assert_eq!(raw_exts.len(), 2);

        let f_idx = fam.inum_to_idx(400).unwrap();
        let d_idx = fam.inum_to_idx(300).unwrap();
        assert_eq!(fam.primary_parent(f_idx), Some((d_idx, false)));
    }

    #[test]
    fn family_builder_delta_handles_rename_hardlink_orphan_cascade_and_extent_reconcile() {
        // Local slots: 0 = snap0, 1 = snap1, 2 = live.
        let mut fam = FamilyTree::new_empty(0, "/home".to_string());
        fam.register_local_slot(0).unwrap();
        fam.register_local_slot(1).unwrap();
        fam.register_local_slot(2).unwrap();

        let all = LocalBits::single(0)
            .or(LocalBits::single(1))
            .or(LocalBits::single(2));
        let tail1 = LocalBits::single(1).or(LocalBits::single(2));
        let live = LocalBits::single(2);

        // Base snapshot 0:
        //   /dirA/moved.bin (inum 400, ext 1000)
        //   /dirA/hl_a      (inum 401, ext 1001)
        //   /dirB/hl_b      (inum 401, ext 1001)
        //   /doomed/sub/old (inum 302 -> 303 -> 402, ext 1002)
        //   /mutated.bin    (inum 403, ext 1003)
        let base = make_shard(
            0,
            &[
                (256, true),
                (300, true),
                (301, true),
                (302, true),
                (303, true),
                (400, false),
                (401, false),
                (402, false),
                (403, false),
            ],
            &[
                (256, 300, "dirA"),
                (256, 301, "dirB"),
                (256, 302, "doomed"),
                (256, 403, "mutated.bin"),
                (300, 400, "moved.bin"),
                (300, 401, "hl_a"),
                (301, 401, "hl_b"),
                (302, 303, "sub"),
                (303, 402, "old"),
            ],
            &[
                (400, &[(4096 * 1000, 10)]),
                (401, &[(4096 * 1001, 5)]),
                (402, &[(4096 * 1002, 20)]),
                (403, &[(4096 * 1003, 7)]),
            ],
        );

        let mut b = FamilyBuilder::new(0);
        b.apply_first_full_scan(vec![base], all);

        // Delta 1 (applies to tail1 = {1, 2}):
        //   - Rename /dirA/moved.bin -> /dirB/moved.bin (must NOT orphan inum 400!)
        //   - Unlink /dirA/hl_a (inum 401 survives via /dirB/hl_b!)
        //   - Delete /doomed from root (must cascade-orphan 302, 303, 402 + ext 1002!)
        //   - Replace /mutated.bin extent 1003 -> 1004 + 1005
        let d1 = make_delta(
            &[(256, true), (300, true), (301, true), (403, false)],
            &[
                (256, &[(300, "dirA"), (301, "dirB"), (403, "mutated.bin")]),
                (300, &[]),
                (301, &[(401, "hl_b"), (400, "moved.bin")]),
            ],
            &[(403, &[(4096 * 1004, 3), (4096 * 1005, 4)])],
        );
        b.apply_delta_shards(1, tail1, vec![d1]);

        // Delta 2 (applies to live = {2}):
        //   - Truncate /mutated.bin to 0 extents (Multi -> Empty for live, stays on snap1)
        let d2 = make_delta(&[(403, false)], &[], &[(403, &[])]);
        b.apply_delta_shards(2, live, vec![d2]);

        let raw_exts = b.freeze_into(&mut fam);
        let mut families = vec![fam];
        let table = ExtentTable::build_parallel(vec![raw_exts], &mut families).unwrap();
        let fam = &families[0];

        // inum 400 (renamed): alive in all 3 slots, extent 1000 in all 3 slots!
        let i400 = fam.inum_to_idx(400).unwrap();
        assert_eq!(fam.inode_local_bits(i400), all);
        let e1000 = table.bytenr_to_id(4096 * 1000).unwrap();
        let mut mask1000 = LocalBits::EMPTY;
        table.for_each_ref(e1000, |_, _, lb| mask1000 = mask1000.or(lb));
        assert_eq!(mask1000, all);

        // inum 401 (hardlink survived): alive in all 3 slots!
        let i401 = fam.inum_to_idx(401).unwrap();
        assert_eq!(fam.inode_local_bits(i401), all);

        // inum 302, 303, 402 (cascade-orphaned in delta 1): only in snap0!
        for inum in [302, 303, 402] {
            let idx = fam.inum_to_idx(inum).unwrap();
            assert_eq!(fam.inode_local_bits(idx), LocalBits::single(0));
        }
        let e1002 = table.bytenr_to_id(4096 * 1002).unwrap();
        let mut mask1002 = LocalBits::EMPTY;
        table.for_each_ref(e1002, |_, _, lb| mask1002 = mask1002.or(lb));
        assert_eq!(mask1002, LocalBits::single(0));

        // inum 403 (mutated then truncated): ext 1003 only in snap0; ext 1004 & 1005 only in snap1!
        let e1003 = table.bytenr_to_id(4096 * 1003).unwrap();
        let e1004 = table.bytenr_to_id(4096 * 1004).unwrap();
        let e1005 = table.bytenr_to_id(4096 * 1005).unwrap();
        let mask_of = |eid: u32| {
            let mut m = LocalBits::EMPTY;
            table.for_each_ref(eid, |_, _, lb| m = m.or(lb));
            m
        };
        assert_eq!(mask_of(e1003), LocalBits::single(0));
        assert_eq!(mask_of(e1004), LocalBits::single(1));
        assert_eq!(mask_of(e1005), LocalBits::single(1));
    }

    #[test]
    fn orphan_cascade_deletes_hardlink_when_both_parent_dirs_removed_in_same_delta() {
        let mut fam = FamilyTree::new_empty(0, "/home".to_string());
        fam.register_local_slot(0).unwrap();
        fam.register_local_slot(1).unwrap();
        let both = LocalBits::single(0).or(LocalBits::single(1));
        let live = LocalBits::single(1);

        // /dirA/link and /dirB/link both point to inode 400 (ext 2000).
        let base = make_shard(
            0,
            &[(256, true), (300, true), (301, true), (400, false)],
            &[
                (256, 300, "dirA"),
                (256, 301, "dirB"),
                (300, 400, "link"),
                (301, 400, "link"),
            ],
            &[(400, &[(4096 * 2000, 12)])],
        );

        let mut b = FamilyBuilder::new(0);
        b.apply_first_full_scan(vec![base], both);

        // Delete BOTH /dirA and /dirB from root in one delta.
        let d1 = make_delta(&[(256, true)], &[(256, &[])], &[]);
        b.apply_delta_shards(1, live, vec![d1]);

        let raw_exts = b.freeze_into(&mut fam);
        let mut families = vec![fam];
        let table = ExtentTable::build_parallel(vec![raw_exts], &mut families).unwrap();
        let fam = &families[0];

        // Inode 400 and extent 2000 MUST be cleared from live (slot 1) and stay only in snap 0!
        let i400 = fam.inum_to_idx(400).unwrap();
        assert_eq!(fam.inode_local_bits(i400), LocalBits::single(0));
        let e2000 = table.bytenr_to_id(4096 * 2000).unwrap();
        let mut m = LocalBits::EMPTY;
        table.for_each_ref(e2000, |_, _, lb| m = m.or(lb));
        assert_eq!(m, LocalBits::single(0));
    }

    #[test]
    fn inode_reuse_type_flip_in_delta_orphans_old_dir_and_preserves_snapshot() {
        let mut fam = FamilyTree::new_empty(0, "/home".to_string());
        fam.register_local_slot(0).unwrap();
        fam.register_local_slot(1).unwrap();
        let both = LocalBits::single(0).or(LocalBits::single(1));
        let live = LocalBits::single(1);

        // Snap 0 has dir /p (inum 300) containing child /p/child (inum 400, ext 3000).
        let base = make_shard(
            0,
            &[(256, true), (300, true), (400, false)],
            &[(256, 300, "p"), (300, 400, "child")],
            &[(400, &[(4096 * 3000, 8)])],
        );
        let mut b = FamilyBuilder::new(0);
        b.apply_first_full_scan(vec![base], both);

        // Live deletes dir /p and creates regular file /p reusing inum 300 (ext 3001).
        let d1 = make_delta(
            &[(256, true), (300, false)],
            &[(256, &[(300, "p")])],
            &[(300, &[(4096 * 3001, 4)])],
        );
        b.apply_delta_shards(1, live, vec![d1]);

        let raw_exts = b.freeze_into(&mut fam);
        let mut families = vec![fam];
        let table = ExtentTable::build_parallel(vec![raw_exts], &mut families).unwrap();
        let fam = &families[0];

        // Old dir (idx 1) still exists as dir in snap 0, child 400 + ext 3000 only in snap 0!
        assert!(fam.is_dir(1));
        assert_eq!(fam.inode_local_bits(1), LocalBits::single(0));
        let i400 = fam.inum_to_idx(400).unwrap();
        assert_eq!(fam.inode_local_bits(i400), LocalBits::single(0));
        let e3000 = table.bytenr_to_id(4096 * 3000).unwrap();
        let e3001 = table.bytenr_to_id(4096 * 3001).unwrap();
        let mask_of = |eid: u32| {
            let mut m = LocalBits::EMPTY;
            table.for_each_ref(eid, |_, _, lb| m = m.or(lb));
            m
        };
        assert_eq!(mask_of(e3000), LocalBits::single(0));
        assert_eq!(mask_of(e3001), LocalBits::single(1));
    }
}
