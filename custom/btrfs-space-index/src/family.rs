//! Compact flat-CSR representation of one Btrfs subvolume family (live roots + all snapshots).
//!
//! Uses dense `inode_idx: u32`, sorted `inums: Vec<u64>` (`O(log N)` lookup, zero hashmap),
//! 1-bit `is_dir_bits`, lossless raw-byte `name_arena: Vec<u8>`, and lazy split `LocalBits`
//! arrays (`0 B` for 1-slot unsnapshotted families, `8 B` for `<= 64` slots, `16 B` up to 128).

use std::borrow::Cow;
use std::io;

use crate::bitset::{LocalBits, MAX_FAMILY_SLOTS};
use crate::fxhash::{FxHashMap, FxHashSet};
use crate::index::ROOT_DIR_INUM;

pub const INVALID_IDX: u32 = u32::MAX;
pub const NESTED_SUBVOL_BIT: u32 = 1 << 31;
/// High bit on `parent_idx[i]` (when `!= INVALID_IDX`) indicating `extra_parents` has additional
/// POSIX hardlink / cross-snapshot-rename parents — skips hash probes for 99.9% of inodes.
pub const HAS_EXTRA_PARENTS_BIT: u32 = 1 << 31;
pub const PARENT_IDX_MASK: u32 = !HAS_EXTRA_PARENTS_BIT;
/// Maximum dense inode count per family (bit 31 is reserved for tag bits).
pub const MAX_FAMILY_INODES: usize = (1usize << 31) - 1;

/// Overflow directory edge added post-cold-build during `sync()`.
#[derive(Clone, Debug)]
pub struct ExtraDirEdge {
    pub name: Box<[u8]>,
    pub target: u32, // child inode_idx, or NESTED_SUBVOL_BIT | nested_idx
    pub slots: LocalBits,
}

/// Read-only view of a directory edge (CSR or post-build sync overflow).
#[derive(Clone, Copy, Debug)]
pub struct EdgeView<'a> {
    pub name_bytes: &'a [u8],
    pub target: u32,
    pub slots: LocalBits,
}

impl<'a> EdgeView<'a> {
    #[inline]
    pub fn name_lossy(self) -> Cow<'a, str> {
        String::from_utf8_lossy(self.name_bytes)
    }
}

#[derive(Clone, Debug)]
pub struct FamilyTree {
    pub family_id: u16,
    pub name: String,
    /// Global slots of all writable (non-snapshot) roots in this family.
    pub live_slots: Vec<usize>,
    /// Global slots of all read-only snapshots in this family, oldest -> newest.
    pub snapshot_slots: Vec<usize>,
    /// Maps `local_slot` (0..128) -> `Some(global_slot)` or `None` if freed for recycling.
    pub local_to_global: Vec<Option<usize>>,
    pub global_to_local: FxHashMap<usize, u8>,
    pub live_mask: LocalBits,
    pub snap_mask: LocalBits,

    // --- Dense Inode Table (indexed by `inode_idx: u32`, 0..num_inodes) ---
    pub inums: Vec<u64>,
    pub sorted_base_len: usize,
    pub extra_inum_to_idx: FxHashMap<u64, u32>,
    /// Sparse override table populated only if an inode number is reused with a different
    /// type (`dir <-> file`), preserving the earlier inode's historical identity.
    pub reused_inums: FxHashMap<u64, u32>,
    pub root_idx: u32,
    pub is_dir_bits: Vec<u64>,
    pub parent_idx: Vec<u32>,
    pub extra_parents: FxHashMap<u32, Vec<u32>>,
    /// Empty (`0 B`) for 1-slot unsnapshotted families.
    pub inode_slots_lo: Vec<u64>,
    /// Empty (`0 B`) unless family has >64 local slots.
    pub inode_slots_hi: Vec<u64>,

    // --- Compact CSR Directory Edges ---
    pub dir_offsets: Vec<u32>,
    pub edge_target: Vec<u32>,
    pub nested_subvol_roots: Vec<u64>,
    pub name_arena: Vec<u8>,
    pub edge_name_off: Vec<u32>,
    /// Empty (`0 B`) for 1-slot unsnapshotted families.
    pub edge_slots_lo: Vec<u64>,
    /// Empty (`0 B`) unless family has >64 local slots.
    pub edge_slots_hi: Vec<u64>,
    /// Post-build `sync()` overflow edges (empty at cold build = 0 B).
    pub extra_dir_edges: FxHashMap<u32, Vec<ExtraDirEdge>>,

    // --- Reverse File -> Extents CSR (built from global ExtentTable) ---
    pub file_ext_offsets: Vec<u32>,
    pub file_ext_ids: Vec<u32>,
    pub extra_file_extents: FxHashMap<u32, Vec<u32>>,
}

impl FamilyTree {
    pub fn new_empty(family_id: u16, name: String) -> Self {
        Self {
            family_id,
            name,
            live_slots: Vec::new(),
            snapshot_slots: Vec::new(),
            local_to_global: Vec::new(),
            global_to_local: FxHashMap::default(),
            live_mask: LocalBits::EMPTY,
            snap_mask: LocalBits::EMPTY,
            inums: Vec::new(),
            sorted_base_len: 0,
            extra_inum_to_idx: FxHashMap::default(),
            reused_inums: FxHashMap::default(),
            root_idx: INVALID_IDX,
            is_dir_bits: Vec::new(),
            parent_idx: Vec::new(),
            extra_parents: FxHashMap::default(),
            inode_slots_lo: Vec::new(),
            inode_slots_hi: Vec::new(),
            dir_offsets: Vec::new(),
            edge_target: Vec::new(),
            nested_subvol_roots: Vec::new(),
            name_arena: Vec::new(),
            edge_name_off: Vec::new(),
            edge_slots_lo: Vec::new(),
            edge_slots_hi: Vec::new(),
            extra_dir_edges: FxHashMap::default(),
            file_ext_offsets: Vec::new(),
            file_ext_ids: Vec::new(),
            extra_file_extents: FxHashMap::default(),
        }
    }

    #[inline]
    pub fn has_live(&self) -> bool {
        !self.live_slots.is_empty()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.live_slots.is_empty() && self.snapshot_slots.is_empty()
    }

    #[inline]
    pub fn num_inodes(&self) -> usize {
        self.inums.len()
    }

    #[inline]
    pub fn available_local_slots(&self) -> usize {
        let free_existing = self.local_to_global.iter().filter(|s| s.is_none()).count();
        free_existing + (MAX_FAMILY_SLOTS - self.local_to_global.len())
    }

    #[inline]
    pub fn local_slot_of(&self, global_slot: usize) -> Option<u8> {
        self.global_to_local.get(&global_slot).copied()
    }

    #[inline]
    pub fn global_slot_of(&self, local_slot: u8) -> Option<usize> {
        self.local_to_global
            .get(local_slot as usize)
            .copied()
            .flatten()
    }

    /// Allocate (or recycle a previously freed) family-local slot in `0..MAX_FAMILY_SLOTS`.
    pub fn register_local_slot(&mut self, global_slot: usize) -> io::Result<u8> {
        if let Some(&existing) = self.global_to_local.get(&global_slot) {
            return Ok(existing);
        }
        let local = if let Some(pos) = self.local_to_global.iter().position(|s| s.is_none()) {
            self.local_to_global[pos] = Some(global_slot);
            pos as u8
        } else {
            if self.local_to_global.len() >= MAX_FAMILY_SLOTS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "family '{}' exceeded maximum of {MAX_FAMILY_SLOTS} active subvolumes",
                        self.name
                    ),
                ));
            }
            let pos = self.local_to_global.len() as u8;
            self.local_to_global.push(Some(global_slot));
            pos
        };
        self.global_to_local.insert(global_slot, local);
        Ok(local)
    }

    /// Release a removed subvolume's local slot so future `sync()` snapshots can reuse it.
    pub fn release_local_slot(&mut self, global_slot: usize) -> Option<u8> {
        let local = self.global_to_local.remove(&global_slot)?;
        if let Some(entry) = self.local_to_global.get_mut(local as usize) {
            *entry = None;
        }
        Some(local)
    }

    pub fn recompute_local_masks(&mut self) {
        let mut lm = LocalBits::EMPTY;
        for &s in &self.live_slots {
            if let Some(l) = self.local_slot_of(s) {
                lm.set(l);
            }
        }
        self.live_mask = lm;

        let mut sm = LocalBits::EMPTY;
        for &s in &self.snapshot_slots {
            if let Some(l) = self.local_slot_of(s) {
                sm.set(l);
            }
        }
        self.snap_mask = sm;
    }

    #[inline]
    pub fn is_dir(&self, idx: u32) -> bool {
        let i = idx as usize;
        let w = i >> 6;
        w < self.is_dir_bits.len() && ((self.is_dir_bits[w] >> (i & 63)) & 1) != 0
    }

    #[inline]
    pub fn set_is_dir(&mut self, idx: u32, is_dir: bool) {
        let i = idx as usize;
        let w = i >> 6;
        if w >= self.is_dir_bits.len() {
            self.is_dir_bits.resize(w + 1, 0);
        }
        if is_dir {
            self.is_dir_bits[w] |= 1u64 << (i & 63);
        } else {
            self.is_dir_bits[w] &= !(1u64 << (i & 63));
        }
    }

    #[inline]
    pub fn inum_to_idx(&self, inum: u64) -> Option<u32> {
        if !self.reused_inums.is_empty()
            && let Some(&idx) = self.reused_inums.get(&inum)
        {
            return Some(idx);
        }
        if let Ok(pos) = self.inums[..self.sorted_base_len].binary_search(&inum) {
            return Some(pos as u32);
        }
        self.extra_inum_to_idx.get(&inum).copied()
    }

    #[inline]
    pub fn inode_local_bits(&self, idx: u32) -> LocalBits {
        let i = idx as usize;
        if self.inode_slots_lo.is_empty() {
            return LocalBits::SLOT0;
        }
        let lo = self.inode_slots_lo[i];
        let hi = if self.inode_slots_hi.is_empty() {
            0
        } else {
            self.inode_slots_hi[i]
        };
        LocalBits { lo, hi }
    }

    #[inline]
    pub fn edge_local_bits(&self, edge_idx: usize) -> LocalBits {
        if self.edge_slots_lo.is_empty() {
            return LocalBits::SLOT0;
        }
        let lo = self.edge_slots_lo[edge_idx];
        let hi = if self.edge_slots_hi.is_empty() {
            0
        } else {
            self.edge_slots_hi[edge_idx]
        };
        LocalBits { lo, hi }
    }

    #[inline]
    pub fn edge_name_bytes(&self, edge_idx: usize) -> &[u8] {
        let s = self.edge_name_off[edge_idx] as usize;
        let e = self.edge_name_off[edge_idx + 1] as usize;
        &self.name_arena[s..e]
    }

    #[inline]
    pub fn nested_root_id(&self, target: u32) -> Option<u64> {
        if (target & NESTED_SUBVOL_BIT) != 0 {
            let idx = (target & !NESTED_SUBVOL_BIT) as usize;
            self.nested_subvol_roots.get(idx).copied()
        } else {
            None
        }
    }

    pub fn intern_nested_root(&mut self, root_id: u64) -> u32 {
        if let Some(pos) = self.nested_subvol_roots.iter().position(|&r| r == root_id) {
            return NESTED_SUBVOL_BIT | (pos as u32);
        }
        let idx = self.nested_subvol_roots.len() as u32;
        self.nested_subvol_roots.push(root_id);
        NESTED_SUBVOL_BIT | idx
    }

    #[inline]
    pub fn dir_has_any_edges(&self, dir_idx: u32) -> bool {
        let i = dir_idx as usize;
        let has_csr = i + 1 < self.dir_offsets.len() && self.dir_offsets[i] < self.dir_offsets[i + 1];
        has_csr || self.extra_dir_edges.get(&dir_idx).is_some_and(|v| !v.is_empty())
    }

    /// Call `f` for every active edge (CSR + post-build sync overflow) of `dir_idx`.
    #[inline]
    pub fn for_each_dir_edge<'a>(&'a self, dir_idx: u32, mut f: impl FnMut(EdgeView<'a>)) {
        let i = dir_idx as usize;
        if i + 1 < self.dir_offsets.len() {
            let start = self.dir_offsets[i] as usize;
            let end = self.dir_offsets[i + 1] as usize;
            for e in start..end {
                let target = self.edge_target[e];
                if target == INVALID_IDX {
                    continue;
                }
                let slots = self.edge_local_bits(e);
                if slots.is_empty() {
                    continue;
                }
                f(EdgeView {
                    name_bytes: self.edge_name_bytes(e),
                    target,
                    slots,
                });
            }
        }
        if let Some(extra) = self.extra_dir_edges.get(&dir_idx) {
            for e in extra {
                if e.target == INVALID_IDX || e.slots.is_empty() {
                    continue;
                }
                f(EdgeView {
                    name_bytes: &e.name,
                    target: e.target,
                    slots: e.slots,
                });
            }
        }
    }

    /// Call `f` for every parent `dir_idx` of `child_idx`.
    #[inline]
    pub fn for_each_parent(&self, child_idx: u32, mut f: impl FnMut(u32)) {
        let i = child_idx as usize;
        if i < self.parent_idx.len() {
            let raw = self.parent_idx[i];
            if raw != INVALID_IDX {
                f(raw & PARENT_IDX_MASK);
                if (raw & HAS_EXTRA_PARENTS_BIT) != 0
                    && let Some(extra) = self.extra_parents.get(&child_idx)
                {
                    for &p in extra {
                        f(p);
                    }
                }
            }
        }
    }

    #[inline]
    pub fn primary_parent(&self, child_idx: u32) -> Option<(u32, bool)> {
        let raw = *self.parent_idx.get(child_idx as usize)?;
        if raw == INVALID_IDX {
            None
        } else {
            Some((raw & PARENT_IDX_MASK, (raw & HAS_EXTRA_PARENTS_BIT) != 0))
        }
    }

    #[inline]
    pub fn add_parent(&mut self, child_idx: u32, parent_dir_idx: u32) {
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

    /// Call `f` for every `ext_id: u32` referenced by `file_idx` (CSR + sync overflow).
    #[inline]
    pub fn for_each_file_ext(&self, file_idx: u32, mut f: impl FnMut(u32)) {
        let i = file_idx as usize;
        if i + 1 < self.file_ext_offsets.len() {
            let start = self.file_ext_offsets[i] as usize;
            let end = self.file_ext_offsets[i + 1] as usize;
            for &ext_id in &self.file_ext_ids[start..end] {
                f(ext_id);
            }
        }
        if let Some(extra) = self.extra_file_extents.get(&file_idx) {
            for &ext_id in extra {
                f(ext_id);
            }
        }
    }

    /// Materialize explicit `inode_slots_*` / `edge_slots_*` if this was a 1-slot family or
    /// grew past 64 local slots (called on-demand during `sync()`).
    pub fn materialize_slot_vecs(&mut self) {
        if self.inode_slots_lo.is_empty() && !self.inums.is_empty() {
            self.inode_slots_lo = vec![1u64; self.inums.len()];
        }
        if self.edge_slots_lo.is_empty() && !self.edge_target.is_empty() {
            self.edge_slots_lo = vec![1u64; self.edge_target.len()];
        }
        if self.local_to_global.len() > 64 {
            if self.inode_slots_hi.len() < self.inums.len() {
                self.inode_slots_hi.resize(self.inums.len(), 0);
            }
            if self.edge_slots_hi.len() < self.edge_target.len() {
                self.edge_slots_hi.resize(self.edge_target.len(), 0);
            }
        }
    }

    /// Get or allocate a dense `inode_idx` during post-build `sync()`.
    /// If `inum` already exists with a different `is_dir` type (inode number reuse), allocates
    /// a fresh `inode_idx` in `reused_inums` so historical snapshots keep the old inode intact.
    pub fn get_or_insert_inode_live(&mut self, inum: u64, is_dir: bool, mask: LocalBits) -> u32 {
        self.materialize_slot_vecs();
        if let Some(idx) = self.inum_to_idx(inum) {
            let existing_is_dir = self.is_dir(idx);
            let existing_slots = self.inode_local_bits(idx);
            if existing_is_dir == is_dir || existing_slots.is_empty() {
                self.set_is_dir(idx, is_dir);
                let i = idx as usize;
                self.inode_slots_lo[i] |= mask.lo;
                if mask.hi != 0 {
                    if self.inode_slots_hi.len() < self.inums.len() {
                        self.inode_slots_hi.resize(self.inums.len(), 0);
                    }
                    self.inode_slots_hi[i] |= mask.hi;
                }
                return idx;
            }
            // Type flipped while historical slots still reference `idx`: allocate a distinct
            // `inode_idx` and record it in `reused_inums`.
            let new_idx = self.push_inode_live(inum, is_dir, mask);
            self.reused_inums.insert(inum, new_idx);
            return new_idx;
        }
        let idx = self.push_inode_live(inum, is_dir, mask);
        self.extra_inum_to_idx.insert(inum, idx);
        idx
    }

    fn push_inode_live(&mut self, inum: u64, is_dir: bool, mask: LocalBits) -> u32 {
        assert!(
            self.inums.len() < MAX_FAMILY_INODES,
            "family '{}' exceeded dense u32 inode limit",
            self.name
        );
        let idx = self.inums.len() as u32;
        self.inums.push(inum);
        if inum == ROOT_DIR_INUM {
            self.root_idx = idx;
        }
        self.set_is_dir(idx, is_dir);
        self.parent_idx.push(INVALID_IDX);
        self.inode_slots_lo.push(mask.lo);
        if !self.inode_slots_hi.is_empty() || mask.hi != 0 {
            self.inode_slots_hi.resize(self.inums.len(), 0);
            self.inode_slots_hi[idx as usize] = mask.hi;
        }
        if !self.dir_offsets.is_empty() {
            let last = *self.dir_offsets.last().unwrap();
            self.dir_offsets.push(last);
        }
        if !self.file_ext_offsets.is_empty() {
            let last = *self.file_ext_offsets.last().unwrap();
            self.file_ext_offsets.push(last);
        }
        idx
    }

    pub fn clear_inode_mask_live(&mut self, idx: u32, mask: LocalBits) {
        self.materialize_slot_vecs();
        let i = idx as usize;
        if i < self.inode_slots_lo.len() {
            self.inode_slots_lo[i] &= !mask.lo;
        }
        if i < self.inode_slots_hi.len() {
            self.inode_slots_hi[i] &= !mask.hi;
        }
    }

    pub fn has_active_parent_in_local(
        &self,
        child_idx: u32,
        check_local: u8,
        large_dir_active: &mut FxHashMap<u32, FxHashSet<u32>>,
    ) -> bool {
        let mut found = false;
        self.for_each_parent(child_idx, |p| {
            if found {
                return;
            }
            let pi = p as usize;
            let csr_len = if pi + 1 < self.dir_offsets.len() {
                (self.dir_offsets[pi + 1] - self.dir_offsets[pi]) as usize
            } else {
                0
            };
            let extra_len = self.extra_dir_edges.get(&p).map_or(0, Vec::len);
            if csr_len + extra_len <= 32 {
                self.for_each_dir_edge(p, |e| {
                    if e.target == child_idx && e.slots.has(check_local) {
                        found = true;
                    }
                });
            } else {
                let set = large_dir_active.entry(p).or_insert_with(|| {
                    let mut s = FxHashSet::default();
                    self.for_each_dir_edge(p, |e| {
                        if (e.target & NESTED_SUBVOL_BIT) == 0 && e.slots.has(check_local) {
                            s.insert(e.target);
                        }
                    });
                    s
                });
                if set.contains(&child_idx) {
                    found = true;
                }
            }
        });
        found
    }

    pub fn clear_local_slot(&mut self, local_slot: u8) {
        self.materialize_slot_vecs();
        let mask = LocalBits::single(local_slot);
        for w in &mut self.inode_slots_lo {
            *w &= !mask.lo;
        }
        for w in &mut self.inode_slots_hi {
            *w &= !mask.hi;
        }
        for w in &mut self.edge_slots_lo {
            *w &= !mask.lo;
        }
        for w in &mut self.edge_slots_hi {
            *w &= !mask.hi;
        }
        for edges in self.extra_dir_edges.values_mut() {
            edges.retain_mut(|e| {
                e.slots = e.slots.and_not(mask);
                !e.slots.is_empty()
            });
        }
    }

    pub fn copy_local_slot(&mut self, from: u8, to: u8) {
        self.materialize_slot_vecs();
        if to >= 64 {
            if self.inode_slots_hi.len() < self.inums.len() {
                self.inode_slots_hi.resize(self.inums.len(), 0);
            }
            if self.edge_slots_hi.len() < self.edge_target.len() {
                self.edge_slots_hi.resize(self.edge_target.len(), 0);
            }
        }
        for i in 0..self.inode_slots_lo.len() {
            let mut lb = self.inode_local_bits(i as u32);
            lb.copy_bit(from, to);
            self.inode_slots_lo[i] = lb.lo;
            if !self.inode_slots_hi.is_empty() {
                self.inode_slots_hi[i] = lb.hi;
            }
        }
        for i in 0..self.edge_slots_lo.len() {
            let mut lb = self.edge_local_bits(i);
            lb.copy_bit(from, to);
            self.edge_slots_lo[i] = lb.lo;
            if !self.edge_slots_hi.is_empty() {
                self.edge_slots_hi[i] = lb.hi;
            }
        }
        for edges in self.extra_dir_edges.values_mut() {
            for e in edges {
                e.slots.copy_bit(from, to);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_slot_allocation_recycling_and_cap() {
        let mut fam = FamilyTree::new_empty(0, "/home".to_string());
        for g in 0..MAX_FAMILY_SLOTS {
            let loc = fam.register_local_slot(g).unwrap();
            assert_eq!(loc as usize, g);
            assert_eq!(fam.local_slot_of(g), Some(loc));
            assert_eq!(fam.global_slot_of(loc), Some(g));
        }
        assert_eq!(fam.register_local_slot(10).unwrap(), 10);
        assert!(fam.register_local_slot(999).is_err());

        assert_eq!(fam.release_local_slot(42), Some(42));
        assert_eq!(fam.local_slot_of(42), None);
        assert_eq!(fam.global_slot_of(42), None);
        assert_eq!(fam.register_local_slot(999).unwrap(), 42);
        assert_eq!(fam.global_slot_of(42), Some(999));
    }

    #[test]
    fn high_slot_live_mutations_and_multi_parent_flag() {
        let mut fam = FamilyTree::new_empty(0, "/".to_string());
        fam.register_local_slot(0).unwrap();
        let root = fam.get_or_insert_inode_live(256, true, LocalBits::single(0));
        let d1 = fam.get_or_insert_inode_live(300, true, LocalBits::single(0));
        let d2 = fam.get_or_insert_inode_live(301, true, LocalBits::single(0));
        let f = fam.get_or_insert_inode_live(400, false, LocalBits::single(0));

        fam.add_parent(f, d1);
        assert_eq!(fam.primary_parent(f), Some((d1, false)));
        fam.add_parent(f, d1);
        assert_eq!(fam.primary_parent(f), Some((d1, false)));
        fam.add_parent(f, d2);
        assert_eq!(fam.primary_parent(f), Some((d1, true)));
        let mut parents = Vec::new();
        fam.for_each_parent(f, |p| parents.push(p));
        assert_eq!(parents, vec![d1, d2]);

        fam.copy_local_slot(0, 70);
        assert!(fam.inode_local_bits(root).has(70));
        assert!(fam.inode_local_bits(f).has(70));
        fam.clear_local_slot(0);
        assert!(!fam.inode_local_bits(f).has(0));
        assert!(fam.inode_local_bits(f).has(70));
    }

    #[test]
    fn reused_inode_type_flip_preserves_historical_inode() {
        let mut fam = FamilyTree::new_empty(0, "/home".to_string());
        fam.register_local_slot(0).unwrap();
        fam.register_local_slot(1).unwrap();
        let old_dir = fam.get_or_insert_inode_live(500, true, LocalBits::single(0));
        let new_file = fam.get_or_insert_inode_live(500, false, LocalBits::single(1));
        assert_ne!(old_dir, new_file);
        assert!(fam.is_dir(old_dir));
        assert!(!fam.is_dir(new_file));
        assert_eq!(fam.inum_to_idx(500), Some(new_file));
    }
}
