//! Unified global physical extent table (`ExtentTable`).
//!
//! Built via 32-way parallel quantile-partitioned sort/merge producing globally sorted
//! `bytenrs: Vec<u64>` (`O(log E)` lookup, zero hash map), compact 16-byte `CompactExtRef`s
//! with optional parallel `refs_hi: Vec<u64>` for `> 64`-slot families, and CSR per-family
//! reverse indices (`file_ext_offsets`, `file_ext_ids`).

use std::io;
use std::ops::ControlFlow;
use std::thread;

use crate::bitset::LocalBits;
use crate::family::FamilyTree;
use crate::fxhash::FxHashMap;

/// Compact 16-byte extent reference stored contiguously in `ExtentTable::refs`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CompactExtRef {
    pub local_lo: u64,
    pub inode_idx: u32,
    pub family: u16,
    pub _pad: u16,
}

/// Overflow extent reference added post-cold-build during `sync()`.
#[derive(Clone, Copy, Debug)]
pub struct ExtraExtRef {
    pub local: LocalBits,
    pub inode_idx: u32,
    pub family: u16,
}

/// Raw extent reference emitted by each family builder before the parallel global merge.
#[derive(Clone, Copy, Debug)]
pub struct RawExtRef {
    pub bytenr: u64,
    pub sectors: u32,
    pub inode_idx: u32,
    pub family: u16,
    pub local_lo: u64,
    pub local_hi: u64,
}

#[derive(Default)]
pub struct ExtentTable {
    /// Physical `disk_bytenr` per `ext_id: u32`. Prefix `0..sorted_base_len` is strictly
    /// ascending (`O(log E)` binary search, zero hash map).
    pub bytenrs: Vec<u64>,
    pub sorted_base_len: usize,
    /// Only populated for brand-new extents inserted during post-build `sync()`.
    pub extra_bytenr_to_id: FxHashMap<u64, u32>,
    /// Physical extent size in 4 KiB sectors (`disk_num_bytes >> 12`; `0` = freed/tombstoned).
    pub sectors: Vec<u32>,
    /// CSR start offsets into `refs` (`len == bytenrs.len() + 1`).
    pub ref_offsets: Vec<u32>,
    pub refs: Vec<CompactExtRef>,
    /// Parallel 1:1 hi-words for `refs` when any family has `> 64` local slots (empty = `0 B`
    /// when all families have `<= 64` slots).
    pub refs_hi: Vec<u64>,
    /// Post-build `sync()` overflow refs.
    pub extra_refs: FxHashMap<u32, Vec<ExtraExtRef>>,
    /// Live count of non-tombstoned extents.
    pub live_count: usize,
}

impl ExtentTable {
    #[inline]
    pub fn len(&self) -> usize {
        self.live_count
    }

    #[inline]
    pub fn num_ids(&self) -> usize {
        self.bytenrs.len()
    }

    #[inline]
    pub fn bytes(&self, ext_id: u32) -> u64 {
        (self.sectors[ext_id as usize] as u64) << 12
    }

    #[inline]
    pub fn ref_local_bits_at(&self, ref_idx: usize) -> LocalBits {
        let lo = self.refs[ref_idx].local_lo;
        let hi = if self.refs_hi.is_empty() {
            0
        } else {
            self.refs_hi[ref_idx]
        };
        LocalBits { lo, hi }
    }

    #[inline]
    pub fn bytenr_to_id(&self, bytenr: u64) -> Option<u32> {
        if let Ok(pos) = self.bytenrs[..self.sorted_base_len].binary_search(&bytenr) {
            return Some(pos as u32);
        }
        self.extra_bytenr_to_id.get(&bytenr).copied()
    }

    /// Iterate every live `(family, inode_idx, local_bits)` reference on `ext_id`, supporting
    /// zero-overhead early exit via `ControlFlow::Break(())`.
    #[inline]
    pub fn try_for_each_ref(
        &self,
        ext_id: u32,
        mut f: impl FnMut(u16, u32, LocalBits) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        let i = ext_id as usize;
        let s = self.ref_offsets[i] as usize;
        let e = self.ref_offsets[i + 1] as usize;
        let has_hi = !self.refs_hi.is_empty();
        for ri in s..e {
            let r = self.refs[ri];
            let hi = if has_hi { self.refs_hi[ri] } else { 0 };
            if (r.local_lo | hi) != 0 {
                f(r.family, r.inode_idx, LocalBits { lo: r.local_lo, hi })?;
            }
        }
        if !self.extra_refs.is_empty()
            && let Some(extra) = self.extra_refs.get(&ext_id)
        {
            for &r in extra {
                if !r.local.is_empty() {
                    f(r.family, r.inode_idx, r.local)?;
                }
            }
        }
        ControlFlow::Continue(())
    }

    #[inline]
    pub fn for_each_ref(&self, ext_id: u32, mut f: impl FnMut(u16, u32, LocalBits)) {
        let _ = self.try_for_each_ref(ext_id, |fam, ino, lb| {
            f(fam, ino, lb);
            ControlFlow::Continue(())
        });
    }

    /// Build the unified globally-sorted `ExtentTable` AND each family's CSR reverse index
    /// (`file_ext_offsets`, `file_ext_ids`) using 32-way parallel quantile-partitioned sort/merge.
    pub fn build_parallel(
        raw_chunks: Vec<Vec<RawExtRef>>,
        families: &mut [FamilyTree],
    ) -> io::Result<Self> {
        let total_raw: usize = raw_chunks.iter().map(Vec::len).sum();
        if total_raw == 0 {
            for fam in families.iter_mut() {
                fam.file_ext_offsets = vec![0; fam.num_inodes() + 1];
            }
            return Ok(Self::default());
        }

        let any_family_hi = families.iter().any(|f| f.local_to_global.len() > 64);

        const NUM_BUCKETS: usize = 32;
        let mut samples: Vec<u64> = Vec::with_capacity(2048);
        let stride = (total_raw / 2048).max(1);
        let mut seen = 0usize;
        for chunk in &raw_chunks {
            for r in chunk {
                if seen % stride == 0 {
                    samples.push(r.bytenr);
                }
                seen += 1;
            }
        }
        samples.sort_unstable();
        let mut splitters = [u64::MAX; NUM_BUCKETS - 1];
        if !samples.is_empty() {
            for (k, sp) in splitters.iter_mut().enumerate() {
                let idx = ((k + 1) * samples.len()) / NUM_BUCKETS;
                *sp = samples[idx.min(samples.len() - 1)];
            }
        }

        let per_chunk_buckets: Vec<Vec<Vec<RawExtRef>>> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(raw_chunks.len());
            for chunk in raw_chunks {
                handles.push(scope.spawn(move || {
                    let mut local: Vec<Vec<RawExtRef>> = (0..NUM_BUCKETS)
                        .map(|_| Vec::with_capacity(chunk.len() / NUM_BUCKETS + 16))
                        .collect();
                    for r in chunk {
                        let b = splitters.partition_point(|&sp| sp < r.bytenr);
                        local[b].push(r);
                    }
                    local
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut buckets: Vec<Vec<RawExtRef>> = (0..NUM_BUCKETS).map(|_| Vec::new()).collect();
        for mut local in per_chunk_buckets {
            for (b, mut v) in local.drain(..).enumerate() {
                if buckets[b].is_empty() {
                    buckets[b] = v;
                } else {
                    buckets[b].append(&mut v);
                }
            }
        }

        struct BucketOut {
            bytenrs: Vec<u64>,
            sectors: Vec<u32>,
            ref_counts: Vec<u32>,
            refs: Vec<CompactExtRef>,
            refs_hi: Vec<u64>,
        }

        let bucket_outs: Vec<BucketOut> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(NUM_BUCKETS);
            for mut bucket in buckets {
                handles.push(scope.spawn(move || {
                    if bucket.is_empty() {
                        return BucketOut {
                            bytenrs: Vec::new(),
                            sectors: Vec::new(),
                            ref_counts: Vec::new(),
                            refs: Vec::new(),
                            refs_hi: Vec::new(),
                        };
                    }
                    bucket.sort_unstable_by_key(|r| (r.bytenr, r.family, r.inode_idx));

                    let est = bucket.len();
                    let mut bytenrs: Vec<u64> = Vec::with_capacity(est);
                    let mut sectors: Vec<u32> = Vec::with_capacity(est);
                    let mut ref_counts: Vec<u32> = Vec::with_capacity(est);
                    let mut refs: Vec<CompactExtRef> = Vec::with_capacity(est);
                    let mut refs_hi: Vec<u64> = if any_family_hi {
                        Vec::with_capacity(est)
                    } else {
                        Vec::new()
                    };

                    let mut i = 0usize;
                    while i < bucket.len() {
                        let cur_bytenr = bucket[i].bytenr;
                        let mut cur_sec = bucket[i].sectors;
                        let ref_start = refs.len();
                        while i < bucket.len() && bucket[i].bytenr == cur_bytenr {
                            let fam = bucket[i].family;
                            let ino = bucket[i].inode_idx;
                            let mut lo = 0u64;
                            let mut hi = 0u64;
                            while i < bucket.len()
                                && bucket[i].bytenr == cur_bytenr
                                && bucket[i].family == fam
                                && bucket[i].inode_idx == ino
                            {
                                lo |= bucket[i].local_lo;
                                hi |= bucket[i].local_hi;
                                if cur_sec == 0 {
                                    cur_sec = bucket[i].sectors;
                                }
                                i += 1;
                            }
                            if (lo | hi) != 0 {
                                refs.push(CompactExtRef {
                                    local_lo: lo,
                                    inode_idx: ino,
                                    family: fam,
                                    _pad: 0,
                                });
                                if any_family_hi {
                                    refs_hi.push(hi);
                                }
                            }
                        }
                        let cnt = (refs.len() - ref_start) as u32;
                        if cnt > 0 {
                            bytenrs.push(cur_bytenr);
                            sectors.push(cur_sec);
                            ref_counts.push(cnt);
                        }
                    }

                    BucketOut {
                        bytenrs,
                        sectors,
                        ref_counts,
                        refs,
                        refs_hi,
                    }
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let total_exts: usize = bucket_outs.iter().map(|b| b.bytenrs.len()).sum();
        let total_refs: usize = bucket_outs.iter().map(|b| b.refs.len()).sum();
        if u32::try_from(total_exts).is_err() || u32::try_from(total_refs).is_err() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "extent table exceeds u32 CSR capacity (extents={total_exts}, refs={total_refs})"
                ),
            ));
        }

        let mut bytenrs = Vec::with_capacity(total_exts);
        let mut sectors = Vec::with_capacity(total_exts);
        let mut ref_offsets = Vec::with_capacity(total_exts + 1);
        let mut refs = Vec::with_capacity(total_refs);
        let mut refs_hi = if any_family_hi {
            Vec::with_capacity(total_refs)
        } else {
            Vec::new()
        };

        let mut cur_ref_off = 0u32;
        ref_offsets.push(0);
        for b in bucket_outs {
            bytenrs.extend(b.bytenrs);
            sectors.extend(b.sectors);
            for cnt in b.ref_counts {
                cur_ref_off = cur_ref_off.checked_add(cnt).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "extent ref_offsets u32 overflow")
                })?;
                ref_offsets.push(cur_ref_off);
            }
            refs.extend(b.refs);
            if any_family_hi {
                refs_hi.extend(b.refs_hi);
            }
        }

        let table = Self {
            sorted_base_len: bytenrs.len(),
            live_count: bytenrs.len(),
            bytenrs,
            extra_bytenr_to_id: FxHashMap::default(),
            sectors,
            ref_offsets,
            refs,
            refs_hi,
            extra_refs: FxHashMap::default(),
        };

        // Build per-family CSR reverse index (`file_ext_offsets`, `file_ext_ids`) in 2 linear passes.
        let mut counts: Vec<Vec<u32>> = families
            .iter()
            .map(|f| vec![0u32; f.num_inodes()])
            .collect();
        for r in &table.refs {
            counts[r.family as usize][r.inode_idx as usize] += 1;
        }
        for (fam, cnt) in families.iter_mut().zip(counts.iter_mut()) {
            let mut offsets = Vec::with_capacity(cnt.len() + 1);
            let mut acc = 0u32;
            offsets.push(0);
            for c in cnt.iter_mut() {
                let start = acc;
                acc = acc.checked_add(*c).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("family '{}' file_ext_offsets u32 overflow", fam.name),
                    )
                })?;
                *c = start;
                offsets.push(acc);
            }
            fam.file_ext_offsets = offsets;
            fam.file_ext_ids = vec![0u32; acc as usize];
        }
        for ext_id in 0..table.bytenrs.len() {
            let s = table.ref_offsets[ext_id] as usize;
            let e = table.ref_offsets[ext_id + 1] as usize;
            for r in &table.refs[s..e] {
                let f = r.family as usize;
                let ino = r.inode_idx as usize;
                let pos = counts[f][ino] as usize;
                counts[f][ino] += 1;
                families[f].file_ext_ids[pos] = ext_id as u32;
            }
        }

        Ok(table)
    }

    // --- Live incremental update helpers for `sync()` ---

    fn ensure_refs_hi(&mut self) {
        if self.refs_hi.len() < self.refs.len() {
            self.refs_hi.resize(self.refs.len(), 0);
        }
    }

    pub fn add_ref_live(
        &mut self,
        bytenr: u64,
        disk_num_bytes: u64,
        family: u16,
        inode_idx: u32,
        mask: LocalBits,
    ) -> u32 {
        if mask.hi != 0 {
            self.ensure_refs_hi();
        }
        if let Some(ext_id) = self.bytenr_to_id(bytenr) {
            if self.sectors[ext_id as usize] == 0 {
                self.sectors[ext_id as usize] = (disk_num_bytes >> 12) as u32;
                self.live_count += 1;
            }
            let s = self.ref_offsets[ext_id as usize] as usize;
            let e = self.ref_offsets[ext_id as usize + 1] as usize;
            for i in s..e {
                if self.refs[i].family == family && self.refs[i].inode_idx == inode_idx {
                    self.refs[i].local_lo |= mask.lo;
                    if !self.refs_hi.is_empty() {
                        self.refs_hi[i] |= mask.hi;
                    }
                    return ext_id;
                }
            }
            let extra = self.extra_refs.entry(ext_id).or_default();
            for r in extra.iter_mut() {
                if r.family == family && r.inode_idx == inode_idx {
                    r.local = r.local.or(mask);
                    return ext_id;
                }
            }
            extra.push(ExtraExtRef {
                local: mask,
                inode_idx,
                family,
            });
            return ext_id;
        }

        let ext_id = self.bytenrs.len() as u32;
        self.bytenrs.push(bytenr);
        self.extra_bytenr_to_id.insert(bytenr, ext_id);
        self.sectors.push((disk_num_bytes >> 12) as u32);
        let cur = self.refs.len() as u32;
        if self.ref_offsets.is_empty() {
            self.ref_offsets.push(0);
        }
        self.refs.push(CompactExtRef {
            local_lo: mask.lo,
            inode_idx,
            family,
            _pad: 0,
        });
        if !self.refs_hi.is_empty() || mask.hi != 0 {
            self.ensure_refs_hi();
            let last = self.refs_hi.len() - 1;
            self.refs_hi[last] = mask.hi;
        }
        self.ref_offsets.push(cur + 1);
        self.live_count += 1;
        ext_id
    }

    pub fn clear_ref_mask_live(
        &mut self,
        ext_id: u32,
        family: u16,
        inode_idx: u32,
        mask: LocalBits,
    ) {
        let s = self.ref_offsets[ext_id as usize] as usize;
        let e = self.ref_offsets[ext_id as usize + 1] as usize;
        let has_hi = !self.refs_hi.is_empty();
        for i in s..e {
            if self.refs[i].family == family && self.refs[i].inode_idx == inode_idx {
                self.refs[i].local_lo &= !mask.lo;
                if has_hi {
                    self.refs_hi[i] &= !mask.hi;
                }
            }
        }
        if let Some(extra) = self.extra_refs.get_mut(&ext_id) {
            extra.retain_mut(|r| {
                if r.family == family && r.inode_idx == inode_idx {
                    r.local = r.local.and_not(mask);
                }
                !r.local.is_empty()
            });
            if extra.is_empty() {
                self.extra_refs.remove(&ext_id);
            }
        }
        self.recheck_tombstone(ext_id);
    }

    pub fn clear_local_slot(&mut self, family: u16, local_slot: u8) {
        let mask = LocalBits::single(local_slot);
        let has_hi = !self.refs_hi.is_empty();
        for ext_id in 0..self.bytenrs.len() {
            if self.sectors[ext_id] == 0 {
                continue;
            }
            let s = self.ref_offsets[ext_id] as usize;
            let e = self.ref_offsets[ext_id + 1] as usize;
            let mut touched = false;
            for i in s..e {
                if self.refs[i].family == family {
                    self.refs[i].local_lo &= !mask.lo;
                    if has_hi {
                        self.refs_hi[i] &= !mask.hi;
                    }
                    touched = true;
                }
            }
            if let Some(extra) = self.extra_refs.get_mut(&(ext_id as u32)) {
                extra.retain_mut(|r| {
                    if r.family == family {
                        r.local = r.local.and_not(mask);
                        touched = true;
                    }
                    !r.local.is_empty()
                });
                if extra.is_empty() {
                    self.extra_refs.remove(&(ext_id as u32));
                }
            }
            if touched {
                self.recheck_tombstone(ext_id as u32);
            }
        }
    }

    pub fn copy_local_slot(&mut self, family: u16, from: u8, to: u8) {
        if to >= 64 {
            self.ensure_refs_hi();
        }
        let has_hi = !self.refs_hi.is_empty();
        for i in 0..self.refs.len() {
            if self.refs[i].family == family {
                let mut lb = self.ref_local_bits_at(i);
                lb.copy_bit(from, to);
                self.refs[i].local_lo = lb.lo;
                if has_hi {
                    self.refs_hi[i] = lb.hi;
                }
            }
        }
        for extra in self.extra_refs.values_mut() {
            for r in extra.iter_mut() {
                if r.family == family {
                    r.local.copy_bit(from, to);
                }
            }
        }
    }

    fn recheck_tombstone(&mut self, ext_id: u32) {
        if self.sectors[ext_id as usize] == 0 {
            return;
        }
        let any = self
            .try_for_each_ref(ext_id, |_, _, _| ControlFlow::Break(()))
            .is_break();
        if !any {
            self.sectors[ext_id as usize] = 0;
            self.live_count = self.live_count.saturating_sub(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_parallel_handles_high_slots_reflinks_and_live_tombstone_revival() {
        let mut fam0 = FamilyTree::new_empty(0, "/".to_string());
        for g in 0..70 {
            fam0.register_local_slot(g).unwrap();
        }
        fam0.inums = vec![256, 300, 301];
        fam0.sorted_base_len = 3;

        let mut fam1 = FamilyTree::new_empty(1, "/home".to_string());
        fam1.register_local_slot(70).unwrap();
        fam1.inums = vec![256, 500];
        fam1.sorted_base_len = 2;

        let hi_mask = LocalBits::single(0)
            .or(LocalBits::single(63))
            .or(LocalBits::single(64))
            .or(LocalBits::single(69));
        let raw_chunks = vec![
            vec![
                // Duplicate (bytenr, family, inode) entries merge bitmasks.
                RawExtRef {
                    bytenr: 4096 * 100,
                    sectors: 8,
                    inode_idx: 1,
                    family: 0,
                    local_lo: LocalBits::single(0).or(LocalBits::single(63)).lo,
                    local_hi: 0,
                },
                RawExtRef {
                    bytenr: 4096 * 100,
                    sectors: 8,
                    inode_idx: 1,
                    family: 0,
                    local_lo: 0,
                    local_hi: LocalBits::single(64).or(LocalBits::single(69)).hi,
                },
                // Cross-family reflink to the same physical extent!
                RawExtRef {
                    bytenr: 4096 * 100,
                    sectors: 8,
                    inode_idx: 1,
                    family: 1,
                    local_lo: 1,
                    local_hi: 0,
                },
            ],
            vec![RawExtRef {
                bytenr: 4096 * 200,
                sectors: 16,
                inode_idx: 2,
                family: 0,
                local_lo: 0,
                local_hi: LocalBits::single(68).hi,
            }],
        ];

        let mut families = vec![fam0, fam1];
        let mut table = ExtentTable::build_parallel(raw_chunks, &mut families).unwrap();

        assert_eq!(table.len(), 2);
        assert!(!table.refs_hi.is_empty());

        let id100 = table.bytenr_to_id(4096 * 100).unwrap();
        let id200 = table.bytenr_to_id(4096 * 200).unwrap();
        assert_eq!(table.bytes(id100), 8 * 4096);
        assert_eq!(table.bytes(id200), 16 * 4096);

        let mut refs100 = Vec::new();
        table.for_each_ref(id100, |f, ino, lb| refs100.push((f, ino, lb)));
        assert_eq!(
            refs100,
            vec![(0, 1, hi_mask), (1, 1, LocalBits::single(0))]
        );

        // Reverse CSR per family.
        let mut f0_i1_exts = Vec::new();
        families[0].for_each_file_ext(1, |eid| f0_i1_exts.push(eid));
        assert_eq!(f0_i1_exts, vec![id100]);

        // Copy high slot 68 -> 127, clear 68, then clear 127 -> tombstones id200.
        table.copy_local_slot(0, 68, 127);
        table.clear_local_slot(0, 68);
        assert_eq!(table.len(), 2);
        table.clear_ref_mask_live(id200, 0, 2, LocalBits::single(127));
        assert_eq!(table.len(), 1);
        assert_eq!(table.bytes(id200), 0);

        // Revive tombstoned extent via `add_ref_live`.
        let revived = table.add_ref_live(4096 * 200, 16 * 4096, 0, 2, LocalBits::single(120));
        assert_eq!(revived, id200);
        assert_eq!(table.len(), 2);
        assert_eq!(table.bytes(id200), 16 * 4096);

        // Brand-new extent added live via `add_ref_live`.
        let id300 = table.add_ref_live(4096 * 300, 4 * 4096, 1, 1, LocalBits::single(0));
        assert_eq!(table.bytenr_to_id(4096 * 300), Some(id300));
        assert_eq!(table.len(), 3);
    }
}
