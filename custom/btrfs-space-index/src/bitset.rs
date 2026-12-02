//! Compact family-local 128-bit slot bitset (`LocalBits`).
//!
//! Stored split as `lo: Vec<u64>` + lazy `hi: Vec<u64>` inside CSR arenas so families with
//! `<= 64` subvolumes pay only `8 B`, and 1-slot unsnapshotted families pay `0 B`.

/// Maximum active subvolumes (snapshots + live) within a single subvolume family.
pub const MAX_FAMILY_SLOTS: usize = 128;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LocalBits {
    pub lo: u64,
    pub hi: u64,
}

impl LocalBits {
    pub const EMPTY: Self = Self { lo: 0, hi: 0 };
    pub const SLOT0: Self = Self { lo: 1, hi: 0 };

    #[inline]
    pub const fn single(local_slot: u8) -> Self {
        debug_assert!((local_slot as usize) < MAX_FAMILY_SLOTS);
        if local_slot < 64 {
            Self {
                lo: 1u64 << local_slot,
                hi: 0,
            }
        } else {
            Self {
                lo: 0,
                hi: 1u64 << (local_slot - 64),
            }
        }
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        (self.lo | self.hi) == 0
    }

    #[inline]
    pub const fn has(self, local_slot: u8) -> bool {
        debug_assert!((local_slot as usize) < MAX_FAMILY_SLOTS);
        if local_slot < 64 {
            (self.lo & (1u64 << local_slot)) != 0
        } else {
            (self.hi & (1u64 << (local_slot - 64))) != 0
        }
    }

    #[inline]
    pub fn set(&mut self, local_slot: u8) {
        debug_assert!((local_slot as usize) < MAX_FAMILY_SLOTS);
        if local_slot < 64 {
            self.lo |= 1u64 << local_slot;
        } else {
            self.hi |= 1u64 << (local_slot - 64);
        }
    }

    #[inline]
    pub fn clear(&mut self, local_slot: u8) {
        debug_assert!((local_slot as usize) < MAX_FAMILY_SLOTS);
        if local_slot < 64 {
            self.lo &= !(1u64 << local_slot);
        } else {
            self.hi &= !(1u64 << (local_slot - 64));
        }
    }

    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        ((self.lo & other.lo) | (self.hi & other.hi)) != 0
    }

    #[inline]
    pub const fn is_subset_of(self, superset: Self) -> bool {
        ((self.lo & !superset.lo) | (self.hi & !superset.hi)) == 0
    }

    #[inline]
    pub const fn or(self, other: Self) -> Self {
        Self {
            lo: self.lo | other.lo,
            hi: self.hi | other.hi,
        }
    }

    #[inline]
    pub const fn and(self, other: Self) -> Self {
        Self {
            lo: self.lo & other.lo,
            hi: self.hi & other.hi,
        }
    }

    #[inline]
    pub const fn and_not(self, other: Self) -> Self {
        Self {
            lo: self.lo & !other.lo,
            hi: self.hi & !other.hi,
        }
    }

    #[inline]
    pub const fn count(self) -> u32 {
        self.lo.count_ones() + self.hi.count_ones()
    }

    #[inline]
    pub fn copy_bit(&mut self, from: u8, to: u8) {
        if self.has(from) {
            self.set(to);
        } else {
            self.clear(to);
        }
    }

    #[inline]
    pub fn iter(self) -> LocalBitsIter {
        LocalBitsIter {
            lo: self.lo,
            hi: self.hi,
        }
    }
}

pub struct LocalBitsIter {
    lo: u64,
    hi: u64,
}

impl Iterator for LocalBitsIter {
    type Item = u8;

    #[inline]
    fn next(&mut self) -> Option<u8> {
        if self.lo != 0 {
            let b = self.lo.trailing_zeros() as u8;
            self.lo &= self.lo - 1;
            return Some(b);
        }
        if self.hi != 0 {
            let b = 64 + self.hi.trailing_zeros() as u8;
            self.hi &= self.hi - 1;
            return Some(b);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_bits_work_across_both_words() {
        let mut a = LocalBits::EMPTY;
        a.set(0);
        a.set(63);
        a.set(64);
        a.set(127);
        assert_eq!(a.count(), 4);
        assert!(a.has(64));
        assert!(!a.has(65));
        assert_eq!(a.iter().collect::<Vec<_>>(), vec![0, 63, 64, 127]);

        let mut b = LocalBits::EMPTY;
        b.set(0);
        b.set(127);
        assert!(b.is_subset_of(a));
        assert!(!a.is_subset_of(b));

        a.copy_bit(64, 100);
        assert!(a.has(100));
        a.clear(64);
        assert!(!a.has(64));
    }
}
