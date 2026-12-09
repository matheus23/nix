//! Unprivileged, in-memory, CoW-aware exact Btrfs space index library.
//!
//! Talks to `btrfs-ro-proxyd` over a local Unix socket (`/run/flock-disk/btrfs-ro.sock`)
//! to index all subvolumes, snapshots, hardlinks, reflinks, and deleted-from-live Ghosts,
//! supporting fast incremental `sync()` updates and millisecond UI queries.

#[cfg(test)]
extern crate self as btrfs_space_index;

pub mod bitset;
pub mod btrfs_sys;
pub mod builder;
pub mod extents;
pub mod family;
pub mod fxhash;
pub mod index;
pub mod parallel_scan;
pub mod proxy_client;
pub mod query;

pub use btrfs_sys::FsHealth;
pub use index::{
    BtrfsIndex, BuildStats, DiscoveredSubvol, SnapperMeta, SubvolInfo, SyncStats,
    discover_subvols_via_proxy,
};
pub use proxy_client::DEFAULT_PROXY_SOCKET;
pub use query::{
    CancelToken, DiskSummary, ExploreRow, ExploreView, ExternalRef, FamilySummary, GhostItem,
    InspectView, QueryError, ResolvedTarget, SnapshotRow, SnapshotTick, SpaceBreakdown,
    WhatIfResult,
};
