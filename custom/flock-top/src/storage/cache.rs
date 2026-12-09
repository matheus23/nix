use std::collections::HashMap;
use std::time::{Duration, Instant};

use super::{ExploreView, InspectView};

const MAX_CACHE_ENTRIES: usize = 64;
const AUTO_REFRESH_MIN_GAP: Duration = Duration::from_secs(4);

/// Explorer and Inspect account for references anywhere in the filesystem.
/// A change in one subvolume can affect results for any other subvolume.
#[derive(Default)]
pub(crate) struct QueryCache {
    generation: u64,
    explore: HashMap<Option<String>, (u64, ExploreView)>,
    inspect: HashMap<String, (u64, InspectView)>,
}

impl QueryCache {
    pub(crate) fn note_sync_changes(&mut self, changed_families: &[u16]) -> bool {
        if changed_families.is_empty() {
            return false;
        }
        self.invalidate();
        true
    }

    pub(crate) fn invalidate(&mut self) {
        self.generation += 1;
    }

    pub(crate) fn explore(&self, path: &Option<String>) -> Option<(&ExploreView, bool)> {
        self.explore
            .get(path)
            .map(|(generation, value)| (value, *generation == self.generation))
    }

    pub(crate) fn inspect(&self, path: &str) -> Option<&InspectView> {
        let (generation, value) = self.inspect.get(path)?;
        (*generation == self.generation).then_some(value)
    }

    pub(crate) fn insert_explore(&mut self, path: Option<String>, view: ExploreView) {
        if self.explore.len() >= MAX_CACHE_ENTRIES
            && !self.explore.contains_key(&path)
            && let Some(evict) = self.explore.keys().find(|key| key.is_some()).cloned()
        {
            self.explore.remove(&evict);
        }
        self.explore.insert(path, (self.generation, view));
    }

    pub(crate) fn insert_inspect(&mut self, path: String, view: InspectView) {
        if self.inspect.len() >= MAX_CACHE_ENTRIES
            && !self.inspect.contains_key(&path)
            && let Some(evict) = self.inspect.keys().next().cloned()
        {
            self.inspect.remove(&evict);
        }
        self.inspect.insert(path, (self.generation, view));
    }
}

pub(crate) struct AutoRefresh {
    last: Instant,
    pending: bool,
}

impl AutoRefresh {
    pub(crate) fn new(now: Instant) -> Self {
        Self {
            last: now,
            pending: false,
        }
    }

    pub(crate) fn invalidate(&mut self) {
        self.pending = true;
    }

    pub(crate) fn ready(&self, now: Instant, active: bool) -> bool {
        active && self.pending && now.duration_since(self.last) >= AUTO_REFRESH_MIN_GAP
    }

    pub(crate) fn finished(&mut self, now: Instant, cancelled: bool) {
        self.last = now;
        self.pending = cancelled;
    }
}
