use super::*;
use crate::CancelToken;
use std::sync::{Arc, Mutex, atomic::AtomicU64};
use storage_worker::{
    StorageSnapshot, WorkerViewState, apply_incremental_queries,
    cache::{AutoRefresh, QueryCache},
};

fn refresh(
    index: &BtrfsIndex,
    view: &WorkerViewState,
    cache: &mut QueryCache,
    state: &Arc<Mutex<StorageSnapshot>>,
    cancel: &CancelToken,
) {
    apply_incremental_queries(
        index, view, cache, state, cancel, false, true, true, false, false, false,
    );
}

fn displayed_reclaim(state: &Arc<Mutex<StorageSnapshot>>) -> (u64, u64) {
    let state = state.lock().unwrap();
    (
        state.explore_view.as_ref().unwrap().rows[0]
            .space
            .reclaim_live_bytes,
        state
            .inspect_view
            .as_ref()
            .unwrap()
            .space
            .reclaim_live_bytes,
    )
}

fn live_reclaim(model: &Model, entry: Entry) -> u64 {
    let all: BTreeSet<_> = model
        .trees()
        .flat_map(|(_, _, tree)| tree.allocations(|_| true))
        .collect();
    let still_referenced: BTreeSet<_> = model
        .trees()
        .flat_map(|(family, snapshot, tree)| {
            tree.allocations(move |name| {
                family != entry.family || snapshot.is_some() || name != entry.name
            })
        })
        .collect();
    bytes(all.difference(&still_referenced).copied())
}

proptest! {
    #[test]
    fn cached_reclaim_expires_when_another_family_changes(
        name in 0..FILE_NAMES,
        extent_seed in 1..16u64,
        initial_reflink in any::<bool>(),
        toggles in 2..8usize,
    ) {
        let left = Entry { family: 0, name };
        let right = Entry { family: 1, name };
        let add = Operation::Reflink(left, right);
        let remove = Operation::Unlink(right);
        let path = format!("/left/{}", char::from(name_bytes(name)));
        let directory = Some("/left".to_owned());
        let mut model = Model::new();
        model.next_extent = extent_seed;
        model.apply(Operation::Write(left, 0));
        if initial_reflink {
            model.apply(add);
        }
        let mut has_reflink = initial_reflink;
        let mut index = rebuild(&model);
        let mut cache = QueryCache::default();
        let state = Arc::new(Mutex::new(StorageSnapshot::default()));
        let mut view = WorkerViewState::default();
        view.explore_path = directory.clone();
        view.selected_path = Some(path.clone());
        refresh(&index, &view, &mut cache, &state, &CancelToken::never());

        for _ in 0..toggles {
            let before = live_reclaim(&model, left);
            prop_assert!(!cache.note_sync_changes(&[]));
            prop_assert_eq!(displayed_reclaim(&state), (before, before));
            prop_assert_eq!(cache.inspect(&path).unwrap().space.reclaim_live_bytes, before);
            prop_assert!(cache.explore(&directory).unwrap().1);

            advance(&mut index, &mut model, if has_reflink { remove } else { add });
            has_reflink = !has_reflink;
            let after = live_reclaim(&model, left);
            prop_assert_ne!(after, before);
            prop_assert!(cache.note_sync_changes(&[1]));
            prop_assert!(cache.inspect(&path).is_none());
            let (old, current) = cache.explore(&directory).unwrap();
            prop_assert!(!current);
            prop_assert_eq!(old.rows[0].space.reclaim_live_bytes, before);

            let revision = state.lock().unwrap().revision;
            let cancelled = CancelToken::new(Arc::new(AtomicU64::new(1)), 0);
            refresh(&index, &view, &mut cache, &state, &cancelled);
            prop_assert_eq!(state.lock().unwrap().revision, revision);
            refresh(&index, &view, &mut cache, &state, &CancelToken::never());
            prop_assert_eq!(displayed_reclaim(&state), (after, after));
        }
    }

    #[test]
    fn refreshes_remember_changes_until_an_active_query_finishes(
        ticks in prop::collection::vec((0..9u64, any::<bool>(), any::<bool>(), any::<bool>()), 1..30)
    ) {
        let start = Instant::now();
        let mut refresh = AutoRefresh::new(start);
        let mut elapsed = 0;
        let mut next_allowed = 4;
        let mut latest_change = 0;
        let mut last_displayed_change = 0;
        for (i, (seconds, changed, active, cancelled)) in ticks.into_iter().enumerate() {
            elapsed += seconds;
            let now = start + Duration::from_secs(elapsed);
            if changed {
                latest_change = i + 1;
                refresh.invalidate();
            }
            let ready = refresh.ready(now, active);
            prop_assert_eq!(ready, active && elapsed >= next_allowed && latest_change > last_displayed_change,
                "at tick {} after {} seconds", i, elapsed);
            if ready {
                refresh.finished(now, cancelled);
                next_allowed = elapsed + 4;
                if !cancelled {
                    last_displayed_change = latest_change;
                }
            }
        }
        let quiet_tick = start + Duration::from_secs(next_allowed.max(elapsed));
        prop_assert_eq!(refresh.ready(quiet_tick, true), latest_change > last_displayed_change);
    }
}
