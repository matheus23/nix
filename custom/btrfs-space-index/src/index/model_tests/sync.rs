use super::*;

/// Simulate the scanner's view at a checkpoint. Snapshots have separate immutable
/// trees and their snapshot number doubles as a distinct creation transaction.
fn discover(before: &Model, after: &Model, index: &BtrfsIndex) -> Vec<DiscoveredSubvol> {
    after
        .trees()
        .map(|(family, snapshot, _)| {
            let config = CONFIGS[family];
            let root_id = root_id(family, snapshot);
            let generation = snapshot.unwrap_or_else(|| {
                let slot = index.root_id_to_slot[&root_id];
                index.subvols[slot].as_ref().unwrap().indexed_gen
                    + u64::from(before.live[family] != after.live[family])
            });
            DiscoveredSubvol {
                root_id,
                parent_root_id: None,
                toprel: config.to_owned(),
                mount_path: snapshot.is_none().then(|| format!("/{config}")),
                uuid: model_uuid(family, snapshot),
                parent_uuid: snapshot.map_or(NIL_UUID, |_| model_uuid(family, None)),
                received_uuid: NIL_UUID,
                is_readonly: snapshot.is_some(),
                is_snapshot: snapshot.is_some(),
                generation,
                ctransid: generation,
                otransid: snapshot.unwrap_or(0),
                otime_sec: 0,
                snapper: snapshot.map(|num| SnapperMeta {
                    config: config.to_owned(),
                    num,
                    date: String::new(),
                    cleanup: String::new(),
                    description: String::new(),
                }),
            }
        })
        .collect()
}

fn check_batch(
    index: &mut BtrfsIndex,
    model: &mut Model,
    ops: Vec<Operation>,
    faults: Vec<usize>,
) -> TestCaseResult {
    let before = model.clone();
    for op in ops {
        model.apply(op);
    }
    let discovered = discover(&before, model, index);
    let mut health = FsHealth::default();
    health.data_used = bytes(
        model
            .trees()
            .flat_map(|(_, _, tree)| tree.allocations(|_| true))
            .collect::<BTreeSet<_>>(),
    );
    let before_health = index.health.data_used;
    let mut applied = before.clone();
    let mut updated = 0;
    let mut added = 0;
    let mut removed = 0;
    let mut changed = Vec::new();
    for family in 0..CONFIGS.len() {
        applied.snapshots[family].retain(|num, _| model.snapshots[family].contains_key(num));
        let live_changed = before.live[family] != model.live[family];
        let new = model.snapshots[family]
            .keys()
            .filter(|num| !before.snapshots[family].contains_key(num))
            .count();
        let gone = before.snapshots[family]
            .keys()
            .filter(|num| !model.snapshots[family].contains_key(num))
            .count();
        updated += usize::from(live_changed);
        added += new;
        removed += gone;
        if live_changed || new > 0 || gone > 0 {
            changed.push(family as u16);
        }
    }

    // The final attempt always has a working proxy. Earlier ones can disconnect
    // after any number of roots with successful scans.
    for fail_at in faults.into_iter().map(Some).chain([None]) {
        let mut fetched = 0;
        let result = index.sync_discovered(
            discovered.clone(),
            health.clone(),
            false,
            |family, extents, root, local, mask, transid| {
                if fail_at == Some(fetched) {
                    return Err(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "simulated proxy disconnect",
                    ));
                }
                fetched += 1;
                let family_id = family.family_id as usize;
                let (base, tree) = if root == root_id(family_id, None) {
                    applied.live[family_id] = model.live[family_id].clone();
                    (Some(&before.live[family_id]), &model.live[family_id])
                } else {
                    let number = root - root_id(family_id, Some(0));
                    let base = transid
                        .checked_sub(1)
                        .map(|number| &model.snapshots[family_id][&number]);
                    let tree = &model.snapshots[family_id][&number];
                    applied.snapshots[family_id].insert(number, tree.clone());
                    (base, tree)
                };
                Ok(reconcile_live_delta(
                    family,
                    extents,
                    local,
                    mask,
                    delta(base, tree),
                ))
            },
        );
        match result {
            Ok(stats) => {
                prop_assert_eq!(stats.subvols_updated, updated);
                prop_assert_eq!(stats.subvols_added, added);
                prop_assert_eq!(stats.subvols_removed, removed);
                prop_assert_eq!(stats.changed_families, changed);
                prop_assert_eq!(index.health.data_used, health.data_used);
                return check_index(index, model);
            }
            Err(error) => {
                prop_assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
                prop_assert_eq!(fail_at, Some(fetched));
                prop_assert_eq!(index.health.data_used, before_health);
                check_index(index, &applied)?;
            }
        }
    }
    unreachable!("the final sync attempt has no injected fault");
}

fn seeded_model() -> Model {
    let mut model = Model::new();
    for family in 0..CONFIGS.len() {
        model.apply(Operation::Write(Entry { family, name: 0 }, 0));
    }
    model
}

#[test]
fn retry_reports_updates_from_an_interrupted_sync_once() {
    let mut model = seeded_model();
    let mut index = rebuild(&model);
    let writes = (0..CONFIGS.len()).map(|family| Operation::Write(Entry { family, name: 0 }, 0));
    check_batch(&mut index, &mut model, writes.collect(), vec![1, 0]).unwrap();
    check_batch(&mut index, &mut model, Vec::new(), Vec::new()).unwrap();
}

#[test]
fn metadata_only_renames_are_reported_without_scanning() {
    let model = seeded_model();
    let mut index = rebuild(&model);
    let mut discovered = discover(&model, &model, &index);
    discovered[0].mount_path = Some("/renamed".to_owned());
    let stats = index
        .sync_discovered(
            discovered,
            FsHealth::default(),
            false,
            |_, _, _, _, _, _| panic!("metadata-only sync unexpectedly scanned data"),
        )
        .unwrap();
    assert_eq!(stats.changed_families, [0]);
    assert!(index.inspect("/renamed/a").is_ok());
}

proptest! {
    #[test]
    fn sync_batches_converge_and_report_changes_after_disconnects(
        batches in prop::collection::vec((
            prop::collection::vec(operation(), 1..10),
            prop::collection::vec(0..6usize, 0..3),
        ), 1..5)
    ) {
        let mut model = seeded_model();
        let mut index = rebuild(&model);
        for (batch, (ops, faults)) in batches.into_iter().enumerate() {
            check_batch(&mut index, &mut model, ops, faults)
                .map_err(|error| TestCaseError::fail(format!("after batch {batch}: {error}")))?;
        }
        check_batch(&mut index, &mut model, Vec::new(), Vec::new())?;
    }
}
