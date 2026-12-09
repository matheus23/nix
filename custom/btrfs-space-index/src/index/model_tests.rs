//! Reference model for named files, hardlinks, and whole allocated data extents.
//! Inputs enter the index after tree scanning, where scans yield complete directory
//! listings and extent sets for dirty files. The oracle counts reachability from paths.

use super::*;
use proptest::prelude::*;
use proptest::test_runner::TestCaseResult;
use std::collections::BTreeSet;

mod real_btrfs;
mod storage;
mod sync;
// Exercise the actual Storage worker in the lightweight crate's test binary.
#[allow(dead_code)]
#[path = "../../../flock-top/src/storage.rs"]
mod storage_worker;

const CONFIGS: [&str; 2] = ["left", "right"];
const MAX_SNAPSHOTS: usize = 4;
const FILE_NAMES: u8 = 6;

type Name = u8;
type Inode = u64;
type Extent = u64;
type Blocks = BTreeMap<u8, Extent>;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Tree {
    names: BTreeMap<Name, Inode>,
    files: BTreeMap<Inode, Blocks>,
}

impl Tree {
    fn remove(&mut self, name: Name) {
        if let Some(inode) = self.names.remove(&name)
            && !self.names.values().any(|&link| link == inode)
        {
            self.files.remove(&inode);
        }
    }

    fn allocations<'a>(
        &'a self,
        keep: impl Fn(Name) -> bool + 'a,
    ) -> impl Iterator<Item = Extent> + 'a {
        self.names
            .iter()
            .filter(move |&(&name, _)| keep(name))
            .flat_map(|(_, inode)| self.files[inode].values().copied())
    }
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    family: usize,
    name: Name,
}

#[derive(Clone, Copy, Debug)]
enum Operation {
    Write(Entry, u8),
    Punch(Entry, u8),
    Link(Entry, Name),
    Reflink(Entry, Entry),
    Rename(Entry, Name),
    Unlink(Entry),
    Snapshot(usize),
    DeleteSnapshot(usize, usize),
}

fn entry() -> impl Strategy<Value = Entry> {
    (0..CONFIGS.len(), 0..FILE_NAMES).prop_map(|(family, name)| Entry { family, name })
}

fn operation() -> impl Strategy<Value = Operation> {
    prop_oneof![
        5 => (entry(), 0..4u8).prop_map(|(file, block)| Operation::Write(file, block)),
        2 => (entry(), 0..4u8).prop_map(|(file, block)| Operation::Punch(file, block)),
        3 => (entry(), 0..FILE_NAMES).prop_map(|(src, dst)| Operation::Link(src, dst)),
        3 => (entry(), entry()).prop_map(|(src, dst)| Operation::Reflink(src, dst)),
        3 => (entry(), 0..FILE_NAMES).prop_map(|(src, dst)| Operation::Rename(src, dst)),
        3 => entry().prop_map(Operation::Unlink),
        3 => (0..CONFIGS.len()).prop_map(Operation::Snapshot),
        2 => (0..CONFIGS.len(), 0..MAX_SNAPSHOTS)
            .prop_map(|(family, slot)| Operation::DeleteSnapshot(family, slot)),
    ]
}

#[derive(Clone)]
struct Model {
    live: [Tree; CONFIGS.len()],
    snapshots: [BTreeMap<u64, Tree>; CONFIGS.len()],
    next_inode: Inode,
    next_extent: Extent,
    next_snapshot: u64,
}

impl Model {
    fn new() -> Self {
        Self {
            live: Default::default(),
            snapshots: Default::default(),
            next_inode: ROOT_DIR_INUM + 1,
            next_extent: 1,
            next_snapshot: 1,
        }
    }

    fn apply(&mut self, operation: Operation) {
        match operation {
            Operation::Write(file, block) => {
                let tree = &mut self.live[file.family];
                let inode = *tree.names.entry(file.name).or_insert_with(|| {
                    let inode = self.next_inode;
                    self.next_inode += 1;
                    inode
                });
                tree.files
                    .entry(inode)
                    .or_default()
                    .insert(block, self.next_extent);
                self.next_extent += 1;
            }
            Operation::Punch(file, block) => {
                let tree = &mut self.live[file.family];
                if let Some(inode) = tree.names.get(&file.name) {
                    tree.files.get_mut(inode).unwrap().remove(&block);
                }
            }
            Operation::Link(src, dst) => {
                let tree = &mut self.live[src.family];
                if let Some(&inode) = tree.names.get(&src.name) {
                    tree.names.entry(dst).or_insert(inode);
                }
            }
            Operation::Reflink(src, dst) => {
                let source = &self.live[src.family];
                if let Some(&inode) = source.names.get(&src.name)
                    && !self.live[dst.family].names.contains_key(&dst.name)
                {
                    let blocks = source.files[&inode].clone();
                    let dest = &mut self.live[dst.family];
                    dest.names.insert(dst.name, self.next_inode);
                    dest.files.insert(self.next_inode, blocks);
                    self.next_inode += 1;
                }
            }
            Operation::Rename(src, dst) => {
                let tree = &mut self.live[src.family];
                if let Some(&inode) = tree.names.get(&src.name)
                    && tree.names.get(&dst) != Some(&inode)
                {
                    tree.remove(dst);
                    tree.names.remove(&src.name);
                    tree.names.insert(dst, inode);
                }
            }
            Operation::Unlink(file) => self.live[file.family].remove(file.name),
            Operation::Snapshot(family) => {
                if self.snapshots[family].len() < MAX_SNAPSHOTS {
                    self.snapshots[family].insert(self.next_snapshot, self.live[family].clone());
                    self.next_snapshot += 1;
                }
            }
            Operation::DeleteSnapshot(family, slot) => {
                let snapshots = &mut self.snapshots[family];
                if let Some(&number) = snapshots.keys().nth(slot) {
                    snapshots.remove(&number);
                }
            }
        }
    }

    fn trees(&self) -> impl Iterator<Item = (usize, Option<u64>, &Tree)> {
        self.live.iter().enumerate().flat_map(|(family, live)| {
            std::iter::once((family, None, live)).chain(
                self.snapshots[family]
                    .iter()
                    .map(move |(&number, tree)| (family, Some(number), tree)),
            )
        })
    }
}

fn sectors(extent: Extent) -> u32 {
    1 + (extent % 4) as u32
}

fn bytes(extents: impl IntoIterator<Item = Extent>) -> u64 {
    extents
        .into_iter()
        .map(|extent| u64::from(sectors(extent)) * 4096)
        .sum()
}

fn name_bytes(name: Name) -> u8 {
    b'a' + name
}

fn file_extents(blocks: &Blocks) -> impl Iterator<Item = (u64, u32)> {
    let distinct = blocks.values().copied().collect::<BTreeSet<_>>();
    distinct
        .into_iter()
        .map(|extent| (extent * 16_384, sectors(extent)))
}

fn full_scan(tree: &Tree) -> ShardData {
    let scan = delta(None, tree);
    ShardData {
        inodes: scan.dirty_inodes,
        edges: scan
            .dir_edges
            .into_iter()
            .map(|(inode, len)| (ROOT_DIR_INUM, inode, len))
            .collect(),
        name_buf: scan.dir_name_buf,
        file_ext_spans: scan.dirty_file_spans,
        file_ext_bytenrs: scan.file_ext_bytenrs,
        file_ext_sectors: scan.file_ext_sectors,
        ..Default::default()
    }
}

fn delta(before: Option<&Tree>, after: &Tree) -> FetchedDelta {
    let mut delta = FetchedDelta::default();
    if before.is_none_or(|old| old.names != after.names) {
        delta
            .dirty_inodes
            .push(ShardData::pack_inode(ROOT_DIR_INUM, true));
        delta
            .dirty_dir_spans
            .push((ROOT_DIR_INUM, 0, after.names.len() as u32, 0));
        for (&name, &inode) in &after.names {
            delta.dir_edges.push((inode, 1));
            delta.dir_name_buf.push(name_bytes(name));
        }
    }
    for (&inode, blocks) in &after.files {
        if before.and_then(|old| old.files.get(&inode)) == Some(blocks) {
            continue;
        }
        delta.dirty_inodes.push(ShardData::pack_inode(inode, false));
        let start = delta.file_ext_bytenrs.len() as u32;
        for (bytenr, size) in file_extents(blocks) {
            delta.file_ext_bytenrs.push(bytenr);
            delta.file_ext_sectors.push(size);
        }
        delta
            .dirty_file_spans
            .push((inode, start, delta.file_ext_bytenrs.len() as u32 - start));
    }
    delta
}

fn root_id(family: usize, snapshot: Option<u64>) -> u64 {
    snapshot.map_or(256 + family as u64, |number| 1000 + number)
}

fn add_slot(index: &mut BtrfsIndex, family: usize, snapshot: Option<u64>) -> u8 {
    let slot = index.alloc_slot();
    let root_id = root_id(family, snapshot);
    let config = CONFIGS[family].to_owned();
    index.subvols[slot] = Some(SubvolInfo {
        slot,
        root_id,
        parent_root_id: None,
        family_id: family as u16,
        toprel: config.clone(),
        mount_path: snapshot.is_none().then(|| format!("/{config}")),
        uuid: model_uuid(family, snapshot),
        parent_uuid: snapshot.map_or(NIL_UUID, |_| model_uuid(family, None)),
        received_uuid: NIL_UUID,
        is_readonly: snapshot.is_some(),
        is_snapshot: snapshot.is_some(),
        generation: 0,
        ctransid: 0,
        otransid: snapshot.unwrap_or(0),
        otime_sec: 0,
        indexed_gen: 0,
        snapper: snapshot.map(|num| SnapperMeta {
            config,
            num,
            date: String::new(),
            cleanup: String::new(),
            description: String::new(),
        }),
    });
    index.root_id_to_slot.insert(root_id, slot);
    index.families[family].register_local_slot(slot).unwrap()
}

fn model_uuid(family: usize, snapshot: Option<u64>) -> [u8; 16] {
    u128::from(root_id(family, snapshot)).to_le_bytes()
}

fn rebuild(model: &Model) -> BtrfsIndex {
    let mut index = BtrfsIndex {
        proxy_socket: PathBuf::new(),
        health: FsHealth::default(),
        subvols: Vec::new(),
        root_id_to_slot: FxHashMap::default(),
        families: CONFIGS
            .iter()
            .enumerate()
            .map(|(family, name)| FamilyTree::new_empty(family as u16, format!("/{name}")))
            .collect(),
        extents: ExtentTable::default(),
        build_stats: BuildStats::default(),
        pending_sync: SyncStats::default(),
    };
    let mut refs = Vec::new();
    for (family, live) in model.live.iter().enumerate() {
        let live_slot = add_slot(&mut index, family, None);
        let scans = vec![full_scan(live)];
        if model.snapshots[family].is_empty() {
            refs.push(build_single_slot_family_fast(&mut index.families[family], scans).0);
            continue;
        }
        let mut builder = FamilyBuilder::new(family as u16);
        builder.apply_first_full_scan(scans, LocalBits::single(live_slot));
        for (&number, tree) in &model.snapshots[family] {
            let local = add_slot(&mut index, family, Some(number));
            builder.apply_subsequent_full_scan(vec![full_scan(tree)], LocalBits::single(local));
        }
        refs.push(builder.freeze_into(&mut index.families[family]));
    }
    index.extents = ExtentTable::build_parallel(refs, &mut index.families).unwrap();
    index.recompute_role_masks();
    index
}

fn advance(index: &mut BtrfsIndex, model: &mut Model, op: Operation) {
    match op {
        Operation::Snapshot(family) => {
            let number = model.next_snapshot;
            let previous = model.snapshots[family]
                .last_key_value()
                .map(|(&number, _)| number);
            model.apply(op);
            let Some(tree) = model.snapshots[family].get(&number) else {
                return;
            };
            let local = add_slot(index, family, Some(number));
            let previous_tree = previous.map(|num| {
                let base_slot = index.root_id_to_slot[&root_id(family, Some(num))];
                let base = index.families[family].local_slot_of(base_slot).unwrap();
                index.families[family].copy_local_slot(base, local);
                index.extents.copy_local_slot(family as u16, base, local);
                &model.snapshots[family][&num]
            });
            reconcile_live_delta(
                &mut index.families[family],
                &mut index.extents,
                local,
                LocalBits::single(local),
                delta(previous_tree, tree),
            );
        }
        Operation::DeleteSnapshot(family, position) => {
            if let Some(&number) = model.snapshots[family].keys().nth(position) {
                index.remove_slot(index.root_id_to_slot[&root_id(family, Some(number))]);
            }
            model.apply(op);
        }
        Operation::Write(entry, _)
        | Operation::Punch(entry, _)
        | Operation::Link(entry, _)
        | Operation::Reflink(_, entry)
        | Operation::Rename(entry, _)
        | Operation::Unlink(entry) => {
            let family = entry.family;
            let before = model.live[family].clone();
            model.apply(op);
            let slot = index.root_id_to_slot[&root_id(family, None)];
            let fam = &mut index.families[family];
            let local = fam.local_slot_of(slot).unwrap();
            reconcile_live_delta(
                fam,
                &mut index.extents,
                local,
                LocalBits::single(local),
                delta(Some(&before), &model.live[family]),
            );
        }
    }
    index.recompute_role_masks();
}

fn check_index(index: &BtrfsIndex, model: &Model) -> TestCaseResult {
    prop_assert_eq!(index.active_subvol_count(), model.trees().count());
    let summary = index.summary();
    let live: BTreeSet<_> = model
        .trees()
        .filter(|(_, s, _)| s.is_none())
        .flat_map(|(_, _, tree)| tree.allocations(|_| true))
        .collect();
    let snapshots: BTreeSet<_> = model
        .trees()
        .filter(|(_, s, _)| s.is_some())
        .flat_map(|(_, _, tree)| tree.allocations(|_| true))
        .collect();
    let all: BTreeSet<_> = live.union(&snapshots).copied().collect();
    prop_assert_eq!(summary.total_indexed_data_bytes, bytes(all.iter().copied()));
    prop_assert_eq!(summary.unique_extents, all.len());
    prop_assert_eq!(
        summary.ghost_bytes,
        bytes(snapshots.difference(&live).copied())
    );
    prop_assert_eq!(
        summary.shared_live_snap_bytes,
        bytes(live.intersection(&snapshots).copied())
    );
    prop_assert_eq!(
        summary.live_only_bytes + summary.unsnapshotted_bytes,
        bytes(live.difference(&snapshots).copied())
    );

    for (family, config) in CONFIGS.iter().enumerate() {
        let dir = format!("/{config}");
        let explorer = index.explore(Some(&dir)).map_err(TestCaseError::fail)?;
        for name in 0..FILE_NAMES {
            let letter = char::from(name_bytes(name));
            let path = format!("{dir}/{letter}");
            let row = explorer.rows.iter().find(|row| row.full_path == path);
            let in_live = model.live[family].names.contains_key(&name);
            let in_snapshots = model.snapshots[family]
                .values()
                .filter(|tree| tree.names.contains_key(&name))
                .count();
            let referenced: BTreeSet<_> = model
                .trees()
                .filter(|(fam, _, _)| *fam == family)
                .flat_map(|(_, _, tree)| tree.allocations(|key| key == name))
                .collect();
            // Explorer omits zero-byte historical entries. Inspect resolves them by name.
            prop_assert_eq!(
                row.is_some(),
                in_live || !referenced.is_empty(),
                "Explorer visibility of {}",
                path
            );
            let inspect = index.inspect(&path);
            prop_assert_eq!(
                inspect.is_ok(),
                in_live || in_snapshots > 0,
                "Inspect presence of {}",
                path
            );
            let Ok(inspect) = inspect else { continue };
            prop_assert_eq!(inspect.is_ghost, !in_live, "ghost status for {}", path);
            prop_assert_eq!(
                inspect.snapshot_count as usize,
                in_snapshots,
                "snapshot count for {}",
                path
            );
            if let Some(row) = row {
                prop_assert_eq!(
                    row.is_ghost,
                    inspect.is_ghost,
                    "Explorer ghost status for {}",
                    path
                );
                prop_assert_eq!(
                    row.snapshot_count,
                    inspect.snapshot_count,
                    "Explorer snapshot count for {}",
                    path
                );
            }
            let remaining_live_rm: BTreeSet<_> = model
                .trees()
                .flat_map(|(fam, s, tree)| {
                    tree.allocations(move |key| fam != family || s.is_some() || key != name)
                })
                .collect();
            let remaining_scrub: BTreeSet<_> = model
                .trees()
                .flat_map(|(fam, _, tree)| {
                    tree.allocations(move |key| fam != family || key != name)
                })
                .collect();
            for space in row
                .into_iter()
                .map(|row| &row.space)
                .chain([&inspect.space])
            {
                prop_assert_eq!(
                    space.total_bytes,
                    bytes(referenced.iter().copied()),
                    "total for {}",
                    path
                );
                prop_assert_eq!(
                    space.reclaim_live_bytes,
                    bytes(all.difference(&remaining_live_rm).copied()),
                    "live reclaim for {}",
                    path
                );
                prop_assert_eq!(
                    space.reclaim_scrub_bytes,
                    bytes(all.difference(&remaining_scrub).copied()),
                    "scrub reclaim for {}",
                    path
                );
                prop_assert_eq!(
                    space.shared_elsewhere_bytes,
                    bytes(referenced.intersection(&remaining_scrub).copied()),
                    "external sharing for {}",
                    path
                );
            }
        }

        let numbers: Vec<_> = model.snapshots[family].keys().copied().collect();
        let cliff = index.snapshots_cliff(config);
        prop_assert_eq!(
            cliff
                .iter()
                .map(|row| row.snapper.as_ref().unwrap().num)
                .collect::<Vec<_>>(),
            numbers.as_slice()
        );
        for mask in 0usize..(1 << numbers.len()) {
            let selected: Vec<_> = numbers
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, &number)| number)
                .collect();
            let remaining: BTreeSet<_> = model
                .trees()
                .filter(|(fam, s, _)| {
                    *fam != family || s.is_none_or(|num| !selected.contains(&num))
                })
                .flat_map(|(_, _, tree)| tree.allocations(|_| true))
                .collect();
            let expected = bytes(all.difference(&remaining).copied());
            let what_if = index.what_if_snapshots(config, &selected);
            prop_assert_eq!(
                what_if.total_reclaimed_bytes,
                expected,
                "{} snapshots {:?}",
                config,
                selected
            );
            prop_assert_eq!(what_if.selected_count, selected.len());
            let exclusive: u64 = cliff
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, row)| row.exclusive_bytes)
                .sum();
            prop_assert_eq!(what_if.individual_exclusive_sum, exclusive);
            prop_assert_eq!(
                what_if.shared_among_selected_bytes,
                expected.saturating_sub(exclusive)
            );
            if mask.is_power_of_two() {
                prop_assert_eq!(
                    cliff[mask.trailing_zeros() as usize].exclusive_bytes,
                    expected
                );
            }
            if mask != 0 && (mask + 1).is_power_of_two() {
                prop_assert_eq!(cliff[selected.len() - 1].cumulative_pruned_bytes, expected);
            }
        }
    }
    Ok(())
}

proptest! {
    #[test]
    fn indexed_space_matches_the_reference_model(ops in prop::collection::vec(operation(), 1..36)) {
        let mut model = Model::new();
        for family in 0..CONFIGS.len() {
            model.apply(Operation::Write(Entry { family, name: 0 }, 0));
        }
        let mut index = rebuild(&model);
        for (step, &op) in ops.iter().enumerate() {
            advance(&mut index, &mut model, op);
            check_index(&index, &model)
                .map_err(|error| TestCaseError::fail(format!("after operation {step} ({op:?}): {error}")))?;
        }
        check_index(&rebuild(&model), &model)
            .map_err(|error| TestCaseError::fail(format!("after full rebuild: {error}")))?;
    }
}
