//! Validate the reference model against the kernel on a disposable Btrfs mount.

use super::*;
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

const SECTOR_SIZE: u64 = 4096;
const FILE_STRIDE: u64 = 8 * SECTOR_SIZE;
const FS_IOC_FIEMAP: libc::c_ulong = 0xc020_660b;
const FIEMAP_FLAG_SYNC: u32 = 1;
const FIEMAP_EXTENT_LAST: u32 = 1;
const FIEMAP_EXTENT_SHARED: u32 = 0x2000;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MapExtent {
    logical: u64,
    physical: u64,
    length: u64,
    reserved64: [u64; 2],
    flags: u32,
    reserved: [u32; 3],
}

#[repr(C)]
struct Fiemap {
    start: u64,
    length: u64,
    flags: u32,
    mapped: u32,
    capacity: u32,
    reserved: u32,
    extents: [MapExtent; 8],
}

fn fiemap(file: &File) -> io::Result<Fiemap> {
    let mut map = Fiemap {
        start: 0,
        length: u64::MAX,
        flags: FIEMAP_FLAG_SYNC,
        mapped: 0,
        capacity: 8,
        reserved: 0,
        extents: [MapExtent::default(); 8],
    };
    // The ioctl's fixed-size header is followed by space for capacity extent records.
    if unsafe { libc::ioctl(file.as_raw_fd(), FS_IOC_FIEMAP, &mut map) } == -1 {
        return Err(io::Error::last_os_error());
    }
    if map.mapped >= map.capacity {
        return Err(io::Error::other("FIEMAP buffer exhausted"));
    }
    Ok(map)
}

fn btrfs(args: &[&str], paths: &[&Path]) -> io::Result<String> {
    let output = Command::new("btrfs").args(args).args(paths).output()?;
    if !output.status.success() {
        return Err(io::Error::other(format!(
            "btrfs {} {paths:?}: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr).trim(),
        )));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn data_used(mount: &Path) -> io::Result<u64> {
    let df = btrfs(&["filesystem", "df", "--raw"], &[mount])?;
    df.lines()
        .find_map(|line| {
            line.strip_prefix("Data, single:")?
                .split_once("used=")?
                .1
                .parse()
                .ok()
        })
        .ok_or_else(|| io::Error::other(format!("missing single-profile data usage in {df:?}")))
}

struct Fixture {
    mount: PathBuf,
    dir: PathBuf,
    live: [PathBuf; CONFIGS.len()],
    snapshots: [BTreeMap<u64, PathBuf>; CONFIGS.len()],
}

impl Fixture {
    fn new(mount: PathBuf) -> io::Result<Self> {
        static NEXT_CASE: AtomicUsize = AtomicUsize::new(0);
        let case = NEXT_CASE.fetch_add(1, Ordering::Relaxed);
        let dir = mount.join(format!("case-{}-{case}", std::process::id()));
        fs::create_dir(&dir)?;
        let fixture = Self {
            live: CONFIGS.map(|name| dir.join(name)),
            snapshots: Default::default(),
            mount,
            dir,
        };
        for path in &fixture.live {
            btrfs(&["subvolume", "create"], &[path])?;
        }
        Ok(fixture)
    }

    fn path(&self, entry: Entry) -> PathBuf {
        self.live[entry.family].join(char::from(name_bytes(entry.name)).to_string())
    }

    fn apply(&mut self, model: &Model, op: Operation) -> io::Result<()> {
        match op {
            Operation::Write(entry, block) => {
                let path = self.path(entry);
                let file = fs::OpenOptions::new()
                    .create(true)
                    .truncate(false)
                    .write(true)
                    .open(path)?;
                let offset = u64::from(block) * FILE_STRIDE;
                punch(&file, offset)?;
                let extent = model.next_extent;
                file.write_all_at(&contents(extent), offset)?;
                file.sync_data()?;
            }
            Operation::Punch(entry, block) => {
                let path = self.path(entry);
                if path.try_exists()? {
                    let file = fs::OpenOptions::new().write(true).open(path)?;
                    punch(&file, u64::from(block) * FILE_STRIDE)?;
                    file.sync_data()?;
                }
            }
            Operation::Link(src, dst) => {
                let dst = self.path(Entry { name: dst, ..src });
                let src = self.path(src);
                if src.try_exists()? && !dst.try_exists()? {
                    fs::hard_link(src, dst)?;
                }
            }
            Operation::Reflink(src, dst) => {
                let src = self.path(src);
                let dst = self.path(dst);
                if src.try_exists()? && !dst.try_exists()? {
                    let output = Command::new("cp")
                        .arg("--reflink=always")
                        .arg(&src)
                        .arg(&dst)
                        .output()?;
                    if !output.status.success() {
                        return Err(io::Error::other(format!(
                            "reflink {src:?} to {dst:?}: {}",
                            String::from_utf8_lossy(&output.stderr).trim(),
                        )));
                    }
                }
            }
            Operation::Rename(src, dst) => {
                let dst = self.path(Entry { name: dst, ..src });
                let src = self.path(src);
                if src.try_exists()? {
                    fs::rename(src, dst)?;
                }
            }
            Operation::Unlink(entry) => {
                let path = self.path(entry);
                if path.try_exists()? {
                    fs::remove_file(path)?;
                }
            }
            Operation::Snapshot(family) => {
                if self.snapshots[family].len() < MAX_SNAPSHOTS {
                    let number = model.next_snapshot;
                    let path = self.dir.join(format!("snapshot-{number}"));
                    btrfs(
                        &["subvolume", "snapshot", "-r"],
                        &[&self.live[family], &path],
                    )?;
                    self.snapshots[family].insert(number, path);
                }
            }
            Operation::DeleteSnapshot(family, position) => {
                if let Some((&number, path)) = self.snapshots[family].iter().nth(position) {
                    btrfs(&["subvolume", "delete"], &[path])?;
                    self.snapshots[family].remove(&number);
                }
            }
        }
        Ok(())
    }

    fn sync(&self) -> io::Result<()> {
        btrfs(&["filesystem", "sync"], &[&self.mount])?;
        btrfs(&["subvolume", "sync"], &[&self.mount])?;
        btrfs(&["filesystem", "sync"], &[&self.mount])?;
        Ok(())
    }

    fn remove_subvolumes(&mut self) -> io::Result<()> {
        let paths: Vec<_> = self
            .snapshots
            .iter()
            .flat_map(|snaps| snaps.values())
            .chain(self.live.iter())
            .filter(|path| path.exists())
            .map(PathBuf::as_path)
            .collect();
        if !paths.is_empty() {
            btrfs(&["subvolume", "delete"], &paths)?;
        }
        self.sync()?;
        fs::remove_dir(&self.dir)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        if self.dir.exists()
            && let Err(error) = self.remove_subvolumes()
        {
            eprintln!("could not clean up Btrfs fixture {:?}: {error}", self.dir);
        }
    }
}

fn punch(file: &File, offset: u64) -> io::Result<()> {
    // The unused space between modeled extents prevents neighboring writes from merging.
    let status = unsafe {
        libc::fallocate(
            file.as_raw_fd(),
            libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
            offset as libc::off_t,
            FILE_STRIDE as libc::off_t,
        )
    };
    if status == -1 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

fn contents(extent: Extent) -> Vec<u8> {
    vec![extent as u8; (u64::from(sectors(extent)) * SECTOR_SIZE) as usize]
}

fn check_layout(fixture: &Fixture, model: &Model) -> TestCaseResult {
    let mut physical_by_extent = BTreeMap::new();
    let mut extent_by_physical = BTreeMap::new();
    for (family, snapshot, tree) in model.trees() {
        let path = match snapshot {
            None => &fixture.live[family],
            Some(number) => fixture.snapshots[family]
                .get(&number)
                .ok_or_else(|| TestCaseError::fail(format!("missing snapshot {number}")))?,
        };
        let expected_names: BTreeSet<_> = tree
            .names
            .keys()
            .map(|&name| char::from(name_bytes(name)).to_string().into())
            .collect();
        let actual_names: BTreeSet<_> = fs::read_dir(path)?
            .map(|entry| entry.map(|entry| entry.file_name()))
            .collect::<io::Result<_>>()?;
        prop_assert_eq!(actual_names, expected_names, "paths in {:?}", path);

        let mut inode_numbers = BTreeMap::new();
        let mut model_inodes = BTreeMap::new();
        for (&name, &inode) in &tree.names {
            let file_path = path.join(char::from(name_bytes(name)).to_string());
            let file = File::open(&file_path)?;
            let stat_inode = file.metadata()?.ino();
            prop_assert_eq!(
                *inode_numbers.entry(inode).or_insert(stat_inode),
                stat_inode,
                "hardlink {:?}",
                file_path
            );
            prop_assert_eq!(
                *model_inodes.entry(stat_inode).or_insert(inode),
                inode,
                "distinct inode {:?}",
                file_path
            );

            let map = fiemap(&file)?;
            let blocks = &tree.files[&inode];
            prop_assert_eq!(
                map.mapped as usize,
                blocks.len(),
                "extent count for {:?}",
                file_path
            );
            for ((&block, &extent), actual) in
                blocks.iter().zip(&map.extents[..map.mapped as usize])
            {
                let offset = u64::from(block) * FILE_STRIDE;
                let expected = contents(extent);
                prop_assert_eq!(
                    actual.flags & !(FIEMAP_EXTENT_LAST | FIEMAP_EXTENT_SHARED),
                    0
                );
                prop_assert_eq!(actual.logical, offset, "extent offset for {:?}", file_path);
                prop_assert_eq!(
                    actual.length,
                    expected.len() as u64,
                    "extent length for {:?}",
                    file_path
                );
                prop_assert_ne!(actual.physical, 0);
                prop_assert_eq!(
                    *physical_by_extent.entry(extent).or_insert(actual.physical),
                    actual.physical,
                    "shared extent for {:?}",
                    file_path
                );
                prop_assert_eq!(
                    *extent_by_physical.entry(actual.physical).or_insert(extent),
                    extent,
                    "distinct extent for {:?}",
                    file_path
                );
                let mut actual_bytes = vec![0; expected.len()];
                file.read_exact_at(&mut actual_bytes, offset)?;
                prop_assert!(
                    actual_bytes == expected,
                    "file contents at {:?}:{offset}",
                    file_path
                );
            }
        }
    }
    Ok(())
}

fn check_reclaim(fixture: &Fixture, model: &Model, masks: [u8; CONFIGS.len()]) -> TestCaseResult {
    let mut selected = BTreeSet::new();
    let mut delete_paths = Vec::new();
    for (family, mask) in masks.into_iter().enumerate() {
        for (i, (&number, path)) in fixture.snapshots[family].iter().enumerate() {
            if mask & (1 << i) != 0 {
                selected.insert(number);
                delete_paths.push(path.as_path());
            }
        }
    }
    let before: BTreeSet<_> = model
        .trees()
        .flat_map(|(_, _, tree)| tree.allocations(|_| true))
        .collect();
    let after: BTreeSet<_> = model
        .trees()
        .filter(|(_, snapshot, _)| snapshot.is_none_or(|number| !selected.contains(&number)))
        .flat_map(|(_, _, tree)| tree.allocations(|_| true))
        .collect();

    fixture.sync()?;
    let before_used = data_used(&fixture.mount)?;
    prop_assert_eq!(
        before_used,
        bytes(before.iter().copied()),
        "kernel data bytes before deletion"
    );
    if !delete_paths.is_empty() {
        btrfs(&["subvolume", "delete"], &delete_paths)?;
        fixture.sync()?;
    }
    let after_used = data_used(&fixture.mount)?;
    prop_assert_eq!(
        after_used,
        bytes(after.iter().copied()),
        "kernel data bytes after deleting {:?}",
        selected
    );
    prop_assert_eq!(
        before_used - after_used,
        bytes(before.difference(&after).copied())
    );
    Ok(())
}

fn config() -> ProptestConfig {
    let mut config = ProptestConfig::default();
    if std::env::var_os("PROPTEST_CASES").is_none() {
        config.cases = 24;
    }
    // The guest is ephemeral. The launcher prints the seed for replay on the host.
    config.failure_persistence = None;
    config
}

proptest! {
    #![proptest_config(config())]

    #[test]
    #[ignore = "requires a disposable Btrfs mount (scripts/test-btrfs-reference-model.sh)"]
    fn reference_model_matches_real_btrfs(
        ops in prop::collection::vec(operation(), 1..25),
        masks in any::<[u8; CONFIGS.len()]>(),
    ) {
        let mount = std::env::var_os("FLOCK_BTRFS_TEST_MOUNT")
            .map(PathBuf::from)
            .ok_or_else(|| TestCaseError::fail("set FLOCK_BTRFS_TEST_MOUNT to an empty disposable Btrfs filesystem"))?;
        prop_assert_eq!(data_used(&mount)?, 0, "test requires an empty, dedicated filesystem");
        let mut fixture = Fixture::new(mount)?;
        let mut model = Model::new();
        let left = Entry { family: 0, name: 0 };
        let right = Entry { family: 1, name: 0 };
        let prefix = [
            Operation::Write(left, 0),
            Operation::Write(right, 0),
            Operation::Snapshot(0),
            Operation::Snapshot(0),
            Operation::Unlink(left),
        ];
        for (step, op) in prefix.into_iter().chain(ops).enumerate() {
            let context = |error| TestCaseError::fail(format!("after operation {step} ({op:?}): {error}"));
            fixture.apply(&model, op).map_err(TestCaseError::from).map_err(context)?;
            model.apply(op);
            check_layout(&fixture, &model).map_err(context)?;
        }
        check_reclaim(&fixture, &model, masks)?;
        fixture.remove_subvolumes()?;
    }
}
