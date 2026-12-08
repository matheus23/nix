//! Minimal, zero-subprocess Rust Btrfs snapshot scrubber tailored for `flock-top`.
//!
//! Uses `btrfs-ro-proxyd` (~2 ms discovery) to locate subvolume families & mount paths,
//! Linux Btrfs ioctls (`BTRFS_IOC_SUBVOL_{GET,SET}FLAGS`, `BTRFS_IOC_SYNC`) with an RAII
//! read-only guard + SIGINT/SIGTERM handling, and groups multi-path deletions per snapshot
//! so each snapshot is flipped RW->RO only once.
//!
//! Progress lines streamed on stdout (flushed immediately) for `flock-top`:
//!   `PROGRESS <done>/<total> <label>`
//!   `SYNCING <mount>`
//!   `DONE <targets> <subvols>`

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{self, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};

use btrfs_space_index::{
    DEFAULT_PROXY_SOCKET, DiscoveredSubvol, btrfs_sys, discover_subvols_via_proxy,
};
use clap::Parser;

const NIL_UUID: [u8; 16] = [0; 16];
const BTRFS_EMPTY_SUBVOL_DIR_OBJECTID: u64 = 2;
const BTRFS_ROOT_DIR_INO: u64 = 256;

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

const SIGINT: i32 = 2;
const SIGTERM: i32 = 15;

unsafe extern "C" {
    fn geteuid() -> u32;
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    fn statvfs(path: *const i8, buf: *mut StatVfs) -> i32;
}

#[repr(C)]
struct StatVfs {
    f_bsize: u64,
    f_frsize: u64,
    f_blocks: u64,
    f_bfree: u64,
    f_bavail: u64,
    f_files: u64,
    f_ffree: u64,
    f_favail: u64,
    f_fsid: u64,
    f_flag: u64,
    f_namemax: u64,
    __f_spare: [i32; 6],
}

extern "C" fn handle_signal(_sig: i32) {
    INTERRUPTED.store(true, Ordering::SeqCst);
}

#[derive(Parser, Debug)]
#[command(
    name = "flock-snap-scrub",
    about = "Remove one or more paths from Btrfs snapshots (and optionally live) to reclaim space"
)]
struct Cli {
    /// Keep the live copy untouched; only scrub read-only snapshots
    #[arg(long)]
    skip_live: bool,

    /// Show what would be scrubbed without modifying anything
    #[arg(long)]
    dry_run: bool,

    /// Skip final BTRFS_IOC_SYNC
    #[arg(long)]
    no_sync: bool,

    /// Path to btrfs-ro-proxyd Unix socket
    #[arg(long, default_value = DEFAULT_PROXY_SOCKET)]
    socket: PathBuf,

    /// One or more absolute live paths to scrub
    #[arg(required = true)]
    paths: Vec<String>,
}

/// RAII guard that flips a read-only Btrfs subvolume writable on creation and ALWAYS
/// restores its original flags on drop (even on errors or SIGINT/SIGTERM cancellation).
struct RoGuard {
    dir: File,
    subvol_path: PathBuf,
    orig_flags: u64,
    was_ro: bool,
}

impl RoGuard {
    fn acquire(subvol_path: &Path) -> io::Result<Self> {
        let dir = File::open(subvol_path)?;
        let orig_flags = btrfs_sys::subvol_getflags(&dir)?;
        let was_ro = (orig_flags & btrfs_sys::BTRFS_SUBVOL_RDONLY) != 0;
        if was_ro {
            btrfs_sys::subvol_setflags(&dir, orig_flags & !btrfs_sys::BTRFS_SUBVOL_RDONLY)?;
        }
        Ok(Self {
            dir,
            subvol_path: subvol_path.to_path_buf(),
            orig_flags,
            was_ro,
        })
    }
}

impl Drop for RoGuard {
    fn drop(&mut self) {
        if self.was_ro
            && let Err(e) = btrfs_sys::subvol_setflags(&self.dir, self.orig_flags)
        {
            eprintln!(
                "warn: FAILED to restore read-only on {}: {e} -- fix manually!",
                self.subvol_path.display()
            );
        }
    }
}

fn free_bytes(mount: &Path) -> Option<u64> {
    let c_path = std::ffi::CString::new(mount.as_os_str().as_encoded_bytes()).ok()?;
    let mut st: StatVfs = unsafe { std::mem::zeroed() };
    let ret = unsafe { statvfs(c_path.as_ptr(), &mut st) };
    if ret == 0 {
        Some(st.f_bavail.saturating_mul(st.f_frsize))
    } else {
        None
    }
}

fn human_bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = n as f64;
    for u in UNITS {
        if v < 1024.0 || u == "TiB" {
            return if u == "B" {
                format!("{n} B")
            } else {
                format!("{v:.1} {u}")
            };
        }
        v /= 1024.0;
    }
    format!("{v:.1} PiB")
}

/// Normalize an absolute path and reject relative paths or `..` traversal components.
fn normalize_abs_path(raw: &str) -> Result<String, String> {
    let p = Path::new(raw);
    if !p.is_absolute() {
        return Err(format!("path must be absolute: {raw}"));
    }
    let mut parts: Vec<&str> = Vec::new();
    for comp in p.components() {
        match comp {
            Component::RootDir => {}
            Component::CurDir => {}
            Component::Normal(os) => {
                let s = os
                    .to_str()
                    .ok_or_else(|| format!("non-UTF-8 path component in {raw}"))?;
                parts.push(s);
            }
            Component::ParentDir => {
                return Err(format!("refusing path with '..' component: {raw}"));
            }
            Component::Prefix(_) => return Err(format!("unsupported path prefix: {raw}")),
        }
    }
    if parts.is_empty() {
        return Err("refusing to scrub filesystem root '/'".to_string());
    }
    Ok(format!("/{}", parts.join("/")))
}

fn strip_mount_prefix<'a>(path: &'a str, mount: &str) -> Option<&'a str> {
    if mount == "/" {
        return path.strip_prefix('/');
    }
    if path == mount {
        return Some("");
    }
    path.strip_prefix(mount)?.strip_prefix('/')
}

/// Return indices into `subvols` of all snapshots belonging to the same UUID lineage family
/// as `live_idx`, sorted oldest-first by `(otransid, root_id)`.
fn family_snapshot_indices(live_idx: usize, subvols: &[DiscoveredSubvol]) -> Vec<usize> {
    let live = &subvols[live_idx];
    if live.uuid == NIL_UUID {
        return Vec::new();
    }
    let mut adj: HashMap<[u8; 16], Vec<[u8; 16]>> = HashMap::new();
    for sv in subvols {
        if sv.parent_uuid != NIL_UUID && sv.uuid != NIL_UUID {
            adj.entry(sv.uuid).or_default().push(sv.parent_uuid);
            adj.entry(sv.parent_uuid).or_default().push(sv.uuid);
        }
    }
    let mut seen: HashSet<[u8; 16]> = HashSet::new();
    let mut q: VecDeque<[u8; 16]> = VecDeque::new();
    seen.insert(live.uuid);
    q.push_back(live.uuid);
    while let Some(u) = q.pop_front() {
        if let Some(nbrs) = adj.get(&u) {
            for &n in nbrs {
                if seen.insert(n) {
                    q.push_back(n);
                }
            }
        }
    }
    let mut out: Vec<usize> = subvols
        .iter()
        .enumerate()
        .filter(|&(i, sv)| i != live_idx && sv.is_snapshot && seen.contains(&sv.uuid))
        .map(|(i, _)| i)
        .collect();
    out.sort_by_key(|&i| (subvols[i].otransid, subvols[i].root_id));
    out
}

/// Verify no intermediate directory along `relpath` inside `subvol_root` is a symlink
/// (prevents symlink escape outside a snapshot).
fn has_symlink_parent(subvol_root: &Path, relpath: &str) -> bool {
    let mut cur = subvol_root.to_path_buf();
    let comps: Vec<&str> = relpath.split('/').filter(|s| !s.is_empty()).collect();
    if comps.len() <= 1 {
        return false;
    }
    for comp in &comps[..comps.len() - 1] {
        cur.push(comp);
        match fs::symlink_metadata(&cur) {
            Ok(meta) if meta.file_type().is_symlink() => return true,
            Ok(_) => {}
            Err(_) => return false,
        }
    }
    false
}

/// Recursively remove a file, symlink, or directory inside a subvolume without following
/// symlinks and without crossing into nested subvolumes (`st_ino == 256` or different `st_dev`).
/// Returns `(ok_fully_removed, skipped_nested_subvols)`.
fn remove_path_safe(target: &Path, subvol_dev: u64) -> io::Result<(bool, usize)> {
    if INTERRUPTED.load(Ordering::Relaxed) {
        return Ok((false, 0));
    }
    let meta = match fs::symlink_metadata(target) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok((true, 0)),
        Err(e) => return Err(e),
    };
    let ft = meta.file_type();
    if ft.is_symlink() || !ft.is_dir() {
        fs::remove_file(target)?;
        return Ok((true, 0));
    }

    // Never touch a nested subvolume root (inode 256 or different st_dev) or a Btrfs
    // empty nested-subvolume placeholder stub inside a snapshot (inode 2).
    if meta.dev() != subvol_dev
        || meta.ino() == BTRFS_ROOT_DIR_INO
        || meta.ino() == BTRFS_EMPTY_SUBVOL_DIR_OBJECTID
    {
        return Ok((false, 1));
    }

    let mut fully_removed = true;
    let mut skipped_nested = 0usize;
    for entry in fs::read_dir(target)? {
        if INTERRUPTED.load(Ordering::Relaxed) {
            return Ok((false, skipped_nested));
        }
        let entry = entry?;
        let child = entry.path();
        let (ok, nested) = remove_path_safe(&child, subvol_dev)?;
        if !ok {
            fully_removed = false;
        }
        skipped_nested += nested;
    }

    if fully_removed && !INTERRUPTED.load(Ordering::Relaxed) {
        fs::remove_dir(target)?;
    }
    Ok((fully_removed, skipped_nested))
}

fn emit_line(line: &str) {
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
}

fn resolve_scrub_target<'a>(
    norm: &'a str,
    skip_live: bool,
    subvols: &'a [DiscoveredSubvol],
) -> Result<(usize, &'a str, &'a str), String> {
    // Match longest non-snapshot live mount prefix.
    let best_live = subvols
        .iter()
        .enumerate()
        .filter_map(|(i, sv)| {
            if sv.is_snapshot {
                return None;
            }
            let mnt = sv.mount_path.as_deref()?;
            let rel = strip_mount_prefix(norm, mnt)?;
            Some((mnt.len(), i, mnt, rel))
        })
        .max_by_key(|&(len, _, _, _)| len);

    let Some((_, live_idx, live_mnt, relpath)) = best_live else {
        return Err(format!("path is not inside any mounted Btrfs subvolume: {norm}"));
    };
    if relpath.is_empty() {
        // When scrubbing snapshots only (`--skip-live`), a live nested subvolume (such as a
        // directory recently converted into an unsnapshotted subvolume) may still have
        // historical regular-directory copies at this path inside its enclosing parent's
        // snapshots. Resolve against the longest strictly enclosing live subvolume instead.
        if skip_live
            && let Some((_, parent_idx, parent_mnt, parent_rel)) = subvols
                .iter()
                .enumerate()
                .filter_map(|(i, sv)| {
                    if sv.is_snapshot {
                        return None;
                    }
                    let mnt = sv.mount_path.as_deref()?;
                    let rel = strip_mount_prefix(norm, mnt)?;
                    if rel.is_empty() {
                        return None;
                    }
                    Some((mnt.len(), i, mnt, rel))
                })
                .max_by_key(|&(len, _, _, _)| len)
        {
            return Ok((parent_idx, parent_mnt, parent_rel));
        }
        return Err(format!("refusing to scrub subvolume root itself: {norm}"));
    }
    Ok((live_idx, live_mnt, relpath))
}

fn run(cli: Cli) -> Result<ExitCode, String> {
    if unsafe { geteuid() } != 0 {
        return Err("must run as root (invoke via pkexec)".to_string());
    }

    unsafe {
        signal(SIGINT, handle_signal);
        signal(SIGTERM, handle_signal);
    }

    let (_health, subvols) = discover_subvols_via_proxy(&cli.socket).map_err(|e| {
        format!(
            "failed to discover subvolumes via {}: {e}",
            cli.socket.display()
        )
    })?;

    // Group existing target paths by subvolume index (so each snapshot is flipped RW->RO once!).
    // Key: (is_live_sort_key, otransid, root_id, subvol_idx) for oldest-first deterministic order.
    let mut plan: BTreeMap<(u8, u64, u64, usize), Vec<PathBuf>> = BTreeMap::new();
    let mut skipped_received: HashSet<u64> = HashSet::new();
    let mut skipped_live_count: usize = 0;
    let mut sync_mounts: Vec<PathBuf> = Vec::new();

    for raw in &cli.paths {
        let norm = normalize_abs_path(raw)?;
        let (live_idx, live_mnt, relpath) = resolve_scrub_target(&norm, cli.skip_live, &subvols)?;
        if relpath == ".snapshots" || relpath.starts_with(".snapshots/") {
            return Err(format!("refusing to scrub inside .snapshots: {norm}"));
        }

        let live_mnt_pb = PathBuf::from(live_mnt);
        if !sync_mounts.contains(&live_mnt_pb) {
            sync_mounts.push(live_mnt_pb);
        }

        let mut candidates = family_snapshot_indices(live_idx, &subvols);
        if !cli.skip_live {
            candidates.push(live_idx);
        }

        for sv_idx in candidates {
            let sv = &subvols[sv_idx];
            if sv.received_uuid != NIL_UUID {
                skipped_received.insert(sv.root_id);
                continue;
            }
            let Some(acc) = sv.mount_path.as_deref() else {
                continue;
            };
            let subvol_root = Path::new(acc);
            if has_symlink_parent(subvol_root, relpath) {
                continue;
            }
            let cand = subvol_root.join(relpath);
            let Ok(cand_meta) = fs::symlink_metadata(&cand) else {
                continue;
            };
            // Skip nested subvolume roots (inode 256 / different dev) and empty snapshot
            // subvolume placeholders (inode 2) so we never flip snapshots RW needlessly.
            if cand_meta.ino() == BTRFS_ROOT_DIR_INO
                || cand_meta.ino() == BTRFS_EMPTY_SUBVOL_DIR_OBJECTID
            {
                continue;
            }
            if let Ok(root_meta) = fs::metadata(subvol_root)
                && cand_meta.dev() != root_meta.dev()
            {
                continue;
            }
            let sort_live = if sv_idx == live_idx { 1u8 } else { 0u8 };
            let entry = plan
                .entry((sort_live, sv.otransid, sv.root_id, sv_idx))
                .or_default();
            if !entry.contains(&cand) {
                entry.push(cand);
            }
        }

        if cli.skip_live && fs::symlink_metadata(&norm).is_ok() {
            skipped_live_count += 1;
        }
    }

    let total_subvols = plan.len();
    let total_targets: usize = plan.values().map(Vec::len).sum();

    if cli.dry_run {
        emit_line(&format!(
            "Dry-run plan: {total_targets} target(s) across {total_subvols} subvolume(s)"
        ));
        for ((is_live, _, root_id, sv_idx), targets) in &plan {
            let sv = &subvols[*sv_idx];
            let acc = sv.mount_path.as_deref().unwrap_or("?");
            let tag = if *is_live == 1 {
                "rw (live)"
            } else if sv.is_readonly {
                "ro"
            } else {
                "rw"
            };
            emit_line(&format!(
                "  rootid {root_id:<6} [{tag:<9}] {acc}  ({} item(s))",
                targets.len()
            ));
            for t in targets.iter().take(5) {
                emit_line(&format!("      - {}", t.display()));
            }
            if targets.len() > 5 {
                emit_line(&format!("      ... and {} more", targets.len() - 5));
            }
        }
        if !skipped_received.is_empty() {
            emit_line(&format!(
                "Skipped {} received (backup) subvolume(s).",
                skipped_received.len()
            ));
        }
        if skipped_live_count > 0 {
            emit_line(&format!(
                "Live copy kept untouched for {skipped_live_count} path(s) (--skip-live)."
            ));
        }
        return Ok(ExitCode::SUCCESS);
    }

    if total_targets == 0 {
        emit_line("Nothing to scrub (no matching copies found in snapshots).");
        emit_line("DONE 0 0");
        return Ok(ExitCode::SUCCESS);
    }

    let avail_before: Vec<(PathBuf, Option<u64>)> = sync_mounts
        .iter()
        .map(|m| (m.clone(), free_bytes(m)))
        .collect();

    emit_line(&format!("PROGRESS 0/{total_subvols} Starting…"));

    let mut done_subvols = 0usize;
    let mut scrubbed_targets = 0usize;
    let mut skipped_nested_total = 0usize;
    let mut errors = 0usize;

    for ((_, _, root_id, sv_idx), targets) in &plan {
        if INTERRUPTED.load(Ordering::Relaxed) {
            break;
        }
        let sv = &subvols[*sv_idx];
        let acc = sv.mount_path.as_deref().unwrap_or("");
        let subvol_root = Path::new(acc);

        emit_line(&format!(
            "PROGRESS {done_subvols}/{total_subvols} {acc}"
        ));

        let subvol_dev = match fs::metadata(subvol_root) {
            Ok(m) => m.dev(),
            Err(e) => {
                eprintln!("warn: cannot stat {acc}: {e}");
                errors += 1;
                done_subvols += 1;
                continue;
            }
        };

        let _ro_guard = match RoGuard::acquire(subvol_root) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("warn: failed to set rw on {acc} (rootid {root_id}): {e}");
                errors += 1;
                done_subvols += 1;
                continue;
            }
        };

        for tgt in targets {
            if INTERRUPTED.load(Ordering::Relaxed) {
                break;
            }
            match remove_path_safe(tgt, subvol_dev) {
                Ok((true, nested)) => {
                    scrubbed_targets += 1;
                    skipped_nested_total += nested;
                    emit_line(&format!("scrubbed  rootid {root_id:<6}  {}", tgt.display()));
                }
                Ok((false, nested)) => {
                    skipped_nested_total += nested;
                    if !INTERRUPTED.load(Ordering::Relaxed) {
                        scrubbed_targets += 1;
                        emit_line(&format!(
                            "scrubbed  rootid {root_id:<6}  {} (skipped {nested} nested subvol stub(s))",
                            tgt.display()
                        ));
                    }
                }
                Err(e) => {
                    eprintln!("warn: failed to remove {}: {e}", tgt.display());
                    errors += 1;
                }
            }
        }
        // `_ro_guard` drops right here, guaranteeing `ro=true` is restored!
        done_subvols += 1;
    }

    if INTERRUPTED.load(Ordering::Relaxed) {
        emit_line("Cancelled — read-only state restored on all snapshots.");
        return Ok(ExitCode::from(130));
    }

    emit_line(&format!(
        "PROGRESS {total_subvols}/{total_subvols} Finishing…"
    ));

    if !cli.no_sync && scrubbed_targets > 0 {
        for mnt in &sync_mounts {
            emit_line(&format!("SYNCING {}", mnt.display()));
            match File::open(mnt) {
                Ok(f) => {
                    if let Err(e) = btrfs_sys::filesystem_sync(&f) {
                        eprintln!("warn: BTRFS_IOC_SYNC failed on {}: {e}", mnt.display());
                    }
                }
                Err(e) => eprintln!("warn: cannot open {} for sync: {e}", mnt.display()),
            }
        }
    }

    for (mnt, before_opt) in &avail_before {
        if let (Some(before), Some(after)) = (*before_opt, free_bytes(mnt)) {
            let delta = after as i128 - before as i128;
            let delta_str = if delta >= 0 {
                format!("+{}", human_bytes(delta as u64))
            } else {
                format!("-{}", human_bytes((-delta) as u64))
            };
            emit_line(&format!(
                "free space ({}): {} -> {} ({delta_str})",
                mnt.display(),
                human_bytes(before),
                human_bytes(after)
            ));
        }
    }

    if skipped_nested_total > 0 {
        emit_line(&format!(
            "Note: skipped {skipped_nested_total} nested subvolume stub(s)."
        ));
    }
    if !skipped_received.is_empty() {
        emit_line(&format!(
            "Note: skipped {} received (backup) subvolume(s).",
            skipped_received.len()
        ));
    }

    emit_line(&format!("DONE {scrubbed_targets} {done_subvols}"));

    if errors > 0 {
        return Err(format!("completed with {errors} error(s)"));
    }
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_disc(
        root_id: u64,
        uuid_byte: u8,
        parent_byte: u8,
        otransid: u64,
        is_snapshot: bool,
        mount: &str,
    ) -> DiscoveredSubvol {
        let mut uuid = [0u8; 16];
        uuid[0] = uuid_byte;
        let mut parent_uuid = [0u8; 16];
        parent_uuid[0] = parent_byte;
        DiscoveredSubvol {
            root_id,
            parent_root_id: None,
            toprel: String::new(),
            mount_path: Some(mount.to_string()),
            uuid,
            parent_uuid,
            received_uuid: [0u8; 16],
            is_readonly: is_snapshot,
            is_snapshot,
            generation: otransid,
            ctransid: otransid,
            otransid,
            otime_sec: 0,
            snapper: None,
        }
    }

    #[test]
    fn path_normalization_rejects_traversal_and_root() {
        assert_eq!(normalize_abs_path("/var/lib/foo/").unwrap(), "/var/lib/foo");
        assert_eq!(normalize_abs_path("//home//philipp/a").unwrap(), "/home/philipp/a");
        assert!(normalize_abs_path("/").is_err());
        assert!(normalize_abs_path("relative/path").is_err());
        assert!(normalize_abs_path("/home/../etc/passwd").is_err());
    }

    #[test]
    fn family_bfs_finds_all_lineage_snapshots_oldest_first() {
        let subvols = vec![
            mk_disc(257, 1, 0, 10, false, "/home"),
            mk_disc(500, 2, 1, 30, true, "/home/.snapshots/2/snapshot"),
            mk_disc(400, 3, 1, 20, true, "/home/.snapshots/1/snapshot"),
            mk_disc(600, 4, 3, 25, true, "/home/.snapshots/1b/snapshot"),
            // Unrelated family (`/`)
            mk_disc(256, 9, 0, 5, false, "/"),
            mk_disc(700, 10, 9, 15, true, "/.snapshots/1/snapshot"),
        ];
        let fam = family_snapshot_indices(0, &subvols);
        let ids: Vec<u64> = fam.into_iter().map(|i| subvols[i].root_id).collect();
        assert_eq!(ids, vec![400, 600, 500]);
    }

    #[test]
    fn remove_path_safe_deletes_tree_and_does_not_follow_symlinks() {
        let base = std::env::temp_dir().join(format!("flock-scrub-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let victim = base.join("victim");
        let outside = base.join("outside_keep");
        fs::create_dir_all(victim.join("nested")).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(victim.join("nested/a.bin"), b"hello").unwrap();
        fs::write(outside.join("precious.txt"), b"keep").unwrap();
        std::os::unix::fs::symlink(&outside, victim.join("link_to_outside")).unwrap();

        let dev = fs::metadata(&base).unwrap().dev();
        let (ok, nested) = remove_path_safe(&victim, dev).unwrap();
        assert!(ok);
        assert_eq!(nested, 0);
        assert!(!victim.exists());
        assert!(outside.join("precious.txt").exists());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn resolve_scrub_target_falls_back_to_enclosing_parent_when_skip_live() {
        let subvols = vec![
            mk_disc(256, 1, 0, 10, false, "/"),
            mk_disc(500, 2, 1, 20, true, "/.snapshots/1/snapshot"),
            mk_disc(900, 3, 0, 30, false, "/var/lib/gufo-inkling/cache"),
        ];

        // Scrubbing snapshots + live must still refuse a subvolume root.
        assert!(resolve_scrub_target("/var/lib/gufo-inkling/cache", false, &subvols).is_err());

        // Scrubbing snapshots only (`--skip-live`) resolves against the enclosing `/` subvolume
        // so historical pre-conversion copies inside `/.snapshots/*/snapshot/var/lib/gufo-inkling/cache`
        // can be scrubbed without touching the live nested subvolume.
        let (idx, mnt, rel) =
            resolve_scrub_target("/var/lib/gufo-inkling/cache", true, &subvols).unwrap();
        assert_eq!(idx, 0);
        assert_eq!(mnt, "/");
        assert_eq!(rel, "var/lib/gufo-inkling/cache");
    }
}
