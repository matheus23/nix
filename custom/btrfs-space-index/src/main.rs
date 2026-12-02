use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use btrfs_space_index::{BtrfsIndex, DEFAULT_PROXY_SOCKET, DiskSummary, FsHealth};

fn main() {
    // Cap glibc per-thread malloc arenas to 4 so our 16-32 short-lived worker threads don't
    // leave ~400 MiB of fragmented per-thread arenas pinned in RSS!
    #[cfg(target_env = "gnu")]
    {
        const M_ARENA_MAX: i32 = -8;
        unsafe extern "C" {
            fn mallopt(param: i32, value: i32) -> i32;
        }
        unsafe {
            mallopt(M_ARENA_MAX, 4);
        }
    }
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut socket = PathBuf::from(DEFAULT_PROXY_SOCKET);
    let mut verbose = false;
    let mut json_out = false;
    let mut once_cmd: Vec<String> = Vec::new();
    let mut args = env::args().skip(1);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_cli_help();
                return Ok(());
            }
            "-v" | "--verbose" => verbose = true,
            "--json" => json_out = true,
            "-s" | "--socket" => {
                let p = args.next().ok_or("missing path after --socket")?;
                socket = PathBuf::from(p);
            }
            "--" => {
                once_cmd.extend(args);
                break;
            }
            other if !other.starts_with('-') => {
                once_cmd.push(other.to_string());
                once_cmd.extend(args);
                break;
            }
            other => return Err(format!("unknown option: {other}")),
        }
    }

    let mut idx = BtrfsIndex::build(&socket, verbose).map_err(|e| {
        format!(
            "failed to build index via {}: {e} (is btrfs-ro-proxyd.service running?)",
            socket.display()
        )
    })?;
    if verbose {
        idx.print_memory_breakdown();
    }

    if !once_cmd.is_empty() {
        if !json_out {
            print_build_stats(&idx);
            println!();
        }
        return dispatch(&mut idx, &once_cmd, verbose, json_out);
    }

    print_build_stats(&idx);
    println!();
    let initial_summary = idx.summary();
    print_summary(&idx.health, &initial_summary);
    println!("\nInteractive REPL (type 'help', 'sync', 'ghosts', 'snapshots', or 'quit'):");

    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        print!("\nbtrfs-idx> ");
        let _ = io::stdout().flush();
        line.clear();
        let n = stdin.lock().read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        let tokens = split_args(&line);
        if tokens.is_empty() {
            continue;
        }
        match tokens[0].as_str() {
            "quit" | "exit" | "q" => break,
            _ => {
                if let Err(err) = dispatch(&mut idx, &tokens, verbose, json_out) {
                    eprintln!("error: {err}");
                }
            }
        }
    }
    Ok(())
}

fn dispatch(
    idx: &mut BtrfsIndex,
    tokens: &[String],
    verbose: bool,
    json_out: bool,
) -> Result<(), String> {
    let cmd = tokens[0].as_str();
    let rest = &tokens[1..];
    let t = Instant::now();
    match cmd {
        "help" | "?" => print_repl_help(),
        "stats" => print_build_stats(idx),
        "summary" => {
            let s = idx.summary();
            let dt = t.elapsed().as_secs_f64() * 1000.0;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&s).unwrap());
            } else {
                print_summary(&idx.health, &s);
                eprintln!("(query: {dt:.2} ms)");
            }
        }
        "ls" | "explore" => {
            let path = rest.first().map(String::as_str);
            let limit = rest
                .get(1)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(25);
            let view = idx.explore(path)?;
            let dt = t.elapsed().as_secs_f64() * 1000.0;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&view).unwrap());
                return Ok(());
            }
            println!(
                "Explorer: {}  (family: {}, {} entries, {dt:.2} ms)",
                view.path,
                view.family_name,
                view.rows.len(),
            );
            println!(
                "  {:<38} {:>10} {:>10} {:>10} {:>10} {:>10}  {}",
                "Name", "Total", "Scrub+", "Live+", "Ghost", "SharedExt", "Tags"
            );
            println!("  {}", "-".repeat(112));
            for row in view.rows.iter().take(limit) {
                let mut tags: Vec<String> = Vec::new();
                if row.is_unsnapshotted_subvol {
                    tags.push("subvol·no-snaps".to_string());
                } else if row.is_ghost {
                    tags.push(format!("GHOST·{}snaps", row.snapshot_count));
                } else if row.snapshot_count > 0 {
                    tags.push(format!("{}snaps", row.snapshot_count));
                }
                if row.space.shared_elsewhere_bytes > 0 {
                    tags.push("reflinked/moved".to_string());
                }
                let mut name = row.name.clone();
                if row.is_dir && !name.ends_with('/') {
                    name.push('/');
                }
                println!(
                    "  {:<38} {:>10} {:>10} {:>10} {:>10} {:>10}  {}",
                    truncate_mid(&name, 38),
                    human(row.space.total_bytes),
                    human(row.space.reclaim_scrub_bytes),
                    human(row.space.reclaim_live_bytes),
                    human(row.space.ghost_bytes),
                    human(row.space.shared_elsewhere_bytes),
                    tags.join(", "),
                );
            }
            if view.rows.len() > limit {
                println!(
                    "  ... ({} more; pass a larger limit: `ls {} {}`)",
                    view.rows.len() - limit,
                    path.unwrap_or("all"),
                    view.rows.len()
                );
            }
        }
        "inspect" => {
            let path = rest.first().ok_or("usage: inspect <path>")?;
            let v = idx.inspect(path)?;
            let dt = t.elapsed().as_secs_f64() * 1000.0;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&v).unwrap());
                return Ok(());
            }
            println!("Inspect: {}  ({dt:.2} ms)", v.path);
            println!(
                "  Family: {} | Type: {} | Status: {}",
                v.family_name,
                if v.is_dir { "dir" } else { "file" },
                if v.is_unsnapshotted_subvol {
                    "unsnapshotted subvol".to_string()
                } else if v.is_ghost {
                    format!("GHOST (pinned in {} snapshots)", v.snapshot_count)
                } else if v.snapshot_count > 0 {
                    format!("Live + {} snapshots", v.snapshot_count)
                } else {
                    "Live only".to_string()
                }
            );
            println!("  Total physical        : {:>10}", human(v.space.total_bytes));
            println!("    Live-only           : {:>10}", human(v.space.live_only_bytes));
            println!("    Shared (Live+Snaps) : {:>10}", human(v.space.shared_snap_bytes));
            println!("    Ghosts inside       : {:>10}", human(v.space.ghost_bytes));
            println!("    Unsnapshotted       : {:>10}", human(v.space.unsnapshotted_bytes));
            println!("    Shared elsewhere    : {:>10}", human(v.space.shared_elsewhere_bytes));
            println!("  Reclaim if scrubbed   : {:>10}", human(v.space.reclaim_scrub_bytes));
            println!("  Reclaim if rm live    : {:>10}", human(v.space.reclaim_live_bytes));

            if !v.external_refs.is_empty() {
                println!("\n  Also referenced elsewhere (reflinks / hardlinks / renames):");
                for er in &v.external_refs {
                    println!(
                        "    {:>10}  {} {}",
                        human(er.shared_bytes),
                        er.path,
                        if er.is_live { "[LIVE]" } else { "[snapshot]" }
                    );
                }
            }
            if !v.lifespan.is_empty() {
                let present = v
                    .lifespan
                    .iter()
                    .filter(|t| t.shared_with_live_bytes + t.ghost_only_bytes > 0)
                    .count();
                let mut strip = String::with_capacity(v.lifespan.len());
                for tick in &v.lifespan {
                    strip.push(match (tick.shared_with_live_bytes > 0, tick.ghost_only_bytes > 0) {
                        (true, true) => '▓',
                        (true, false) => '█',
                        (false, true) => '▒',
                        (false, false) => '·',
                    });
                }
                let first_label = v
                    .lifespan
                    .first()
                    .and_then(|t| t.snapper_num)
                    .map(|n| format!("#{n}"))
                    .unwrap_or_default();
                let last_label = v
                    .lifespan
                    .last()
                    .and_then(|t| t.snapper_num)
                    .map(|n| format!("#{n}"))
                    .unwrap_or_default();
                println!(
                    "\n  Snapshot lifespan ({present}/{} snapshots): {first_label} [{strip}] {last_label}",
                    v.lifespan.len()
                );
            }
        }
        "ghosts" => {
            let mut cfg: Option<&str> = None;
            let mut limit = 25usize;
            for a in rest {
                if let Ok(n) = a.parse::<usize>() {
                    limit = n;
                } else if a != "all" {
                    cfg = Some(a.as_str());
                }
            }
            let items = idx.ghosts(cfg, limit);
            let dt = t.elapsed().as_secs_f64() * 1000.0;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&items).unwrap());
                return Ok(());
            }
            println!(
                "Top Ghosts (deleted from live, pinned in snapshots; filter={}, {dt:.2} ms):",
                cfg.unwrap_or("all"),
            );
            println!(
                "  {:<56} {:>10} {:>10}  {:>6}  {}",
                "Path", "Reclaim", "TotalGhost", "Snaps", "Span"
            );
            println!("  {}", "-".repeat(102));
            for g in &items {
                let mut p = g.path.clone();
                if g.is_dir && !p.ends_with('/') {
                    p.push('/');
                }
                let span = match (g.oldest_snap_num, g.newest_snap_num) {
                    (Some(a), Some(b)) if a == b => format!("#{a}"),
                    (Some(a), Some(b)) => format!("#{a}..#{b}"),
                    _ => String::new(),
                };
                println!(
                    "  {:<56} {:>10} {:>10}  {:>6}  {}",
                    truncate_mid(&p, 56),
                    human(g.reclaim_bytes),
                    human(g.total_ghost_bytes),
                    g.snapshot_count,
                    span
                );
            }
        }
        "snapshots" | "snaps" => {
            let cfgs = idx.snapshot_configs();
            let cfg = rest
                .first()
                .map(String::as_str)
                .or_else(|| cfgs.first().map(String::as_str))
                .ok_or("no snapper snapshots found")?;
            let rows = idx.snapshots_cliff(cfg);
            let dt = t.elapsed().as_secs_f64() * 1000.0;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&rows).unwrap());
                return Ok(());
            }
            println!(
                "Snapshots Cliff for config '{cfg}' ({} snapshots, {dt:.2} ms; available: {}):",
                rows.len(),
                cfgs.join(", ")
            );
            println!(
                "  {:>6}  {:<20} {:<10} {:>10} {:>12} {:>12}",
                "#", "Date", "Cleanup", "Exclusive", "Pruned <= #", "Cliff Delta"
            );
            println!("  {}", "-".repeat(78));
            for r in &rows {
                let (num_s, date, cleanup) = match &r.snapper {
                    Some(sm) => (format!("#{}", sm.num), sm.date.as_str(), sm.cleanup.as_str()),
                    None => (format!("r{}", r.root_id), "", ""),
                };
                let cliff_mark = if r.cliff_delta_bytes >= 512 * 1024 * 1024 {
                    format!("+{}  <-- CLIFF", human(r.cliff_delta_bytes))
                } else if r.cliff_delta_bytes > 0 {
                    format!("+{}", human(r.cliff_delta_bytes))
                } else {
                    "0 B".to_string()
                };
                println!(
                    "  {:>6}  {:<20} {:<10} {:>10} {:>12}  {}",
                    num_s,
                    truncate_mid(date, 20),
                    truncate_mid(cleanup, 10),
                    human(r.exclusive_bytes),
                    human(r.cumulative_pruned_bytes),
                    cliff_mark,
                );
            }
        }
        "whatif" => {
            if rest.len() < 2 {
                return Err(
                    "usage: whatif <config> <num|start..end>... (e.g. `whatif home 2552..2768`)"
                        .to_string(),
                );
            }
            let cfg = rest[0].as_str();
            let all_rows = idx.snapshots_cliff(cfg);
            let all_nums: Vec<u64> = all_rows
                .iter()
                .filter_map(|r| r.snapper.as_ref().map(|m| m.num))
                .collect();
            let selected = parse_snap_selection(&rest[1..], &all_nums)?;
            let wi = idx.what_if_snapshots(cfg, &selected);
            let dt = t.elapsed().as_secs_f64() * 1000.0;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&wi).unwrap());
                return Ok(());
            }
            println!(
                "What-If Deleting {} Snapshot(s) in '{cfg}' ({dt:.2} ms):",
                wi.selected_count
            );
            println!("  Total reclaimed          : +{}", human(wi.total_reclaimed_bytes));
            println!("    Individual exclusives  :  {}", human(wi.individual_exclusive_sum));
            println!("    Shared among selected  :  {}", human(wi.shared_among_selected_bytes));
            if !wi.top_freed_ghosts.is_empty() {
                println!("\n  Top Freed Ghosts:");
                for (p, sz) in &wi.top_freed_ghosts {
                    println!("    {:>10}  {}", human(*sz), p);
                }
            }
        }
        "sync" => {
            let s = idx.sync(verbose).map_err(|e| e.to_string())?;
            println!(
                "Incremental sync completed in {:.2} ms  (unchanged={}, updated={}, added={}, removed={}, dirty_dirs={}, dirty_files={})",
                s.duration.as_secs_f64() * 1000.0,
                s.subvols_unchanged,
                s.subvols_updated,
                s.subvols_added,
                s.subvols_removed,
                s.dirty_dirs,
                s.dirty_files,
            );
            let indexed = idx.total_indexed_data_bytes();
            let kernel = idx.health.data_used;
            println!(
                "  Cross-check: indexed {} vs kernel Data used {} ({:.2}%), RSS {}",
                human(indexed),
                human(kernel),
                pct(indexed, kernel),
                human(current_rss_bytes()),
            );
        }
        "bench" => {
            // Run a full query benchmark suite against the already-built in-memory index!
            let t1 = Instant::now();
            let _ = idx.summary();
            let d_sum = t1.elapsed().as_secs_f64() * 1000.0;

            let t2 = Instant::now();
            let _ = idx.ghosts(None, 25);
            let d_ghosts = t2.elapsed().as_secs_f64() * 1000.0;

            let t3 = Instant::now();
            let home_rows = idx.snapshots_cliff("home");
            let d_snaps = t3.elapsed().as_secs_f64() * 1000.0;

            let nums: Vec<u64> = home_rows
                .iter()
                .take(12)
                .filter_map(|r| r.snapper.as_ref().map(|m| m.num))
                .collect();
            let t4 = Instant::now();
            let _ = idx.what_if_snapshots("home", &nums);
            let d_whatif = t4.elapsed().as_secs_f64() * 1000.0;

            let t5 = Instant::now();
            let _ = idx.explore(Some("/home/philipp"));
            let d_ls = t5.elapsed().as_secs_f64() * 1000.0;

            let s = idx.sync(false).map_err(|e| e.to_string())?;
            let d_sync = s.duration.as_secs_f64() * 1000.0;

            println!("=== Benchmark Suite ===");
            println!("  Cold build : {:>8.2} s", idx.build_stats.total_duration.as_secs_f64());
            println!(
                "  RSS        : {:>8}  (peak VmHWM: {})",
                human(current_rss_bytes()),
                human(peak_rss_bytes()),
            );
            println!("  summary()  : {:>8.2} ms", d_sum);
            println!("  ghosts()   : {:>8.2} ms", d_ghosts);
            println!("  snapshots(): {:>8.2} ms", d_snaps);
            println!("  whatif()   : {:>8.2} ms", d_whatif);
            println!("  ls ~       : {:>8.2} ms", d_ls);
            println!("  sync()     : {:>8.2} ms", d_sync);
        }
        other => return Err(format!("unknown command '{other}' (type 'help')")),
    }
    Ok(())
}

fn print_build_stats(idx: &BtrfsIndex) {
    let st = &idx.build_stats;
    let indexed = idx.total_indexed_data_bytes();
    let kernel = idx.health.data_used;
    let diff = indexed as i128 - kernel as i128;
    let sign = if diff >= 0 { "+" } else { "-" };

    println!("=== Btrfs CoW Index Build Stats ===");
    println!(
        "  Total time        : {:.2} s  (discovery {:.1} ms | parallel_io {:.2} s | apply_ram {:.2} s | global_extents {:.2} s)",
        st.total_duration.as_secs_f64(),
        st.discovery_duration.as_secs_f64() * 1000.0,
        st.io_duration.as_secs_f64(),
        st.apply_duration.as_secs_f64(),
        st.global_index_duration.as_secs_f64(),
    );
    println!(
        "  Subvolumes        : {} active across {} families  (full_scans={} [{} shards], delta_scans={}, deleted_pending={})",
        idx.active_subvol_count(),
        idx.families.len(),
        st.full_scans,
        st.full_shards,
        st.delta_scans,
        st.deleted_pending_subvols,
    );
    println!(
        "  Delta work        : {} dirty dirs, {} dirty files reconciled",
        st.dirty_dirs_reconciled, st.dirty_files_reconciled,
    );
    println!(
        "  Indexed entities  : {} unique data extents | RSS: {} (peak: {})",
        idx.extents.len(),
        human(current_rss_bytes()),
        human(peak_rss_bytes()),
    );
    println!(
        "  Kernel cross-check: Indexed {} vs Kernel Data Used {}  ({:.2}%, delta {}{})",
        human(indexed),
        human(kernel),
        pct(indexed, kernel),
        sign,
        human(diff.unsigned_abs() as u64),
    );
}

fn print_summary(h: &FsHealth, s: &DiskSummary) {
    let meta_phys_used = h.metadata_used.saturating_mul(h.metadata_ratio);
    let meta_phys_total = h.metadata_total.saturating_mul(h.metadata_ratio);

    println!("=== Disk & Logical Allocation Breakdown (Device: {}) ===", human(h.device_size));
    println!(
        "  Device allocated  : {:>10}   | Unallocated : {:>10}{}",
        human(h.device_allocated),
        human(h.device_unallocated),
        if h.device_unallocated < 24 * 1024 * 1024 * 1024 {
            "  [LOW UNALLOCATED!]"
        } else {
            ""
        }
    );
    println!(
        "  Data logical      : {:>10} / {:>10} ({:.1}%)",
        human(h.data_used),
        human(h.data_total),
        pct(h.data_used, h.data_total)
    );
    println!(
        "  Metadata (x{})     : {:>10} / {:>10} ({:.1}%)",
        h.metadata_ratio,
        human(meta_phys_used),
        human(meta_phys_total),
        pct(h.metadata_used, h.metadata_total)
    );
    println!(
        "  Free (statfs)     : {:>10} ({:.1}%)",
        human(h.statfs_avail),
        pct(h.statfs_avail, h.device_size)
    );
    println!();
    println!("  4-Bucket Logical Data Classification (zero double-counting):");
    println!(
        "    [Teal]   Unsnapshotted subvols : {:>10}  ({:>5.1}%)",
        human(s.unsnapshotted_bytes),
        pct(s.unsnapshotted_bytes, s.total_indexed_data_bytes)
    );
    println!(
        "    [Blue]   Live-only             : {:>10}  ({:>5.1}%)",
        human(s.live_only_bytes),
        pct(s.live_only_bytes, s.total_indexed_data_bytes)
    );
    println!(
        "    [Purple] Shared (Live + Snaps) : {:>10}  ({:>5.1}%)",
        human(s.shared_live_snap_bytes),
        pct(s.shared_live_snap_bytes, s.total_indexed_data_bytes)
    );
    println!(
        "    [Amber]  Ghosts (Snaps ONLY!)  : {:>10}  ({:>5.1}%)",
        human(s.ghost_bytes),
        pct(s.ghost_bytes, s.total_indexed_data_bytes)
    );
    println!();
    println!("  Subvolume Families:");
    println!(
        "    {:<34} {:>5} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "Family", "Snaps", "Total", "LiveOnly", "Shared", "Ghosts", "Unsnap"
    );
    for f in &s.families {
        println!(
            "    {:<34} {:>5} {:>10} {:>10} {:>10} {:>10} {:>10}",
            truncate_mid(&f.name, 34),
            f.snapshot_count,
            human(f.total_bytes),
            human(f.live_only_bytes),
            human(f.shared_snap_bytes),
            human(f.ghost_bytes),
            human(f.unsnapshotted_bytes),
        );
    }
}

fn current_rss_bytes() -> u64 {
    let Ok(s) = fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:")
            && let Some(kb) = rest.split_whitespace().next()
            && let Ok(v) = kb.parse::<u64>()
        {
            return v * 1024;
        }
    }
    0
}

fn peak_rss_bytes() -> u64 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:")
            && let Some(kb) = rest.split_whitespace().next()
            && let Ok(v) = kb.parse::<u64>()
        {
            return v * 1024;
        }
    }
    0
}

fn parse_snap_selection(tokens: &[String], all_nums: &[u64]) -> Result<Vec<u64>, String> {
    let mut out = Vec::new();
    for tok in tokens {
        if let Some((a, b)) = tok.split_once("..") {
            let start: u64 = if a.is_empty() {
                0
            } else {
                a.trim_start_matches('#')
                    .parse()
                    .map_err(|_| format!("invalid snapshot number: {a}"))?
            };
            let end: u64 = if b.is_empty() {
                u64::MAX
            } else {
                b.trim_start_matches('#')
                    .parse()
                    .map_err(|_| format!("invalid snapshot number: {b}"))?
            };
            for &n in all_nums {
                if n >= start && n <= end && !out.contains(&n) {
                    out.push(n);
                }
            }
        } else {
            let n: u64 = tok
                .trim_start_matches('#')
                .parse()
                .map_err(|_| format!("invalid snapshot number: {tok}"))?;
            if !out.contains(&n) {
                out.push(n);
            }
        }
    }
    Ok(out)
}

fn split_args(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for ch in line.chars() {
        match quote {
            Some(q) if ch == q => quote = None,
            Some(_) => cur.push(ch),
            None if ch == '\'' || ch == '"' => quote = Some(ch),
            None if ch.is_whitespace() => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            None => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn pct(part: u64, total: u64) -> f64 {
    if total == 0 {
        0.0
    } else {
        100.0 * part as f64 / total as f64
    }
}

fn human(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = n as f64;
    for u in UNITS {
        if v < 1024.0 || u == "TiB" {
            if u == "B" {
                return format!("{n} B");
            }
            return format!("{v:.1} {u}");
        }
        v /= 1024.0;
    }
    format!("{v:.1} PiB")
}

fn truncate_mid(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars {
        return s.to_string();
    }
    if max_chars <= 3 {
        return chars[..max_chars].iter().collect();
    }
    let left = (max_chars - 1) / 2;
    let right = max_chars - 1 - left;
    let mut out: String = chars[..left].iter().collect();
    out.push('…');
    out.extend(chars[chars.len() - right..].iter());
    out
}

fn print_cli_help() {
    println!(
        "btrfs-space-index — Unprivileged in-memory CoW Btrfs space indexer (via btrfs-ro-proxyd)\n\n\
         Usage:\n\
         \x20 btrfs-space-index [-s /run/flock-disk/btrfs-ro.sock] [-v] [--json] [command [args...]]\n\n\
         Commands:\n\
         \x20 bench                           Build + benchmark all queries + sync\n\
         \x20 summary                         4-bucket full-disk physical breakdown\n\
         \x20 ls [path] [limit]               Unified Explorer\n\
         \x20 inspect <path>                  Detailed breakdown, snapshot lifespan, reflinks/renames\n\
         \x20 ghosts [home|root|all] [limit]  Rolled-up deleted-from-live Ghost hit-list\n\
         \x20 snapshots [home|root]           Per-snapshot Exclusive + Cumulative Cliff table\n\
         \x20 whatif <cfg> <num|a..b>...      Exact What-If reclaim + top freed ghosts\n\
         \x20 sync                            Incremental min_transid catch-up\n\
         \x20 stats                           Build/memory/kernel cross-check stats"
    );
}

fn print_repl_help() {
    println!("Commands: bench, summary, ls [path] [limit], inspect <path>, ghosts [cfg] [limit], snapshots [cfg], whatif <cfg> <nums>, sync, stats, quit");
}
