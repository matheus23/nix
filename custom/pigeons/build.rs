use std::{env, fs, path::Path, process::Command};

fn extract_lock_pkg_info(lock: &str, pkg_name: &str) -> (Option<String>, bool) {
    let needle = format!("name = \"{pkg_name}\"");
    let mut lines = lock.lines();
    while let Some(line) = lines.next() {
        if line.trim() == needle {
            let mut version = None;
            let mut has_registry_source = false;
            for next in lines.by_ref() {
                let t = next.trim();
                if t.starts_with("[[package]]") {
                    break;
                }
                if let Some(rest) = t.strip_prefix("version = \"")
                    && let Some(ver) = rest.strip_suffix('"')
                {
                    version = Some(ver.to_owned());
                } else if t.starts_with("source = \"registry+") {
                    has_registry_source = true;
                }
            }
            return (version, has_registry_source);
        }
    }
    (None, false)
}

fn git_head(dir: &Path) -> Option<String> {
    if !dir.exists() {
        return None;
    }
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let rev = String::from_utf8(out.stdout).ok()?.trim().to_owned();
    if rev.is_empty() { None } else { Some(rev) }
}

fn non_empty_env(name: &str) -> Option<String> {
    env::var(name).ok().filter(|s| !s.is_empty())
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(iroh_lab)");
    println!("cargo:rerun-if-changed=Cargo.lock");
    println!("cargo:rerun-if-env-changed=PIGEONS_BUILD_COMMIT");
    println!("cargo:rerun-if-env-changed=PIGEONS_BUILD_FLAVOR");
    println!("cargo:rerun-if-env-changed=PIGEONS_IROH_COMMIT");
    println!("cargo:rerun-if-env-changed=PIGEONS_NOQ_COMMIT");

    let lock = fs::read_to_string("Cargo.lock").unwrap_or_default();
    let (iroh_ver, iroh_from_registry) = extract_lock_pkg_info(&lock, "iroh");
    let (noq_ver, noq_from_registry) = extract_lock_pkg_info(&lock, "noq");

    if !iroh_from_registry {
        println!("cargo:rustc-cfg=iroh_lab");
    }

    if let Some(v) = iroh_ver {
        println!("cargo:rustc-env=PIGEONS_BUILD_IROH_VERSION={v}");
    }
    if let Some(v) = noq_ver {
        println!("cargo:rustc-env=PIGEONS_BUILD_NOQ_VERSION={v}");
    }

    let pigeons_commit =
        non_empty_env("PIGEONS_BUILD_COMMIT").or_else(|| git_head(Path::new(".")));
    if let Some(c) = pigeons_commit {
        println!("cargo:rustc-env=PIGEONS_BUILD_PIGEONS_COMMIT={c}");
    }

    let flavor = non_empty_env("PIGEONS_BUILD_FLAVOR").unwrap_or_else(|| {
        if iroh_from_registry {
            "pigeons".to_owned()
        } else {
            "pigeons-lab".to_owned()
        }
    });
    println!("cargo:rustc-env=PIGEONS_BUILD_FLAVOR={flavor}");

    // Only auto-probe local iroh-laboratory git HEAD when iroh/noq is path-patched
    // (not a crates.io registry dependency).
    let lab_dir = Path::new("/home/philipp/program/work/iroh-laboratory");
    let iroh_commit = non_empty_env("PIGEONS_IROH_COMMIT")
        .or_else(|| (!iroh_from_registry).then(|| git_head(lab_dir)).flatten());
    let noq_commit = non_empty_env("PIGEONS_NOQ_COMMIT")
        .or_else(|| (!noq_from_registry).then(|| iroh_commit.clone()).flatten());

    if let Some(c) = iroh_commit {
        println!("cargo:rustc-env=PIGEONS_BUILD_IROH_COMMIT={c}");
    }
    if let Some(c) = noq_commit {
        println!("cargo:rustc-env=PIGEONS_BUILD_NOQ_COMMIT={c}");
    }
}
