//! The version is the branch and commit, so a report can be traced to its source.
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

/// The branch or tag being built. CI checks out a bare commit for some events
/// and names the branch in the environment.
fn source() -> Option<String> {
    ["GITHUB_HEAD_REF", "GITHUB_REF_NAME"]
        .iter()
        .filter_map(|name| {
            println!("cargo:rerun-if-env-changed={name}");
            std::env::var(name).ok().filter(|v| !v.is_empty())
        })
        .next()
        .or_else(|| git(&["symbolic-ref", "--short", "-q", "HEAD"]))
        // Release tags are edge-v1.2.3.
        .map(|name| name.strip_prefix("edge-").unwrap_or(&name).to_owned())
}

fn main() {
    // See src/clock.rs.
    let cfg = |name| std::env::var(name).unwrap_or_default();
    if cfg("CARGO_CFG_TARGET_ARCH") == "arm" && cfg("CARGO_CFG_TARGET_ENV") == "musl" {
        println!("cargo:rustc-link-arg=--wrap=__clock_gettime64");
    }
    // Without git, only the package version is known.
    let mut version = std::env::var("CARGO_PKG_VERSION").unwrap();
    if let Some(commit) = git(&["rev-parse", "--short=7", "HEAD"]) {
        version = match source() {
            Some(name) => format!("{name}@{commit}"),
            None => commit,
        };
        // Uncommitted changes to this program, so the commit is not the whole story.
        if git(&["status", "--porcelain", "--", "."]).is_some_and(|s| !s.is_empty()) {
            version.push_str("-local");
            // Tells apart local builds of the same commit.
            let time = Command::new("date").arg("+%m%d-%H%M").output();
            if let Some(time) = time.ok().filter(|t| t.status.success()) {
                version = format!("{version}.{}", String::from_utf8_lossy(&time.stdout).trim());
            }
        }
    }
    println!("cargo:rustc-env=EDGE_VERSION={version}");
    // Orders builds, so an update never goes backwards. Uncommitted work is
    // newer than its commit.
    let time = if version.contains("-local") {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .ok()
            .map(|t| t.as_secs().to_string())
    } else {
        git(&["log", "-1", "--format=%ct"])
    };
    println!(
        "cargo:rustc-env=EDGE_BUILD_TIME={}",
        time.unwrap_or_default()
    );
    let mut inputs = vec![
        "src",
        "index.html",
        "editor",
        "assets",
        "Cargo.toml",
        "Cargo.lock",
    ]
    .into_iter()
    .map(String::from)
    .collect::<Vec<_>>();
    // Committing or switching branches changes the version too.
    for name in ["HEAD", "index", "logs/HEAD"] {
        inputs.extend(git(&["rev-parse", "--git-path", name]));
    }
    for path in inputs {
        if std::path::Path::new(&path).exists() {
            println!("cargo:rerun-if-changed={path}");
        }
    }
}
