//! Update the program from the web page or the API.
//!
//! The work is done by the installer built into this program, so nothing
//! downloaded is run as a script. It replaces this process, therefore progress
//! goes to a log that the new process can still read.
use super::{check_host, invalid, status, Error};
use axum::{http::HeaderMap, http::StatusCode, Json};
use ring::digest::{digest, SHA256};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    path::PathBuf,
    process::Stdio,
    time::{Duration, SystemTime},
};

const INSTALLER: &str = include_str!("../install.sh");
const ASSET: &str = "xiaoai-bridge-edge-armv7";
const GITHUB: &str = "https://github.com/coderzc/open-xiaoai-bridge/releases/download";
const GITEE: &str = "https://gitee.com/coderzc/open-xiaoai-bridge/releases/download";
/// Longer than any download. A log older than this belongs to a dead installer.
const LIMIT: Duration = Duration::from_secs(30 * 60);

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}
/// Where the installer and its log live. Tests point it elsewhere.
fn folder() -> PathBuf {
    env("XIAOAI_UPDATE_DIR").map_or_else(|| "/tmp".into(), PathBuf::from)
}
fn log_path() -> PathBuf {
    folder().join("xiaoai-bridge-edge-update.log")
}

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    #[default]
    Auto,
    Gitee,
    Github,
}
impl Source {
    fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gitee => "gitee",
            Self::Github => "github",
        }
    }
    /// Checksum locations in the order the installer tries them.
    fn checksums(self) -> Vec<String> {
        let github = env("GITHUB_URL").unwrap_or_else(|| GITHUB.into());
        let gitee = env("GITEE_URL").unwrap_or_else(|| GITEE.into());
        match self {
            Self::Auto => vec![github, gitee],
            Self::Github => vec![github],
            Self::Gitee => vec![gitee],
        }
    }
}
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Request {
    source: Source,
}

/// "idle", "running", "done" or "failed", and the installer's last lines.
fn progress() -> (&'static str, Vec<String>) {
    let path = log_path();
    let Ok(text) = std::fs::read_to_string(&path) else {
        return ("idle", Vec::new());
    };
    let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
    let state = match lines.last().and_then(|l| l.strip_prefix("exit ")) {
        Some("0") => "done",
        Some(_) => "failed",
        None => {
            let fresh = std::fs::metadata(&path)
                .and_then(|m| m.modified())
                .is_ok_and(|t| SystemTime::now().duration_since(t).unwrap_or_default() < LIMIT);
            if fresh {
                "running"
            } else {
                "failed"
            }
        }
    };
    if matches!(state, "done" | "failed") && lines.last().is_some_and(|l| l.starts_with("exit ")) {
        lines.pop();
    }
    // A first installation prints a password. Never repeat one.
    lines.retain(|l| !l.contains("密码"));
    let skip = lines.len().saturating_sub(12);
    (state, lines.split_off(skip))
}

pub async fn read(h: HeaderMap) -> Result<Json<Value>, Error> {
    check_host(&h)?;
    let (state, log) = progress();
    Ok(Json(
        json!({"version":status::VERSION,"state":state,"log":log}),
    ))
}

async fn text(url: String) -> Option<String> {
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(8))
        .timeout(Duration::from_secs(30))
        .build()
        .ok()?;
    let mut response = client.get(url).send().await.ok()?.error_for_status().ok()?;
    let mut data = Vec::new();
    while let Some(bytes) = response.chunk().await.ok()? {
        if data.len() + bytes.len() > 512 {
            return None;
        }
        data.extend_from_slice(&bytes);
    }
    String::from_utf8(data).ok()
}
fn own_checksum() -> Option<String> {
    let data = std::fs::read(std::env::current_exe().ok()?).ok()?;
    Some(
        digest(&SHA256, &data)
            .as_ref()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect(),
    )
}

/// Whether a build with this time would replace a newer one. A build without
/// a time was made before times were recorded, so it is older than one with.
fn older(latest: Option<u64>, own: Option<u64>) -> bool {
    match (latest, own) {
        (Some(latest), Some(own)) => latest < own,
        (None, Some(_)) => true,
        _ => false,
    }
}

/// Compare this program with the latest build of the main branch.
pub async fn check(h: HeaderMap, Json(request): Json<Request>) -> Result<Json<Value>, Error> {
    check_host(&h)?;
    for base in request.source.checksums() {
        let Some(sum) = text(format!("{base}/edge-main/{ASSET}.sha256")).await else {
            continue;
        };
        let Some(sum) = sum.split_whitespace().next().filter(|s| s.len() == 64) else {
            continue;
        };
        let own = tokio::task::spawn_blocking(own_checksum)
            .await
            .ok()
            .flatten();
        // "main@1a2b3c4 1798600000"
        let version = text(format!("{base}/edge-main/{ASSET}.version")).await;
        let mut words = version.as_deref().unwrap_or_default().split_whitespace();
        let latest = words.next().map(|v| v.chars().take(64).collect::<String>());
        let time = words.next().and_then(|v| v.parse().ok());
        let differs = own.is_none_or(|own| own != sum);
        let older = differs && latest.is_some() && older(time, status::BUILD_TIME.parse().ok());
        return Ok(Json(json!({
            "version": status::VERSION,
            "latest": latest,
            "available": differs && !older,
            "older": older,
        })));
    }
    Err((
        StatusCode::BAD_GATEWAY,
        match request.source {
            Source::Gitee => "Gitee 上暂时没有可用的版本，可能正在同步，请改用“自动”",
            Source::Github => "连不上 GitHub，请改用“自动”",
            Source::Auto => "GitHub 和 Gitee 都读不到最新版本，请检查音箱的网络",
        },
    ))
}

pub async fn start(h: HeaderMap, Json(request): Json<Request>) -> Result<StatusCode, Error> {
    check_host(&h)?;
    let script = env("XIAOAI_UPDATE_SCRIPT");
    if script.is_none() && !std::path::Path::new("/usr/share/mico/version").exists() {
        return Err(invalid("只能在音箱上升级"));
    }
    // One installer at a time, also across quick double clicks.
    static STARTING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _one = STARTING.lock().unwrap_or_else(|e| e.into_inner());
    if progress().0 == "running" {
        return Err((StatusCode::CONFLICT, "正在升级，请等它完成"));
    }
    let failed = |_| (StatusCode::INTERNAL_SERVER_ERROR, "无法启动升级");
    let installer = folder().join("xiaoai-bridge-edge-update.sh");
    match script {
        Some(path) => std::fs::copy(path, &installer).map(drop),
        None => std::fs::write(&installer, INSTALLER),
    }
    .map_err(failed)?;
    let log = std::fs::File::create(log_path()).map_err(failed)?;
    std::process::Command::new("sh")
        // The wrapper records the result after this process is gone.
        .args(["-c", r#"sh "$0"; echo "exit $?""#])
        .arg(&installer)
        .env("SOURCE", request.source.name())
        .env("VERSION", "main")
        // It already runs on this speaker, tested model or not.
        .env("FORCE", "1")
        .stdin(Stdio::null())
        .stderr(log.try_clone().map_err(failed)?)
        .stdout(log)
        .spawn()
        .map_err(failed)?;
    status::record("开始升级");
    Ok(StatusCode::ACCEPTED)
}

#[cfg(test)]
mod tests {
    use super::older;
    #[test]
    fn never_goes_backwards() {
        assert!(older(Some(1), Some(2)));
        assert!(older(None, Some(2)));
        assert!(!older(Some(2), Some(2)));
        assert!(!older(Some(3), Some(2)));
        assert!(!older(Some(1), None) && !older(None, None));
    }
}
