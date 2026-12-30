use crate::{check_host, kws, Error, Shared};
use axum::{extract::State, http::HeaderMap, Json};
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    sync::Mutex,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

/// Branch or tag and commit, set by build.rs.
pub const VERSION: &str = env!("EDGE_VERSION");
/// Commit time in seconds, empty when built without git.
pub const BUILD_TIME: &str = env!("EDGE_BUILD_TIME");
static EVENTS: Mutex<VecDeque<(SystemTime, String)>> = Mutex::new(VecDeque::new());
pub fn record(message: impl Into<String>) {
    let message = message.into();
    // Events hold no recognized text. The system log keeps them over restarts.
    if std::path::Path::new("/tmp/log/messages").exists() {
        let line = message.clone();
        std::thread::spawn(move || {
            let _ = std::process::Command::new("logger")
                .args(["-t", "xiaoai-bridge-edge", "-p", "3", &line])
                .status();
        });
    }
    let mut log = EVENTS.lock().unwrap();
    if log.len() >= 32 {
        log.pop_back();
    }
    log.push_front((SystemTime::now(), message));
}
fn system() -> Value {
    let mut aivs = false;
    let mut brain = false;
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return Value::Null;
    };
    for entry in entries.flatten() {
        if entry.file_name().to_string_lossy().parse::<u32>().is_err() {
            continue;
        }
        if let Ok(name) = std::fs::read_to_string(entry.path().join("comm")) {
            match name.trim() {
                "mico_aivs_lab" => aivs = true,
                "mibrain_service" => brain = true,
                _ => {}
            }
            if aivs && brain {
                break;
            }
        }
    }
    let memory = std::fs::read_to_string("/proc/meminfo").ok().and_then(|s| {
        s.lines().find_map(|l| {
            l.strip_prefix("MemAvailable:")?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        })
    });
    json!({"aivs":aivs,"brain":brain,"available_kib":memory})
}
pub async fn read(State(state): State<Shared>, h: HeaderMap) -> Result<Json<Value>, Error> {
    check_host(&h)?;
    let system = tokio::task::spawn_blocking(system)
        .await
        .unwrap_or_default();
    let c = state.lock().await;
    let t3_expires_at = c
        .settings
        .services
        .t3
        .enabled
        .then(|| crate::t3::expires_at(c.key("t3")))
        .flatten();
    Ok(Json(
        json!({"version":VERSION,"system":system,"activity":ACTIVE.lock().unwrap().as_deref(),"last_error":last_error(),"kws":kws::info(),"revision":c.revision,"enabled":c.settings.enabled,"events":recent(),"follow_up":conversation(c.revision),"hits":stats(),"t3_expires_at":t3_expires_at}),
    ))
}

use crate::{routing::Rule, services::Target};
static FOLLOW: Mutex<Option<(u64, Instant, Target)>> = Mutex::new(None);
static HITS: Mutex<VecDeque<(String, u64, SystemTime)>> = Mutex::new(VecDeque::new());
pub fn follow(revision: u64, until: Instant, target: Target) {
    *FOLLOW.lock().unwrap() = Some((revision, until, target))
}
pub fn clear_follow() {
    *FOLLOW.lock().unwrap() = None
}
fn conversation(revision: u64) -> Option<&'static str> {
    let (rev, until, target) = (*FOLLOW.lock().unwrap())?;
    if rev != revision || until <= Instant::now() {
        return None;
    }
    Some(match target {
        Target::Claw => "claw",
        Target::T3 => "t3",
        Target::Native => "xiaoai",
        Target::Default => "openai",
        Target::Script(_) => return None,
    })
}
pub fn hit(rule: &Rule) {
    let key = serde_json::to_string(rule).unwrap();
    let mut h = HITS.lock().unwrap();
    let n = h
        .iter()
        .position(|(k, _, _)| *k == key)
        .and_then(|i| h.remove(i))
        .map_or(1, |(_, n, _)| n + 1);
    h.push_front((key, n, SystemTime::now()));
    h.truncate(48);
}
pub fn stats() -> Vec<Value> {
    HITS.lock().unwrap().iter().map(|(key,count,time)|json!({"rule":serde_json::from_str::<Value>(key).unwrap(),"count":count,"at":millis(*time)})).collect()
}
pub async fn events(h: HeaderMap) -> Result<Json<Value>, Error> {
    check_host(&h)?;
    Ok(Json(json!({"events":recent(),"hits":stats()})))
}
fn millis(time: SystemTime) -> u64 {
    time.duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}
fn recent() -> Vec<Value> {
    EVENTS
        .lock()
        .unwrap()
        .iter()
        .map(|(t, m)| json!({"at":millis(*t),"message":m}))
        .collect()
}

static LAST_ERROR: Mutex<Option<(Instant, &'static str)>> = Mutex::new(None);
pub fn failure(message: &'static str) {
    *LAST_ERROR.lock().unwrap() = Some((Instant::now(), message));
    record(message);
}
fn last_error() -> Option<Value> {
    LAST_ERROR
        .lock()
        .unwrap()
        .map(|(time, msg)| json!({"age":time.elapsed().as_secs(),"message":msg}))
}
static ACTIVE: Mutex<Option<std::sync::Arc<str>>> = Mutex::new(None);
pub struct Activity(std::sync::Arc<str>);
pub fn begin(name: String) -> Activity {
    record(&name);
    let item = Activity(name.into());
    *ACTIVE.lock().unwrap() = Some(item.0.clone());
    item
}
impl Drop for Activity {
    fn drop(&mut self) {
        let mut current = ACTIVE.lock().unwrap();
        if current
            .as_ref()
            .is_some_and(|entry| std::sync::Arc::ptr_eq(entry, &self.0))
        {
            *current = None
        }
    }
}
