use super::{fsmn, Shared};
use serde::{Deserialize, Serialize};
use std::{
    process::Stdio,
    sync::Mutex,
    time::{Duration, Instant},
};
use tokio::{
    io::AsyncReadExt,
    process::Command,
    time::{sleep, timeout},
};

#[cfg(feature = "bundled-kws")]
const MODEL: &[u8] = include_bytes!("../assets/fsmn.bin");
#[cfg(feature = "bundled-kws")]
const LABELS: &str = include_str!("../assets/tokens2599");
#[cfg(not(feature = "bundled-kws"))]
const MODEL: &[u8] = &[];
#[cfg(not(feature = "bundled-kws"))]
const LABELS: &str = "";

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub enabled: bool,
    pub detect_only: bool,
    pub words: Vec<String>,
    threshold: f64,
    /// Let the user talk over a reply in continuous conversations. Omitted
    /// while off so earlier versions can still read the configuration.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub barge_in: bool,
    /// Do not say that the bridge is up after a start. Omitted while off.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub silent_start: bool,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            enabled: false,
            detect_only: true,
            words: vec!["小白小白".into(), "龙虾龙虾".into(), "小黑小黑".into()],
            threshold: 0.40,
            barge_in: false,
            silent_start: false,
        }
    }
}
impl Settings {
    pub fn validate(&self) -> Result<(), &'static str> {
        if !(0.05..=0.95).contains(&self.threshold) {
            return Err("检测阈值应为 0.05 至 0.95");
        }
        if self.words.len() > 8 || (self.enabled && self.words.is_empty()) {
            return Err("请设置 1 至 8 个唤醒词");
        }
        for (i, w) in self.words.iter().enumerate() {
            let name = w.split('=').next().unwrap_or_default();
            if !(2..=12).contains(&name.chars().count())
                || !name.chars().all(|c| ('一'..='鿿').contains(&c))
                || self.words[..i]
                    .iter()
                    .any(|v| v.split('=').next() == Some(name))
            {
                return Err("唤醒词需为 2 至 12 个汉字且不能重复");
            }
        }
        if self.enabled && !cfg!(feature = "bundled-kws") {
            return Err("当前程序未打包唤醒模型，请启用 bundled-kws 构建");
        }
        if cfg!(feature = "bundled-kws") {
            fsmn::validate(&self.words, LABELS)
                .map_err(|_| "唤醒词发音重复或模型不支持该读音，请检查同音同调的词")?
        }
        Ok(())
    }
}

#[derive(Default)]
struct State {
    status: &'static str,
    last: Option<(String, f32, Instant)>,
    count: u64,
    last_audio: Option<Instant>,
    pending: Option<(u64, Instant)>,
    muted_until: Option<Instant>,
}
static STATE: std::sync::LazyLock<Mutex<State>> = std::sync::LazyLock::new(Default::default);
fn status(msg: &'static str) {
    STATE.lock().unwrap().status = msg
}
pub fn info() -> serde_json::Value {
    let s = STATE.lock().unwrap();
    let pending = s.pending.is_some_and(|(_, until)| until > Instant::now());
    let muted = s.status == "监听中" && s.muted_until.is_some_and(|t| t > Instant::now());
    serde_json::json!({"barge":super::barge::info(),"audio_recent":s.last_audio.is_some_and(|t|t.elapsed()<Duration::from_secs(3)),"available":cfg!(feature="bundled-kws"),"status":if pending{"等待提问"}else if muted{"播报保护中"}else{s.status},"count":s.count,
 "last":s.last.as_ref().map(|(word,score,time)|serde_json::json!({"word":word,"score":score,"seconds_ago":time.elapsed().as_secs()}))})
}
pub fn take(rev: u64) -> Option<String> {
    let mut state = STATE.lock().unwrap();
    state
        .pending
        .take()
        .filter(|(r, until)| *r == rev && *until > Instant::now())?;
    Some(state.last.as_ref()?.0.clone())
}
/// The next recognized sentence answers this wake.
pub fn expect(rev: u64) {
    STATE.lock().unwrap().pending = Some((rev, Instant::now() + Duration::from_secs(10)));
}
/// The word of the latest detection.
pub fn last_word() -> Option<String> {
    Some(STATE.lock().unwrap().last.as_ref()?.0.clone())
}
pub fn cancel() {
    let mut state = STATE.lock().unwrap();
    state.pending = None;
    state.muted_until = None;
}
pub fn mute(duration: Duration) {
    STATE.lock().unwrap().muted_until = Some(Instant::now() + duration);
}

pub async fn wake() -> bool {
    let mut cmd = Command::new("ubus");
    cmd.args([
        "call",
        "pnshelper",
        "event_notify",
        r#"{"src":1,"event":0}"#,
    ])
    .kill_on_drop(true);
    matches!(timeout(Duration::from_secs(2),cmd.output()).await,Ok(Ok(o)) if o.status.success() && serde_json::from_slice::<serde_json::Value>(&o.stdout).is_ok_and(|v| v["code"]==0))
}
async fn capture(shared: Shared, rev: u64, settings: Settings) -> Result<(), &'static str> {
    let mut detector =
        fsmn::Detector::new(MODEL, LABELS, &settings.words, settings.threshold as f32)
            .map_err(|_| "模型加载失败")?;
    let mut child = Command::new("arecord")
        .args([
            "-q",
            "-t",
            "raw",
            "-D",
            "noop",
            "-f",
            "S16_LE",
            "-r",
            "16000",
            "-c",
            "1",
            "--buffer-size",
            "1600",
            "--period-size",
            "320",
        ])
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|_| "无法启动 arecord")?;
    let mut pcm = child.stdout.take().ok_or("无法读取麦克风")?;
    let mut buf = [0; 800];
    let mut len = 800;
    loop {
        timeout(Duration::from_secs(3), pcm.read_exact(&mut buf[..len]))
            .await
            .map_err(|_| "麦克风无响应")?
            .map_err(|_| "麦克风已断开")?;
        if len == 800 {
            status("监听中")
        }
        STATE.lock().unwrap().last_audio = Some(Instant::now());
        let hit = detector.push(&buf[..len]);
        len = 320;
        let Some((word, score)) = hit else { continue };
        if shared.lock().await.revision != rev {
            return Ok(());
        }
        {
            let mut s = STATE.lock().unwrap();
            let now = Instant::now();
            if s.muted_until.is_some_and(|until| until > now)
                || s.pending.is_some_and(|(_, until)| until > now)
                || s.last
                    .as_ref()
                    .is_some_and(|(_, _, t)| t.elapsed() < Duration::from_millis(1500))
            {
                continue;
            }
            s.last = Some((word, score, now));
            s.count += 1;
            super::status::record("命中自定义唤醒词");
            if settings.detect_only {
                continue;
            }
        }
        // Runs apart so a spoken greeting never stalls the microphone.
        tokio::spawn(super::voice::awaken(shared.clone(), rev));
    }
}
pub async fn supervise(shared: Shared) {
    loop {
        let (rev, settings) = {
            let c = shared.lock().await;
            let mut kws = c.settings.kws.clone();
            if !c.settings.enabled && !kws.detect_only {
                kws.enabled = false;
            }
            (c.revision, kws)
        };
        {
            let mut s = STATE.lock().unwrap();
            s.pending = None;
            s.last_audio = None;
        }
        let changed = async {
            while shared.lock().await.revision == rev {
                sleep(Duration::from_millis(200)).await
            }
        };
        if !settings.enabled {
            status("已关闭");
            changed.await;
            continue;
        }
        status("正在启动");
        tokio::select! {
            _=changed=>{},
            result=capture(shared.clone(),rev,settings)=>{
                if let Err(e)=result{super::status::failure(e);status(e);sleep(Duration::from_secs(3)).await;}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_words_and_thresholds() {
        let mut cfg = Settings {
            words: vec!["小白".into(), "小白".into()],
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
        cfg.words = vec!["小".into()];
        assert!(cfg.validate().is_err());
        cfg.words = vec!["龙虾龙虾".into()];
        assert!(cfg.validate().is_ok());
        cfg.threshold = 0.;
        assert!(cfg.validate().is_err());
    }
    #[test]
    fn one_shot_is_consumed_or_expires() {
        STATE.lock().unwrap().last = Some(("小白小白".into(), 1., Instant::now()));
        STATE.lock().unwrap().pending = Some((1, Instant::now() + Duration::from_secs(1)));
        assert_eq!(take(1).as_deref(), Some("小白小白"));
        assert!(take(1).is_none());
        STATE.lock().unwrap().pending = Some((1, Instant::now() - Duration::from_secs(1)));
        assert!(take(1).is_none());
        STATE.lock().unwrap().pending = Some((1, Instant::now() + Duration::from_secs(1)));
        assert!(take(2).is_none());
    }
    #[test]
    #[cfg(feature = "bundled-kws")]
    fn bundled_model_and_mappings() {
        let cfg = Settings::default();
        assert!(cfg.validate().is_ok());
        assert!(fsmn::Detector::new(MODEL, LABELS, &cfg.words, cfg.threshold as f32).is_ok());
        assert!(fsmn::validate(&["龙虾=龙瞎".into(), "龙瞎".into()], LABELS).is_err());
    }
}
