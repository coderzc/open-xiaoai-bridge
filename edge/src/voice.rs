use super::cue::Cue;
use super::services::{Speech, Target};
use super::{Config, Shared};
use serde_json::{json, Value};
use std::{
    io::SeekFrom,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Mutex,
    },
    time::Duration,
};
use tokio::{
    fs,
    io::{AsyncReadExt, AsyncSeekExt},
    process::Command,
    time::sleep,
};

fn recognize(line: &[u8]) -> Option<(String, String)> {
    let event: Value = serde_json::from_slice(line).ok()?;
    let h = &event["header"];
    let p = &event["payload"];
    if h["namespace"] != "SpeechRecognizer"
        || h["name"] != "RecognizeResult"
        || p["is_final"] != true
    {
        return None;
    }
    let first = &p["results"][0];
    let text = first["text"].as_str().or_else(|| first.as_str())?;
    Some((
        h["dialog_id"].as_str().unwrap_or_default().into(),
        text.trim().into(),
    ))
}
pub fn prompt<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    let q = text
        .strip_prefix(prefix)?
        .trim_start_matches([' ', '，', ',', '：', ':']);
    (!q.is_empty()).then_some(q)
}
async fn answer(c: &Config, question: &str, history: &[Value]) -> Option<String> {
    let s = &c.settings;
    let base = s.base_url.trim_end_matches('/');
    let url = if base.ends_with("/chat/completions") {
        base.to_owned()
    } else {
        format!("{base}/chat/completions")
    };
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(s.timeout_secs.into()))
        .build()
        .ok()?;
    let mut request = client.post(url);
    if !c.key("openai").is_empty() {
        request = request.bearer_auth(c.key("openai"))
    }
    if !s.services.openai_session_key.is_empty() {
        request = request.header("X-Hermes-Session-Key", &s.services.openai_session_key)
    }
    if !s.services.openai_session_id.is_empty() {
        request = request.header("X-Hermes-Session-Id", &s.services.openai_session_id)
    }
    let mut messages =
        vec![json!({"role":"system","content":"请用适合音箱朗读的简短中文回答，限 150 字。"})];
    messages.extend_from_slice(history);
    messages.push(json!({"role":"user","content":question}));
    let mut res = request
        .json(&json!({"model":s.model,"stream":false,"messages":messages}))
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?;
    let mut data = Vec::new();
    while let Some(bytes) = res.chunk().await.ok()? {
        if data.len() + bytes.len() > 65536 {
            return None;
        }
        data.extend_from_slice(&bytes);
    }
    let result: Value = serde_json::from_slice(&data).ok()?;
    let text = result["choices"][0]["message"]["content"].as_str()?.trim();
    (!text.is_empty()).then(|| text.chars().take(300).collect())
}
const EXIT_WORDS: &str = "退出,停止,再见,结束对话,退下,下去吧";
/// Whether the whole sentence is one of the exit words. Custom words replace
/// the built-in ones.
pub fn exit_phrase(text: &str, custom: &str) -> bool {
    let marks = ['。', '！', '!', '，', ',', '.', '？', '?', ' '];
    let text = text.trim_matches(marks);
    let words = if custom.trim().is_empty() {
        EXIT_WORDS
    } else {
        custom
    };
    !text.is_empty()
        && words
            .split([',', '，', '、', ';', '；'])
            .any(|word| word.trim_matches(marks) == text)
}
const SPEAK_SCRIPT: &str = "/usr/sbin/tts_play.sh";
/// Speak a short phrase in the agent's voice and wait until it has played.
async fn speak(c: Config, target: Target, text: &str) {
    // Wake words are ignored while the speaker talks, so it cannot wake itself.
    super::kws::mute(Duration::from_secs(60));
    play_phrase(c, target, text).await;
    // Playback is over. Only the tail of the echo is left.
    super::kws::mute(Duration::from_secs(1));
}
async fn play_phrase(mut c: Config, target: Target, text: &str) {
    let provider = c.settings.services.apply_playback(target);
    if provider != Speech::Xiaoai {
        match super::tts::play(&c, provider, text).await {
            Ok(()) => return,
            Err(e) => eprintln!("[TTS] {e}，回退到原生语音"),
        }
    }
    let mut cmd;
    let script = std::path::Path::new(SPEAK_SCRIPT).exists();
    if script {
        // The firmware script blocks until playback ends. It splices the text
        // into JSON, so pass it escaped.
        let escaped = json!(text).to_string();
        cmd = Command::new("sh");
        cmd.args([SPEAK_SCRIPT, &escaped[1..escaped.len() - 1]]);
    } else {
        let payload = json!({"text":text,"save":0}).to_string();
        cmd = Command::new("ubus");
        cmd.args(["call", "mibrain", "text_to_speech", &payload]);
    }
    cmd.kill_on_drop(true)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    // The script exits with 1 after a normal playback when nothing else was
    // playing, so only its completion counts.
    let result = tokio::time::timeout(Duration::from_secs(30), cmd.status()).await;
    if !matches!(result, Ok(Ok(s)) if script || s.success()) {
        super::status::failure("小爱播报命令失败")
    }
}
const STARTUP_TEXT: &str = "小爱桥已启动";

/// The firmware script exits with 1 even after successful playback. On LX06
/// miplayer reports its own events on stderr, independently of mute_stat.
fn startup_result(
    stdout: &[u8],
    stderr: &[u8],
    success: bool,
) -> Result<&'static str, &'static str> {
    let events = String::from_utf8_lossy(stderr);
    if events.contains("event(EndReached)") {
        Ok("启动提示播报完成")
    } else if events.contains("event(Playing)") || events.contains("notify PLAYER STARTED") {
        // Do not repeat a phrase the user may already have heard.
        Ok("启动提示已开始播放")
    } else if events.contains("event(EncounteredError)") {
        Err("启动提示播放失败")
    } else if success
        || stdout
            .split(|b| *b == b'\n')
            .any(|line| line.starts_with(b"/tmp/tts/"))
    {
        // Other firmware versions may omit player diagnostics.
        Ok("启动提示已提交，无法确认播放结果")
    } else {
        Err("启动提示合成失败")
    }
}

async fn startup_phrase(mut c: Config, first: bool) -> Result<&'static str, &'static str> {
    let provider = c.settings.services.apply_playback(Target::Native);
    if first && provider != Speech::Xiaoai {
        if super::tts::play(&c, provider, STARTUP_TEXT).await.is_ok() {
            return Ok("启动提示播报完成");
        }
        super::status::record("启动提示外部播报失败，回退到小爱");
    }
    let output = tokio::time::timeout(
        Duration::from_secs(30),
        Command::new("sh")
            .args([SPEAK_SCRIPT, STARTUP_TEXT])
            .kill_on_drop(true)
            .output(),
    )
    .await
    .map_err(|_| "启动提示播报超时")?
    .map_err(|_| "启动提示命令失败")?;
    startup_result(&output.stdout, &output.stderr, output.status.success())
}

async fn speech_ready() -> bool {
    matches!(tokio::time::timeout(Duration::from_secs(1),
        Command::new("ubus").args(["list", "mibrain"]).kill_on_drop(true).output()
    ).await, Ok(Ok(out)) if out.status.success() && out.stdout.split(|b| b.is_ascii_whitespace()).any(|name| name == b"mibrain"))
}

/// Say once that the bridge is up, when wake words can be used.
pub async fn announce(state: Shared) {
    if !std::path::Path::new(SPEAK_SCRIPT).exists() {
        return;
    }
    let mut stop = super::user::STOP.subscribe();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(180);
    let mut ready = 0;
    let mut attempts = 0;
    while tokio::time::Instant::now() < deadline {
        tokio::select! {
            _ = stop.changed() => return,
            _ = sleep(Duration::from_secs(1)) => {}
        }
        let c = state.lock().await.clone();
        if !c.settings.enabled || c.settings.kws.silent_start {
            return;
        }
        let info = super::kws::info();
        let listening = !c.settings.kws.enabled || info["status"] == "监听中";
        let barge = info["barge"]["status"].as_str().unwrap_or_default();
        let settled = !c.settings.kws.barge_in
            || !matches!(barge, "已关闭" | "正在启动" | "正在恢复原生录音");
        if !listening || !settled || !online() || !speech_ready().await {
            ready = 0;
            continue;
        }
        // The speech process reconnects to the cloud after barge-in restarts it.
        ready += 1;
        if ready < 4 {
            continue;
        }
        ready = 0;
        attempts += 1;
        super::kws::mute(Duration::from_secs(60));
        let result = tokio::select! {
            _ = stop.changed() => { super::kws::cancel(); return; }
            result = startup_phrase(c, attempts == 1) => result,
        };
        super::kws::cancel();
        match result {
            Ok(message) => {
                super::status::record(message);
                return;
            }
            Err(message) if attempts < 3 => super::status::record(format!("{message}，稍后重试")),
            Err(message) => {
                super::status::failure(message);
                return;
            }
        }
    }
    super::status::failure("启动提示等待就绪超时");
}
/// Whether there is a default route.
fn online() -> bool {
    std::fs::read_to_string("/proc/net/route").is_ok_and(|table| {
        table
            .lines()
            .any(|line| line.split_whitespace().nth(1) == Some("00000000"))
    })
}
/// Who a wake word talks to. Routing ignores an empty sentence, so the word
/// stands in for the question.
fn wake_target(c: &Config, word: &str) -> Option<(Target, String)> {
    c.route(word, Some(word))
        .map(|(target, _)| (target, word.to_owned()))
}
/// Restart listening only when this much of the wait is left, about half of one
/// native listening turn.
const REWAKE_MARGIN: Duration = Duration::from_millis(3500);
/// The wait for the first question after a wake word.
static FIRST_UNTIL: Mutex<Option<std::time::Instant>> = Mutex::new(None);
fn waiting(until: std::time::Instant) -> bool {
    until > std::time::Instant::now() + REWAKE_MARGIN
}
/// Time for the firmware to finish a turn before the next one starts.
const SETTLE: Duration = Duration::from_millis(500);
/// The recognizer gave up on silence, but the conversation is not over.
async fn relisten(state: Shared, session: Session) -> Option<Session> {
    sleep(SETTLE).await;
    (state.lock().await.revision == session.revision && wake(session.text_only).await)
        .then_some(session)
}
static GREETING: AtomicBool = AtomicBool::new(false);
/// A custom wake word was heard. Greet if configured, then listen.
pub async fn awaken(state: Shared, revision: u64) {
    let mut stop = super::user::STOP.subscribe();
    let c = state.lock().await.clone();
    let Some(word) = super::kws::last_word() else {
        return;
    };
    let text_only = wake_target(&c, &word).is_some_and(|(target, _)| agent_wake(&c, target, &word));
    let wait = wake_target(&c, &word).map(|(target, _)| c.settings.services.wait(target));
    let greeting = wake_target(&c, &word).map(|(target, _)| {
        let text = c.settings.services.manner(target).0.to_owned();
        (target, text)
    });
    if let Some((target, text)) = greeting.filter(|(_, text)| !text.is_empty()) {
        GREETING.store(true, Ordering::SeqCst);
        // Close an open listening turn, so it cannot hear the greeting.
        release().await;
        super::status::clear_follow();
        let interrupted = tokio::select! {
            _ = speak(c, target, &text) => false,
            _ = stop.changed() => true,
        };
        super::kws::cancel();
        GREETING.store(false, Ordering::SeqCst);
        if interrupted || state.lock().await.revision != revision {
            return;
        }
    }
    // The wait starts once any greeting has been spoken.
    *FIRST_UNTIL.lock().unwrap() = wait.map(|w| std::time::Instant::now() + w);
    super::kws::expect(revision);
    if wake(text_only).await {
        super::cue::play(Cue::Listen);
    } else {
        super::kws::take(revision);
        super::status::failure("原生唤醒失败");
    }
}
/// Match the firmware's button press and release to close native listening
/// and cancel its own answer. Always release, even if the caller is aborted.
async fn release() {
    TURN.fetch_add(1, Ordering::SeqCst);
    let task = tokio::spawn(async {
        for event in [7, 8] {
            let payload = json!({"src":3,"event":event}).to_string();
            let mut cmd = Command::new("ubus");
            cmd.args(["call", "pnshelper", "event_notify", &payload])
                .kill_on_drop(true)
                .stdout(std::process::Stdio::null());
            if !matches!(tokio::time::timeout(Duration::from_millis(500),cmd.status()).await, Ok(Ok(s)) if s.success())
            {
                eprintln!("[Voice] Cancel event {event} failed");
            }
            if event == 7 {
                sleep(Duration::from_millis(100)).await;
            }
        }
    });
    let _ = task.await;
}
/// Say the agent's farewell, or play the end sound.
fn finish(
    c: &Config,
    target: Option<Target>,
    native_pending: bool,
) -> Option<tokio::task::JoinHandle<Option<Session>>> {
    let farewell = target.map_or("", |t| c.settings.services.manner(t).1);
    let (Some(target), false) = (target, farewell.is_empty()) else {
        super::cue::play(Cue::End);
        return None;
    };
    let (c, text) = (c.clone(), farewell.to_owned());
    Some(tokio::spawn(async move {
        if native_pending {
            release().await;
        }
        super::mute::released().await;
        speak(c, target, &text).await;
        None
    }))
}
/// Wake conversations with an agent keep XiaoAI from answering on its own.
fn agent_wake(c: &Config, target: Target, word: &str) -> bool {
    let routes = c.settings.routing.as_ref();
    matches!(target, Target::T3 | Target::Claw | Target::Default)
        && routes.is_some_and(|r| r.continuous(word, Some(word)))
}
/// Lines read from the recognizer's log, and listening turns started.
static ACTIVITY: AtomicU64 = AtomicU64::new(0);
static TURN: AtomicU64 = AtomicU64::new(0);
/// Waking too soon after a turn can leave the speech front end unable to
/// recognize anything, including the native wake word. Restart it then.
fn watch_listening() {
    let turn = TURN.fetch_add(1, Ordering::SeqCst) + 1;
    let seen = ACTIVITY.load(Ordering::SeqCst);
    tokio::spawn(async move {
        // A listening turn reports something within about 7 seconds.
        sleep(Duration::from_secs(12)).await;
        if TURN.load(Ordering::SeqCst) != turn
            || ACTIVITY.load(Ordering::SeqCst) != seen
            || !std::path::Path::new("/etc/init.d/pns").exists()
        {
            return;
        }
        super::status::failure("语音前端无响应，正在重启");
        super::status::clear_follow();
        let _ = Command::new("killall").arg("mipns-xiaomi").status().await;
        super::cue::play(Cue::End);
    });
}
/// Start native listening, for text only when an agent owns the turn.
async fn wake(text_only: bool) -> bool {
    super::mute::off();
    if text_only {
        super::asr::arm();
    } else {
        super::asr::disarm();
    }
    let ok = super::kws::wake().await;
    if ok {
        watch_listening();
    }
    ok
}
struct Session {
    target: Target,
    /// XiaoAI only transcribes the follow-ups.
    text_only: bool,
    revision: u64,
    deadline: std::time::Instant,
    /// Silence until then only restarts native listening.
    listen_until: std::time::Instant,
    /// The reply that was talked over, to recognize its own echo.
    spoken: String,
}
async fn resume(state: &Shared, mut session: Session, external: bool) -> Option<Session> {
    if !external {
        let mut playing = false;
        let start = std::time::Instant::now();
        loop {
            let limit = if playing { 150 } else { 10 };
            if start.elapsed() > Duration::from_secs(limit)
                || state.lock().await.revision != session.revision
            {
                return None;
            }
            let output = tokio::time::timeout(
                Duration::from_secs(1),
                Command::new("mphelper")
                    .arg("mute_stat")
                    .kill_on_drop(true)
                    .output(),
            )
            .await
            .ok()?
            .ok()?;
            if !output.status.success() {
                return None;
            }
            match std::str::from_utf8(&output.stdout).ok()?.trim() {
                "1" => playing = true,
                "0" | "2" | "3" if playing => break,
                "0" | "2" | "3" => {}
                _ => return None,
            }
            sleep(Duration::from_millis(100)).await;
        }
    }
    if state.lock().await.revision != session.revision || !wake(session.text_only).await {
        return None;
    }
    let wait = state.lock().await.settings.services.wait(session.target);
    session.listen_until = std::time::Instant::now() + wait;
    session.deadline = session.listen_until + Duration::from_secs(10);
    super::status::follow(session.revision, session.deadline, session.target);
    super::cue::play(Cue::Listen);
    Some(session)
}
/// The user talked over a reply. Playback has been stopped or is stopped by the
/// wake event. The buffered speech follows once the recognizer listens.
/// Whether the sentence is just part of what the speaker was saying.
fn is_echo(text: &str, spoken: &str) -> bool {
    let letters = |v: &str| -> String { v.chars().filter(|c| c.is_alphanumeric()).collect() };
    let text = letters(text);
    !text.is_empty() && letters(spoken).contains(&text)
}
async fn interrupted(
    state: &Shared,
    spoken: String,
    mut session: Session,
    armed: Option<super::barge::Armed>,
) -> Option<Session> {
    let start = std::time::Instant::now();
    super::kws::cancel();
    if state.lock().await.revision != session.revision || !wake(session.text_only).await {
        return None;
    }
    super::status::record(format!(
        "检测到插话，已停止播报 · {} ms",
        start.elapsed().as_millis()
    ));
    // The recognizer opens its stream shortly after the event is accepted.
    sleep(Duration::from_millis(150)).await;
    armed?.release();
    session.spoken = spoken;
    let wait = state.lock().await.settings.services.wait(session.target);
    session.listen_until = std::time::Instant::now() + wait;
    session.deadline = session.listen_until + Duration::from_secs(20);
    super::status::follow(session.revision, session.deadline, session.target);
    Some(session)
}
async fn dispatch(
    state: Shared,
    mut c: Config,
    question: String,
    session: Session,
    mut continuous: bool,
    muted: bool,
) -> Option<Session> {
    let target = session.target;
    let _activity = super::status::begin(match target {
        Target::Script(i) => format!(
            "执行脚本 · {}",
            c.settings.routing.as_ref()?.scripts[i].name
        ),
        Target::Default => "交给默认问答".into(),
        Target::Native => "交给小爱".into(),
        Target::T3 => "交给 T3 Code".into(),
        Target::Claw => "交给 OpenClaw".into(),
    });
    if target == Target::Native {
        return if continuous {
            resume(&state, session, false).await
        } else {
            None
        };
    }
    let start = std::time::Instant::now();
    // The button sequence is the fallback when the filter cannot be reached.
    if !muted {
        release().await;
        eprintln!("[Voice] Cancel sequence finished in {:?}", start.elapsed());
    }
    if state.lock().await.revision != c.revision {
        return None;
    }
    if !matches!(target, Target::Script(_))
        && (target != Target::Default || !c.settings.script.enabled)
    {
        super::cue::play(Cue::Sent);
    }
    let conversation = continuous;
    let selected = match (target, &c.settings.routing) {
        (Target::Script(i), Some(r)) => {
            Some((&r.scripts[i].script, r.scripts[i].error_reply.trim()))
        }
        (Target::Default, None) if c.settings.script.enabled => {
            Some((&c.settings.script, super::routing::SCRIPT_ERROR))
        }
        _ => None,
    };
    let reply = if let Some((script, error_reply)) = selected {
        match super::script::run(
            c.variables.apply(script.clone()),
            question.clone(),
            super::script::Mode::Live,
        )
        .await
        {
            Ok(reply) => {
                super::status::record(format!("脚本执行成功 · {} ms", start.elapsed().as_millis()));
                reply?
            }
            Err(reason) => {
                super::status::failure("脚本执行失败");
                eprintln!("[Script] {reason}");
                if error_reply.is_empty() {
                    return None;
                }
                error_reply.to_owned()
            }
        }
    } else if matches!(target, Target::Claw | Target::T3) {
        c.agent(target, &question).await.unwrap_or_else(|e| {
            super::status::failure(e);
            continuous = false;
            e.to_owned()
        })
    } else {
        let messages = if continuous {
            c.history.messages()
        } else {
            Vec::new()
        };
        answer(&c, &question, &messages).await.unwrap_or_else(|| {
            super::status::failure("问答请求失败");
            continuous = false;
            "暂时无法获取回答，请检查模型服务。".into()
        })
    };
    if state.lock().await.revision != c.revision {
        return None;
    }
    let reply: String = reply.chars().take(300).collect();
    if continuous
        && target == Target::Default
        && selected.is_none()
        && c.settings.services.local_turns() > 0
    {
        super::history::remember(
            state.clone(),
            c.history.clone(),
            c.revision,
            question,
            reply.clone(),
        )
        .await;
    }
    super::mute::released().await;
    // A failed request ends the conversation, which must be audible.
    if conversation && !continuous {
        speak(c, target, &reply).await;
        super::cue::play(Cue::End);
        return None;
    }
    let playback_target = if selected.is_some() {
        Target::Script(0)
    } else {
        target
    };
    let provider = c.settings.services.apply_playback(playback_target);
    let mut armed = if continuous {
        super::barge::arm()
    } else {
        None
    };
    if provider != Speech::Xiaoai {
        let played = tokio::select! {
            result = super::tts::play(&c, provider, &reply) => result,
            _ = super::barge::heard(&mut armed) => return interrupted(&state, reply, session, armed).await,
        };
        match played {
            Ok(()) => {
                drop(armed);
                super::status::record("语音播报完成");
                return if continuous {
                    resume(&state, session, true).await
                } else {
                    None
                };
            }
            Err(e) => {
                super::status::failure("外部播报失败，回退到小爱");
                eprintln!("[TTS] {e}，回退到原生语音")
            }
        }
    }
    super::kws::mute(Duration::from_secs(
        2 + ((reply.chars().count() as u64).div_ceil(4)).min(60),
    ));
    eprintln!("[Voice] Sending reply after {:?}", start.elapsed());
    let (revision, target, text_only) = (session.revision, session.target, session.text_only);
    // The firmware command may return only after playback, so watch all of it.
    tokio::select! {
        next = native_reply(&state, reply.clone(), session, continuous) => next,
        _ = super::barge::heard(&mut armed) => {
            let session = Session {
                target,
                text_only,
                revision,
                deadline: std::time::Instant::now(),
                listen_until: std::time::Instant::now(),
                spoken: String::new(),
            };
            interrupted(&state, reply, session, armed).await
        }
    }
}
async fn native_reply(
    state: &Shared,
    reply: String,
    session: Session,
    continuous: bool,
) -> Option<Session> {
    let payload = json!({"text":reply,"save":0}).to_string();
    let mut cmd = Command::new("ubus");
    cmd.args(["call", "mibrain", "text_to_speech", &payload])
        .kill_on_drop(true)
        .stdout(std::process::Stdio::null());
    let result = tokio::time::timeout(Duration::from_secs(30), cmd.status()).await;
    if !matches!(&result,Ok(Ok(s)) if s.success()) {
        super::status::failure("小爱播报命令失败")
    }
    match result {
        Ok(Ok(s)) if s.success() => {
            super::status::record("已提交小爱播报");
            if continuous {
                return resume(state, session, false).await;
            }
        }
        Ok(Ok(s)) => eprintln!("[Voice] TTS command exited with {s}"),
        Ok(Err(e)) => eprintln!("[Voice] TTS command failed: {e}"),
        Err(_) => eprintln!("[Voice] TTS command timed out"),
    }
    None
}

/// Changes when the path no longer leads to the open file. The kernel names a
/// removed or renamed file differently.
#[cfg(target_os = "linux")]
fn identity(file: &fs::File, _path: &str) -> std::io::Result<std::path::PathBuf> {
    use std::os::fd::AsRawFd;
    std::fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd()))
}
/// Development machines have no /proc.
#[cfg(not(target_os = "linux"))]
fn identity(_file: &fs::File, path: &str) -> std::io::Result<u64> {
    use std::os::unix::fs::MetadataExt;
    Ok(std::fs::metadata(path)?.ino())
}
pub async fn listen(state: Shared) {
    let path =
        std::env::var("XIAOAI_LOG").unwrap_or_else(|_| "/tmp/mico_aivs_lab/instruction.log".into());
    let mut stop = super::user::STOP.subscribe();
    let mut last_id = String::new();
    let mut active: Option<tokio::task::JoinHandle<Option<Session>>> = None;
    let mut initial = true;
    let mut buf = [0; 4096];
    loop {
        let Ok(mut file) = fs::File::open(&path).await else {
            sleep(Duration::from_secs(1)).await;
            continue;
        };
        // No file status calls here: on the speaker's kernel each one is logged
        // as unsupported, and this loop runs fifty times a second.
        let (Ok(opened), Ok(end)) = (identity(&file, &path), file.seek(SeekFrom::End(0)).await)
        else {
            sleep(Duration::from_secs(1)).await;
            continue;
        };
        let mut offset = if initial { end } else { 0 };
        initial = false;
        if file.seek(SeekFrom::Start(offset)).await.is_err() {
            return;
        }
        let mut line = Vec::new();
        loop {
            if stop.has_changed().unwrap_or(false) {
                stop.borrow_and_update();
                TURN.fetch_add(1, Ordering::SeqCst);
                super::mute::off();
                super::status::clear_follow();
                if let Some(task) = active.take() {
                    task.abort()
                }
            }
            let Ok(n) = file.read(&mut buf).await else {
                break;
            };
            if n == 0 {
                sleep(Duration::from_millis(20)).await;
                // Replaced or truncated: open it again.
                if identity(&file, &path).ok().as_ref() != Some(&opened) {
                    break;
                }
                let Ok(end) = file.seek(SeekFrom::End(0)).await else {
                    break;
                };
                if end < offset || file.seek(SeekFrom::Start(offset)).await.is_err() {
                    break;
                }
                continue;
            }
            offset += n as u64;
            for &b in &buf[..n] {
                if b != b'\n' {
                    if line.len() <= 65536 {
                        line.push(b)
                    }
                    continue;
                }
                let event = if line.len() <= 65536 {
                    recognize(&line)
                } else {
                    None
                };
                if event.is_none() && line.windows(8).any(|w| w == b"\"Dialog\"") {
                    if let Ok(v) = serde_json::from_slice::<Value>(&line) {
                        if v["header"]["name"] == "Finish" {
                            super::mute::finished(v["header"]["dialog_id"].as_str().unwrap_or(""));
                        }
                    }
                }
                if event.is_none() && line.windows(11).any(|w| w == b"AudioPlayer") {
                    if let Ok(v) = serde_json::from_slice::<Value>(&line) {
                        let ours = super::mute::suppresses(
                            v["header"]["dialog_id"].as_str().unwrap_or(""),
                        );
                        // Filtered instructions are logged whether or not
                        // they got through, and never cancel our task.
                        if ours && v["header"]["name"] == "Play" {
                            super::mute::stop_media();
                        }
                        if v["header"]["namespace"] == "AudioPlayer"
                            && !ours
                            && matches!(
                                v["header"]["name"].as_str(),
                                Some("Play" | "PlayList" | "PushAudio" | "Template.PlayInfo")
                            )
                        {
                            super::status::clear_follow();
                            if let Some(task) = active.take() {
                                task.abort()
                            }
                        }
                    }
                }
                line.clear();
                ACTIVITY.fetch_add(1, Ordering::SeqCst);
                let Some((id, text)) = event else { continue };
                if !id.is_empty() && id == last_id {
                    continue;
                }
                last_id = id;
                // Never filter a turn before deciding to take it over.
                super::mute::off();
                let mut previous = None;
                if let Some(task) = active.take() {
                    if task.is_finished() {
                        previous = task.await.ok().flatten()
                    } else if text.is_empty() {
                        active = Some(task);
                        continue;
                    } else {
                        task.abort()
                    }
                }
                super::status::clear_follow();
                let c = state.lock().await.clone();
                if !c.settings.enabled || text.is_empty() {
                    // Silence ends a conversation or an unanswered wake. Not
                    // while a greeting is closing the previous turn.
                    if !c.settings.enabled || GREETING.load(Ordering::SeqCst) {
                        continue;
                    }
                    if previous
                        .as_ref()
                        .is_some_and(|p| p.revision == c.revision && waiting(p.listen_until))
                    {
                        let session = previous.unwrap();
                        active = Some(tokio::spawn(relisten(state.clone(), session)));
                        continue;
                    }
                    let unanswered =
                        super::kws::take(c.revision).and_then(|word| wake_target(&c, &word));
                    if let Some((target, word)) = &unanswered {
                        if FIRST_UNTIL.lock().unwrap().is_some_and(waiting) {
                            super::kws::expect(c.revision);
                            let text_only = agent_wake(&c, *target, word);
                            active = Some(tokio::spawn(async move {
                                sleep(SETTLE).await;
                                wake(text_only).await;
                                None
                            }));
                            continue;
                        }
                    }
                    let ended = previous
                        .map(|p| p.target)
                        .or(unanswered.map(|(target, _)| target));
                    if ended.is_some() {
                        super::status::record("没有听到提问，对话结束");
                        active = finish(&c, ended, false);
                    }
                    continue;
                }
                super::status::record("收到语音识别结果");
                let awakened = super::kws::take(c.revision);
                let previous = previous.filter(|p| {
                    p.revision == c.revision
                        && p.deadline > std::time::Instant::now()
                        && awakened.is_none()
                });
                let routes = c.settings.routing.as_ref();
                let (session, q, continuous, muted) = if let Some(mut session) = previous {
                    let spoken = std::mem::take(&mut session.spoken);
                    let muted = session.target != Target::Native && super::mute::on(&last_id);
                    if is_echo(&text, &spoken) && !exit_phrase(&text, "") {
                        super::status::record("忽略了播报回声，继续听");
                        let state = state.clone();
                        active = Some(tokio::spawn(async move {
                            if !muted {
                                release().await;
                            }
                            super::mute::released().await;
                            resume(&state, session, true).await
                        }));
                        continue;
                    }
                    if exit_phrase(&text, c.settings.services.manner(session.target).2) {
                        super::status::record("退出连续对话");
                        active = finish(&c, Some(session.target), !muted);
                        continue;
                    }
                    (session, text.as_str(), true, muted)
                } else {
                    let (target, q, continuous) = if let Some((target, q)) =
                        c.route(&text, awakened.as_deref())
                    {
                        (
                            {
                                if let Some(r) = routes {
                                    r.record_hit(&text, awakened.as_deref())
                                }
                                target
                            },
                            q,
                            routes.is_some_and(|r| r.continuous(&text, awakened.as_deref())),
                        )
                    } else if awakened.is_none() && routes.is_some_and(|r| r.native_continuous) {
                        (Target::Native, text.as_str(), true)
                    } else {
                        super::status::record("未接管，由小爱处理");
                        continue;
                    };
                    let muted = target != Target::Native && super::mute::on(&last_id);
                    // Saying an exit word right after waking also leaves.
                    let words = c.settings.services.manner(target).2;
                    if awakened.is_some() && target != Target::Native && exit_phrase(q, words) {
                        super::status::record("退出对话");
                        active = finish(&c, Some(target), !muted);
                        continue;
                    }
                    let text_only = awakened
                        .as_deref()
                        .is_some_and(|word| agent_wake(&c, target, word));
                    (
                        Session {
                            target,
                            text_only,
                            revision: c.revision,
                            deadline: std::time::Instant::now(),
                            listen_until: std::time::Instant::now(),
                            spoken: String::new(),
                        },
                        q,
                        continuous,
                        muted,
                    )
                };
                active = Some(tokio::spawn(dispatch(
                    state.clone(),
                    c,
                    q.into(),
                    session,
                    continuous,
                    muted,
                )));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{exit_phrase, is_echo, startup_result};

    #[test]
    fn startup_checks_playback_instead_of_shell_exit_alone() {
        assert!(startup_result(b"", b"", false).is_err());
        assert!(startup_result(b"/tmp/tts/a.mp3", b"event(EncounteredError)", true).is_err());
        assert_eq!(
            startup_result(b"", b"event(Playing) is posted", false),
            Ok("启动提示已开始播放")
        );
        assert_eq!(
            startup_result(b"", b"event(EndReached) is posted", false),
            Ok("启动提示播报完成")
        );
        assert!(startup_result(b"/tmp/tts/a.mp3\n", b"", false).is_ok());
    }

    #[test]
    fn echo_is_part_of_the_reply() {
        assert!(is_echo("好的", "好的，收到了你的问题。"));
        assert!(is_echo("收到了你", "好的，收到了你的问题。"));
        assert!(!is_echo("明天呢", "好的，收到了你的问题。"));
        assert!(!is_echo("好的", ""));
    }
    #[test]
    fn exit_words_match_whole_sentences() {
        assert!(exit_phrase("再见。", ""));
        assert!(!exit_phrase("好的再见", ""));
        assert!(exit_phrase("拜拜！", "拜拜，先这样"));
        assert!(exit_phrase("先这样", "拜拜、先这样"));
        assert!(
            !exit_phrase("再见", "拜拜"),
            "custom words replace the list"
        );
        assert!(!exit_phrase("", "，,"));
    }
}
