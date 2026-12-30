use crate::{services::Speech, status, tts, Shared};
use axum::{
    extract::{DefaultBodyLimit, Multipart, Query, State},
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{future::Future, process::Stdio, sync::LazyLock, time::Duration};
use tokio::{
    io::AsyncWriteExt,
    process::Command,
    sync::{watch, Semaphore},
    time::timeout,
};

type Failure = (StatusCode, Json<Value>);
type Reply = Result<Json<Value>, Failure>;
static PLAYER: Semaphore = Semaphore::const_new(1);
static UPLOAD: Semaphore = Semaphore::const_new(1);
pub static STOP: LazyLock<watch::Sender<()>> = LazyLock::new(|| watch::channel(()).0);

pub fn router() -> Router<Shared> {
    Router::new()
        .route("/health", get(health))
        .route("/status", get(playing))
        .route("/wakeup", post(wakeup))
        .route("/interrupt", post(interrupt))
        .route("/play/text", post(text))
        .route("/play/url", post(url))
        .route(
            "/play/file",
            post(file).layer(DefaultBodyLimit::max(4 * 1024 * 1024 + 16384)),
        )
        .route("/tts", post(synthesize))
}
fn error(code: StatusCode, msg: &str) -> Failure {
    (code, Json(json!({"success":false,"error":msg})))
}
fn bad(msg: &str) -> Failure {
    error(StatusCode::BAD_REQUEST, msg)
}
fn done(ok: bool) -> Reply {
    if ok {
        Ok(Json(json!({"success":true})))
    } else {
        Err(error(StatusCode::BAD_GATEWAY, "音箱执行失败"))
    }
}
async fn command(name: &str, args: &[&str], ms: u64) -> Option<Vec<u8>> {
    if matches!(name, "sh" | "miplayer" | "aplay") {
        let exit = timeout(
            Duration::from_millis(ms),
            Command::new(name)
                .args(args)
                .kill_on_drop(true)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status(),
        )
        .await
        .ok()?
        .ok()?;
        return exit.success().then(Vec::new);
    }
    let output = timeout(
        Duration::from_millis(ms),
        Command::new(name)
            .args(args)
            .kill_on_drop(true)
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output(),
    )
    .await
    .ok()?
    .ok()?;
    output.status.success().then_some(output.stdout)
}
async fn ubus(service: &str, method: &str, data: Value) -> bool {
    command("ubus", &["call", service, method, &data.to_string()], 5000)
        .await
        .is_some_and(|b| {
            b.is_empty()
                || serde_json::from_slice::<Value>(&b)
                    .is_ok_and(|v| v["code"].as_i64().unwrap_or(0) == 0)
        })
}
async fn health() -> Json<Value> {
    let ready = command("pidof", &["mibrain_service"], 1500).await.is_some();
    Json(json!({"success":true,"data":{"status":"healthy","speaker_ready":ready}}))
}
async fn playing() -> Reply {
    let status = if PLAYER.available_permits() == 0 {
        "playing"
    } else {
        let bytes = command("mphelper", &["mute_stat"], 1500)
            .await
            .ok_or_else(|| error(StatusCode::SERVICE_UNAVAILABLE, "播放器不可用"))?;
        match bytes.first() {
            Some(b'1') => "playing",
            Some(b'2') => "paused",
            _ => "idle",
        }
    };
    Ok(Json(json!({"success":true,"data":{"status":status}})))
}
#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Wake {
    silent: bool,
}
async fn wakeup(body: axum::body::Bytes) -> Reply {
    let silent = if body.is_empty() {
        false
    } else {
        serde_json::from_slice::<Wake>(&body)
            .map_err(|_| bad("请提供有效的 silent 布尔值"))?
            .silent
    };
    done(
        ubus(
            "pnshelper",
            "event_notify",
            json!({"src":if silent{1}else{0},"event":0}),
        )
        .await,
    )
}
async fn interrupt() -> Reply {
    STOP.send_replace(());
    crate::kws::cancel();
    command("killall", &["tts_play.sh", "miplayer"], 1500).await;
    let ok = command("mphelper", &["pause"], 2000).await.is_some();
    status::record("API · 打断播放及对话");
    done(ok)
}
async fn play<F: Future<Output = bool> + Send + 'static>(
    blocking: bool,
    mut body: Value,
    job: F,
) -> Reply {
    let permit = PLAYER
        .try_acquire()
        .map_err(|_| error(StatusCode::CONFLICT, "正在播放，请先打断"))?;
    let mut stopped = STOP.subscribe();
    let task = tokio::spawn(async move {
        let _guard = permit;
        let ok = tokio::select! {_=stopped.changed()=>return false,ok=job=>ok};
        if ok {
            status::record("API · 播放请求成功")
        } else {
            status::failure("API · 播放失败")
        }
        ok
    });
    if blocking && !task.await.unwrap_or(false) {
        return done(false);
    }
    body["success"] = json!(true);
    body["accepted"] = json!(!blocking);
    body["blocking"] = json!(blocking);
    Ok(Json(body))
}
#[derive(Deserialize)]
struct Play {
    #[serde(default)]
    blocking: bool,
    #[serde(default = "default_ms")]
    timeout: u64,
}
fn default_ms() -> u64 {
    600000
}
#[derive(Deserialize)]
struct Text {
    text: String,
    #[serde(flatten)]
    play: Play,
}
fn valid(text: &str) -> bool {
    !text.trim().is_empty() && text.len() <= 4096 && !text.contains('\0')
}
async fn text(Json(v): Json<Text>) -> Reply {
    if !valid(&v.text) {
        return Err(bad("请提供 1–4096 字节文本"));
    }
    let wait = v.play.blocking;
    play(
        wait,
        json!({"provider":"xiaoai","speaker":"default"}),
        async move {
            if !wait {
                return ubus("mibrain", "text_to_speech", json!({"text":v.text,"save":0})).await;
            }
            let escaped = serde_json::to_string(&v.text).unwrap();
            command(
                "sh",
                &["/usr/sbin/tts_play.sh", &escaped[1..escaped.len() - 1]],
                v.play.timeout.clamp(1, 600000),
            )
            .await
            .is_some()
        },
    )
    .await
}
#[derive(Deserialize)]
struct Url {
    url: String,
    #[serde(flatten)]
    play: Play,
}
async fn url(Json(v): Json<Url>) -> Reply {
    if v.url.len() > 4096
        || !reqwest::Url::parse(&v.url).is_ok_and(|u| {
            matches!(u.scheme(), "http" | "https")
                && u.username().is_empty()
                && u.password().is_none()
                && u.host_str().is_some()
        })
    {
        return Err(bad("只接受 HTTP(S) 音频地址"));
    }
    let wait = v.play.blocking;
    play(wait, json!({}), async move {
        if !wait {
            return ubus(
                "mediaplayer",
                "player_play_url",
                json!({"url":v.url,"type":1}),
            )
            .await;
        }
        command("miplayer", &["-f", &v.url], v.play.timeout.clamp(1, 600000))
            .await
            .is_some()
    })
    .await
}
#[derive(Deserialize)]
struct Upload {
    #[serde(default)]
    blocking: bool,
    sample_rate: Option<u32>,
}
async fn file(Query(q): Query<Upload>, mut multipart: Multipart) -> Reply {
    let _upload = UPLOAD
        .try_acquire()
        .map_err(|_| error(StatusCode::CONFLICT, "已有上传任务"))?;
    let rate = q.sample_rate.unwrap_or(24000);
    if !(8000..=48000).contains(&rate) {
        return Err(bad("采样率需在 8000–48000 Hz"));
    }
    let mut field = multipart
        .next_field()
        .await
        .map_err(|_| bad("上传失败"))?
        .ok_or_else(|| bad("缺少 file"))?;
    if field.name() != Some("file") {
        return Err(bad("缺少 file"));
    }
    let filename = field
        .file_name()
        .filter(|v| !v.is_empty() && v.len() < 256)
        .ok_or_else(|| bad("文件名无效"))?
        .to_owned();
    let ext = filename.rsplit('.').next().unwrap().to_ascii_lowercase();
    if !matches!(ext.as_str(), "wav" | "mp3" | "pcm") {
        return Err(bad("支持 WAV、MP3 和 PCM"));
    }
    let path = std::env::temp_dir().join(format!("edge-{}.{}", uuid::Uuid::new_v4(), ext));
    let fail = || error(StatusCode::INTERNAL_SERVER_ERROR, "无法写入临时音频");
    let mut f = tokio::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)
        .await
        .map_err(|_| fail())?;
    let audio = tts::Audio(path);
    let mut size = 0;
    while let Some(chunk) = field
        .chunk()
        .await
        .map_err(|_| bad("上传失败或超过 4 MiB"))?
    {
        size += chunk.len();
        if size > 4194304 {
            return Err(error(StatusCode::PAYLOAD_TOO_LARGE, "文件最大 4 MiB"));
        }
        f.write_all(&chunk).await.map_err(|_| fail())?;
    }
    if size == 0 {
        return Err(bad("音频为空"));
    }
    f.flush().await.map_err(|_| fail())?;
    drop(f);
    play(
        q.blocking,
        json!({"filename":filename,"size":size,"sample_rate":rate}),
        async move {
            let path = audio.0.to_str().unwrap();
            if ext == "pcm" {
                command(
                    "aplay",
                    &[
                        "-q",
                        "-t",
                        "raw",
                        "-f",
                        "S16_LE",
                        "-c",
                        "1",
                        "-r",
                        &rate.to_string(),
                        path,
                    ],
                    600000,
                )
                .await
                .is_some()
            } else {
                command("miplayer", &["-f", path], 600000).await.is_some()
            }
        },
    )
    .await
}
const DEFAULT_DOUBAO: &str = "zh_female_shuangkuaisisi_moon_bigtts";
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Synthesis {
    provider: Speech,
    text: String,
    #[serde(default)]
    blocking: bool,
    #[serde(default, alias = "speaker_id", alias = "voice")]
    speaker: String,
    speed: Option<f64>,
    #[serde(default)]
    context_texts: Vec<String>,
    #[serde(default)]
    emotion: String,
    #[serde(default)]
    resource_id: String,
    #[serde(default)]
    app_id: String,
    #[serde(default)]
    access_key: String,
    instruct: Option<String>,
    lang_code: Option<String>,
}
async fn synthesize(State(state): State<Shared>, Json(v): Json<Synthesis>) -> Reply {
    if !valid(&v.text) {
        return Err(bad("请输入有效文本"));
    }
    if v.provider != Speech::Doubao
        && (!v.context_texts.is_empty()
            || !v.emotion.is_empty()
            || !v.resource_id.is_empty()
            || !v.app_id.is_empty()
            || !v.access_key.is_empty())
    {
        return Err(bad("请移除豆包专用参数"));
    }
    if v.provider != Speech::MlxAudio && (v.instruct.is_some() || v.lang_code.is_some()) {
        return Err(bad("instruct 和 lang_code 仅用于 MLX-Audio"));
    }
    if v.provider == Speech::Xiaoai {
        if v.speed.is_some() || !matches!(v.speaker.as_str(), "" | "default") {
            return Err(bad("小爱使用系统音色和语速"));
        }
        return text(Json(Text {
            text: v.text,
            play: Play {
                blocking: v.blocking,
                timeout: default_ms(),
            },
        }))
        .await;
    }
    let mut c = state.lock().await.clone();
    let s = &mut c.settings.services;
    if let Some(speed) = v.speed {
        if !(0.5..=2.).contains(&speed) {
            return Err(bad("语速需在 0.5–2 之间"));
        }
        s.speed = speed;
    }
    s.apply_speaker(v.provider, &v.speaker);
    let speaker = match v.provider {
        Speech::Xiaoai => unreachable!(),
        Speech::Openai => Some(&s.voice),
        Speech::MlxAudio => {
            if let Some(instruct) = v.instruct {
                s.instruct = instruct
            }
            if let Some(lang) = v.lang_code {
                s.lang_code = lang
            }
            (!s.voice_design && !s.mlx_voice.is_empty()).then_some(&s.mlx_voice)
        }
        Speech::Doubao => {
            if !v.app_id.is_empty() || !v.access_key.is_empty() {
                if v.app_id.is_empty() || v.access_key.is_empty() {
                    return Err(bad("应用 ID 和密钥需一起提供"));
                }
                c.key_refs.remove("doubao");
                c.keys.insert("doubao".into(), v.access_key);
                s.app_id = v.app_id;
            }
            if s.speaker.is_empty() {
                s.apply_speaker(Speech::Doubao, DEFAULT_DOUBAO);
            }
            if !v.resource_id.is_empty() {
                s.resource_id = v.resource_id
            } else if s.resource_id.is_empty() {
                s.resource_id = crate::services::resource_for(&s.speaker).into()
            }
            Some(&s.speaker)
        }
    };
    let body = json!({"provider":v.provider,"speaker":speaker});
    s.validate_speech(v.provider, &c.keys, &c.key_refs)
        .map_err(bad)?;
    play(v.blocking, body, async move {
        tts::synthesize(&c, v.provider, &v.text, &v.context_texts, &v.emotion)
            .await
            .is_ok()
    })
    .await
}

#[test]
fn doubao_resource_selection() {
    use crate::services::resource_for;
    assert_eq!(resource_for("zh_female_vv_uranus_bigtts"), "seed-tts-2.0");
    assert_eq!(resource_for(DEFAULT_DOUBAO), "seed-tts-1.0");
    assert_eq!(resource_for("S_custom"), "seed-icl-2.0");
    assert_eq!(resource_for("icl_custom"), "seed-icl-1.0");
}
