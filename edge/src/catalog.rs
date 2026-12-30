use crate::{check_host, invalid, sections, services, Config, Error, Settings, Shared};
use axum::{
    extract::{Path, State},
    http::{HeaderMap, StatusCode},
    Json,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::BTreeMap, time::Duration};

const AGENTS: &[&str] = &["openai", "t3", "claw"];
const TTS: &[&str] = &["general", "speech", "mlx", "doubao", "reply-script"];

fn groups<const IS_TTS: bool>() -> &'static [&'static str] {
    if IS_TTS {
        TTS
    } else {
        AGENTS
    }
}
fn check_group<const IS_TTS: bool>(id: &str) -> Result<(), Error> {
    if groups::<IS_TTS>().contains(&id) {
        Ok(())
    } else {
        Err((StatusCode::NOT_FOUND, "配置项不存在"))
    }
}
fn fields(id: &str) -> &'static [&'static str] {
    match id {
        "openai" => &[
            "history_turns",
            "openai_session_key",
            "openai_session_id",
            "openai.tts",
            "openai.speaker",
            "openai.speed",
            "openai.greeting",
            "openai.farewell",
            "openai.exit_words",
            "openai.wait_secs",
            "base_url",
            "model",
            "timeout_secs",
        ],
        "general" => &["tts", "default_speaker", "speed"],
        "reply-script" => &["script.tts", "script.speaker", "script.speed"],
        "t3" => &[
            "t3.tts",
            "t3.speaker",
            "t3.speed",
            "t3.greeting",
            "t3.farewell",
            "t3.exit_words",
            "t3.wait_secs",
            "t3_timeout",
            "mcp_url",
            "thread_id",
            "project_id",
            "worktree_base",
            "runtime_mode",
            "rule_prompt",
        ],
        "claw" => &[
            "claw.tts",
            "claw.speaker",
            "claw.speed",
            "claw.greeting",
            "claw.farewell",
            "claw.exit_words",
            "claw.wait_secs",
            "gateway",
            "session_key",
            "claw_timeout",
        ],
        "speech" => &["speech_url", "speech_model", "voice"],
        "mlx" => &[
            "mlx_url",
            "mlx_model",
            "mlx_voice",
            "lang_code",
            "voice_design",
            "instruct",
        ],
        "doubao" => &["app_id", "resource_id", "speaker"],
        _ => unreachable!("validated catalog entry"),
    }
}
fn values(s: &Settings, id: &str) -> Value {
    let data = json!(s.services);
    let mut result = json!({});
    for key in fields(id) {
        result[*key] = if *key == "base_url" {
            json!(s.base_url)
        } else if *key == "model" {
            json!(s.model)
        } else if *key == "timeout_secs" {
            json!(s.timeout_secs)
        } else if let Some((name, sub)) = key.split_once('.') {
            match &data[name][sub] {
                Value::Null if matches!(sub, "greeting" | "farewell" | "exit_words") => json!(""),
                value => value.clone(),
            }
        } else {
            data[*key].clone()
        };
    }
    result
}
impl Config {
    pub fn version(&self, key: &str) -> u64 {
        self.versions.get(key).copied().unwrap_or(self.revision)
    }
    pub fn track(&mut self, old: &Self) {
        let mut versions = BTreeMap::new();
        let mut add = |key: &str, same: bool| {
            versions.insert(
                key.to_owned(),
                if same {
                    old.version(key)
                } else {
                    self.revision
                },
            );
        };
        for &id in AGENTS.iter().chain(TTS) {
            add(
                id,
                values(&old.settings, id) == values(&self.settings, id)
                    && old.key_refs.get(id) == self.key_refs.get(id)
                    && old.keys.get(id) == self.keys.get(id)
                    && (id != "openai" || self.api_key == old.api_key),
            );
        }
        let a = self.settings.routing.as_ref();
        let b = old.settings.routing.as_ref();
        add(
            "routing",
            self.settings.enabled == old.settings.enabled
                && json!(self.settings.kws) == json!(old.settings.kws)
                && a.map(|r| json!([r.native_continuous, r.rules]))
                    == b.map(|r| json!([r.native_continuous, r.rules])),
        );
        if let Some(r) = a {
            for item in &r.scripts {
                let same = b
                    .and_then(|r| r.scripts.iter().find(|s| s.id == item.id))
                    .is_some_and(|s| json!(s) == json!(item));
                add(&format!("script:{}", item.id), same);
            }
        }
        self.versions = versions;
    }
    fn service(&self, id: &str) -> Value {
        json!({"id":id,"revision":self.revision,"version":self.version(id),"fields":values(&self.settings,id),"key_ref":self.key_refs.get(id),"key_set":!self.key(id).is_empty()})
    }
}
pub async fn list<const IS_TTS: bool>(
    State(state): State<Shared>,
    h: HeaderMap,
) -> Result<Json<Value>, Error> {
    check_host(&h)?;
    let c = state.lock().await;
    Ok(Json(
        json!({"items":groups::<IS_TTS>().iter().map(|id| c.service(id)).collect::<Vec<_>>(),"revision":c.revision}),
    ))
}
pub async fn get<const IS_TTS: bool>(
    State(state): State<Shared>,
    h: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Value>, Error> {
    check_host(&h)?;
    check_group::<IS_TTS>(&id)?;
    Ok(Json(state.lock().await.service(&id)))
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Patch {
    revision: u64,
    if_version: Option<u64>,
    fields: BTreeMap<String, Value>,
    key_ref: Option<String>,
}
pub async fn put<const IS_TTS: bool>(
    State(state): State<Shared>,
    h: HeaderMap,
    Path(id): Path<String>,
    Json(change): Json<Patch>,
) -> Result<Json<Value>, Error> {
    check_host(&h)?;
    check_group::<IS_TTS>(&id)?;
    let allowed = fields(&id);
    let mut u = sections::snapshot(&state, change.revision, Some(&id), change.if_version).await?;
    let mut data = json!(u.settings.services);
    for (key, value) in change.fields {
        if !allowed.contains(&key.as_str()) {
            return Err(invalid("字段不属于当前服务"));
        }
        let wrong = || invalid("服务字段类型错误");
        match key.as_str() {
            "base_url" => {
                u.settings.base_url = serde_json::from_value(value).map_err(|_| wrong())?
            }
            "model" => u.settings.model = serde_json::from_value(value).map_err(|_| wrong())?,
            "timeout_secs" => {
                u.settings.timeout_secs = serde_json::from_value(value).map_err(|_| wrong())?
            }
            _ => {
                if let Some((name, sub)) = key.split_once('.') {
                    data[name][sub] = value
                } else {
                    data[key] = value
                }
            }
        }
    }
    u.settings.services = serde_json::from_value(data).map_err(|_| invalid("服务字段类型错误"))?;
    if let Some(key) = change.key_ref {
        if address(&u.settings, &id).is_none() {
            return Err(invalid("通用设置不使用密钥"));
        }
        u.key_refs.insert(id.clone(), key);
    }
    let s = &u.settings.services;
    if let Some((addr, ws)) = address(&u.settings, &id) {
        if !addr.is_empty() {
            services::endpoint(addr, ws).map_err(invalid)?
        }
    }
    if id == "t3" && !s.mcp_url.is_empty() && !s.mcp_url.trim_end_matches('/').ends_with("/mcp") {
        return Err(invalid("MCP 地址应以 /mcp 结尾"));
    }
    super::commit(state, u).await
}
fn address<'a>(s: &'a Settings, id: &str) -> Option<(&'a str, bool)> {
    let v = &s.services;
    Some(match id {
        "openai" => (&s.base_url, false),
        "t3" => (&v.mcp_url, false),
        "claw" => (&v.gateway, true),
        "speech" => (&v.speech_url, false),
        "mlx" => (&v.mlx_url, false),
        "doubao" => (
            "https://openspeech.bytedance.com/api/v3/tts/unidirectional",
            false,
        ),
        _ => return None,
    })
}
/// Uses the saved settings and key the same way a real request would, so a
/// pass means the service works and not merely that something answered.
async fn verify(c: &Config, id: &str) -> services::Result<&'static str> {
    match id {
        "t3" => super::t3::check(c).await.map(|()| "连接成功，令牌有效"),
        "claw" => super::claw::check(c).await.map(|()| "连接成功，令牌有效"),
        "openai" => chat(c).await.map(|()| "模型已回复，地址、密钥和模型都可用"),
        _ => {
            let provider = match id {
                "doubao" => services::Speech::Doubao,
                "mlx" => services::Speech::MlxAudio,
                _ => services::Speech::Openai,
            };
            super::tts::play(c, provider, "语音合成正常")
                .await
                .map(|()| "已在音箱上播放试听")
        }
    }
}
async fn chat(c: &Config) -> services::Result<()> {
    let s = &c.settings;
    let base = s.base_url.trim_end_matches('/');
    let url = if base.ends_with("/chat/completions") {
        base.to_owned()
    } else {
        format!("{base}/chat/completions")
    };
    let mut request = services::client()?.post(url).json(&json!({
        "model": s.model,
        "stream": false,
        "messages": [{"role": "user", "content": "只回复 OK"}],
    }));
    if !c.key("openai").is_empty() {
        request = request.bearer_auth(c.key("openai"))
    }
    let response = request.send().await.map_err(|_| "无法连接服务")?;
    match response.status().as_u16() {
        200..=299 => Ok(()),
        401 | 403 => Err("服务拒绝了密钥，请检查密钥"),
        404 => Err("找不到接口或模型，请检查地址和模型名称"),
        _ => Err("服务拒绝了请求，请检查模型名称和账户额度"),
    }
}
pub async fn probe<const IS_TTS: bool>(
    State(state): State<Shared>,
    h: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Value>, Error> {
    check_host(&h)?;
    check_group::<IS_TTS>(&id)?;
    let c = state.lock().await.clone();
    let (url, ws) = address(&c.settings, &id).ok_or(invalid("此项没有服务地址"))?;
    services::endpoint(url, ws).map_err(invalid)?;
    let result = tokio::time::timeout(Duration::from_secs(30), verify(&c, &id))
        .await
        .unwrap_or(Err("服务响应超时"));
    Ok(Json(match result {
        Ok(message) => json!({"ok":true,"message":message}),
        Err(message) => json!({"ok":false,"message":message}),
    }))
}
