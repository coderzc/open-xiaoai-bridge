use axum::{
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, StatusCode},
    response::Html,
    routing::get,
    Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::{fs, sync::Mutex};
mod aec;
mod asr;
mod barge;
mod catalog;
mod claw;
#[cfg(all(target_arch = "arm", target_env = "musl"))]
mod clock;
mod cue;
mod fsmn;
mod history;
mod kws;
mod lan;
mod mute;
mod routing;
mod script;
mod secrets;
mod sections;
mod services;
mod status;
mod storage;
mod t3;
mod tokens;
mod tts;
mod user;
mod variables;
mod voice;

const FILE: &str = "edge-config.json";
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    enabled: bool,
    prefix: String,
    base_url: String,
    model: String,
    timeout_secs: u32,
    #[serde(default)]
    script: script::Script,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    routing: Option<routing::Routing>,
    #[serde(default)]
    kws: kws::Settings,
    #[serde(default)]
    services: services::Services,
}
#[derive(Clone, Serialize, Deserialize)]
struct Config {
    #[serde(skip)]
    history: Arc<history::History>,
    #[serde(default)]
    versions: std::collections::BTreeMap<String, u64>,
    #[serde(default)]
    variables: variables::Variables,
    revision: u64,
    settings: Settings,
    api_key: String,
    #[serde(default)]
    keys: services::Keys,
    #[serde(default)]
    key_refs: services::Keys,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Update {
    revision: u64,
    settings: Settings,
    api_key: Option<String>,
    #[serde(default)]
    keys: services::Keys,
    #[serde(default)]
    key_refs: services::Keys,
}
type Shared = Arc<Mutex<Config>>;
type Error = (StatusCode, &'static str);
fn invalid(message: &'static str) -> Error {
    (StatusCode::UNPROCESSABLE_ENTITY, message)
}
impl Config {
    fn view(&self) -> Json<Value> {
        let mut safe = self.clone();
        safe.redact();
        Json(
            json!({"revision":self.revision,"versions":self.versions,"settings":safe.settings,"key_set":!self.api_key.is_empty(),"key_refs":self.key_refs,"keys_set":self.keys.keys().collect::<Vec<_>>()}),
        )
    }
    fn validate(&self) -> Result<(), Error> {
        self.validate_variables()?;
        let s = &self.settings;
        if let Some(r) = &s.routing {
            r.validate().map_err(invalid)?;
        }
        s.services
            .validate(s, &self.keys, &self.key_refs)
            .map_err(invalid)?;
        s.kws.validate().map_err(invalid)?;
        if s.routing.is_none() && s.kws.enabled && !s.kws.detect_only && !s.enabled {
            return Err(invalid("唤醒后提问需要启用接管"));
        }
        if s.prefix.trim() != s.prefix
            || !(1..=24).contains(&s.prefix.chars().count())
            || s.prefix.chars().any(char::is_control)
        {
            return Err(invalid("指令前缀需为 1 至 24 个字符，首尾不能有空格"));
        }
        if !(3..=120).contains(&s.timeout_secs) {
            return Err(invalid("超时需为 3 至 120 秒"));
        }
        if s.model.trim().is_empty() || s.model.len() > 256 {
            return Err(invalid("请填写模型名称"));
        }
        let url = reqwest::Url::parse(&s.base_url).map_err(|_| invalid("请检查服务地址"))?;
        if !(url.scheme() == "https"
            || (url.scheme() == "http"
                && matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"))))
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err(invalid(
                "请使用 HTTPS 地址，不含凭据、查询参数或片段。本机调试可用 HTTP",
            ));
        }
        if !self.api_key.bytes().all(|b| b.is_ascii_graphic()) {
            return Err(invalid("密钥包含无效字符"));
        }
        Ok(())
    }
    fn updated(&self, mut u: Update) -> Result<Self, Error> {
        if self.revision != u.revision {
            return Err((StatusCode::CONFLICT, "配置已更新，请重新加载后再编辑"));
        }
        if u.settings.base_url != self.settings.base_url
            && (!self.api_key.is_empty() || self.key_refs.contains_key("openai"))
            && !u.key_refs.contains_key("openai")
            && u.api_key.is_none()
        {
            return Err(invalid("更换问答地址时，请重新选择或清除密钥"));
        }
        if !u.settings.script.secrets.is_empty() {
            return Err(invalid("密钥仅支持我的脚本中的命名脚本"));
        }
        if let Some(routes) = &mut u.settings.routing {
            for item in &mut routes.scripts {
                secrets::merge(&mut item.script.secrets, self.saved_secrets(&item.name))
                    .map_err(invalid)?;
            }
        }
        u.settings.services.migrate_timeout();
        u.settings.sync_routes();
        // A newly chosen secret must exist. One deleted later may stay chosen.
        for (name, target) in &u.key_refs {
            if !target.is_empty()
                && self.key_refs.get(name) != Some(target)
                && self.variables.value(target).is_none()
            {
                return Err(invalid("所选密钥不存在，请重新选择"));
            }
        }
        let mut key_refs = self.key_refs.clone();
        if u.api_key.is_some() {
            key_refs.remove("openai");
        }
        for name in u.keys.keys() {
            key_refs.remove(name);
        }
        for (name, target) in u.key_refs {
            if u.keys.contains_key(&name) || (name == "openai" && u.api_key.is_some()) {
                return Err(invalid("无效或重复的服务密钥设置"));
            }
            if target.is_empty() {
                key_refs.remove(&name);
            } else {
                key_refs.insert(name.clone(), target);
            }
            // Switching to a reference also removes the previous dedicated token.
            if name == "openai" {
                u.api_key = Some(String::new());
            } else {
                u.keys.insert(name, String::new());
            }
        }
        let mut next = Self {
            history: Default::default(),
            versions: Default::default(),
            key_refs,
            variables: self.variables.clone(),
            revision: self.revision + 1,
            keys: u.settings.services.merge_keys(self, u.keys)?,
            settings: u.settings,
            api_key: u.api_key.unwrap_or_else(|| self.api_key.clone()),
        };
        next.validate()?;
        next.track(self);
        Ok(next)
    }
    async fn persist(&self) -> std::io::Result<()> {
        storage::save(FILE, &serde_json::to_vec(self)?).await
    }
}
fn check_host(h: &HeaderMap) -> Result<(), Error> {
    match h
        .get("host")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.split(':').next())
    {
        Some("127.0.0.1" | "localhost") => Ok(()),
        _ => Err((StatusCode::FORBIDDEN, "请通过本机访问")),
    }
}
async fn read(State(state): State<Shared>, h: HeaderMap) -> Result<Json<Value>, Error> {
    check_host(&h)?;
    Ok(state.lock().await.view())
}
async fn write(
    State(state): State<Shared>,
    h: HeaderMap,
    Json(u): Json<Update>,
) -> Result<Json<Value>, Error> {
    check_host(&h)?;
    if let Some(r) = &u.settings.routing {
        r.validate().map_err(invalid)?;
        for item in &r.scripts {
            script::run(item.script.clone(), String::new(), script::Mode::Validate)
                .await
                .map_err(invalid)?;
        }
    } else if u.settings.script.enabled {
        script::run(
            u.settings.script.clone(),
            String::new(),
            script::Mode::Validate,
        )
        .await
        .map_err(invalid)?;
    }
    commit(state, u).await
}
async fn commit(state: Shared, u: Update) -> Result<Json<Value>, Error> {
    tokio::spawn(async move {
        let mut current = state.lock().await;
        let mut next = current.updated(u)?;
        current
            .reconcile_history(&mut next)
            .await
            .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "更新对话历史失败"))?;
        next.persist().await.map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "写入失败，请检查目录权限和空间",
            )
        })?;
        *current = next;
        Ok(current.view())
    })
    .await
    .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "保存任务失败"))?
}
#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if let [_, mode, fifo, filter] = &args[..] {
        if mode == "--aec-worker" {
            return Ok(barge::worker(fifo, filter)?);
        }
    }
    match args.get(1).map(String::as_str) {
        Some("--version") => {
            println!("{}", status::VERSION);
            return Ok(());
        }
        Some("--new-login") => return lan::new_login().await,
        _ => {}
    }
    let listener = tokio::net::TcpListener::bind("127.0.0.1:9093").await?;
    let mut config: Config = match storage::load(FILE).await? {
        Some(b) => {
            let raw: Value = serde_json::from_slice(&b).map_err(|_| "Invalid configuration")?;
            let legacy = raw.get("variables").is_none();
            let mut c: Config = serde_json::from_value(raw).map_err(|_| "Invalid configuration")?;
            if legacy {
                c.migrate_variables();
            }
            c
        }
        None => Config {
            history: Default::default(),
            versions: Default::default(),
            variables: Default::default(),
            revision: 0,
            api_key: String::new(),
            keys: Default::default(),
            key_refs: Default::default(),
            settings: Settings {
                enabled: false,
                prefix: "问小白".into(),
                model: "gpt-4o-mini".into(),
                base_url: "https://api.openai.com/v1".into(),
                timeout_secs: 30,
                script: script::Script::default(),
                routing: None,
                kws: kws::Settings::default(),
                services: Default::default(),
            },
        },
    };
    if let Some(routes) = &mut config.settings.routing {
        for item in &mut routes.scripts {
            if item.id.is_empty() {
                use base64::Engine;
                item.id =
                    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(item.name.as_bytes());
            }
        }
    }
    config.settings.services.migrate_timeout();
    config.settings.sync_routes();
    config.validate().map_err(|e| e.1)?;
    for file in [FILE, claw::IDENTITY, history::FILE, "lan.json"] {
        let tmp = format!("{file}.tmp");
        if fs::try_exists(&tmp).await? {
            fs::remove_file(tmp).await?;
        }
    }
    if config.load_history().await.is_err() {
        config.history = Default::default();
        status::failure("OpenAI 对话历史读取失败");
    }
    status::record(format!("启动 版本 {}", status::VERSION));
    claw::check_identity().await?;
    tokens::load().await?;
    let state = Arc::new(Mutex::new(config));
    tokio::spawn(kws::supervise(state.clone()));
    // Recover from a run that stopped with the switch on.
    asr::disarm();
    mute::reset();
    tokio::spawn(voice::listen(state.clone()));
    tokio::spawn(barge::supervise(state.clone()));
    tokio::spawn(voice::announce(state.clone()));
    let router = Router::new()
        .route(
            "/api/v1/admin/agents/openai/history",
            axum::routing::delete(history::clear),
        )
        .route("/", get(|| async { Html(include_str!("../index.html")) }))
        .route(
            "/editor.js",
            get(|| async {
                (
                    [
                        ("content-type", "text/javascript; charset=utf-8"),
                        ("content-encoding", "gzip"),
                    ],
                    &include_bytes!("../editor/bundle.js.gz")[..],
                )
            }),
        )
        .route(
            "/editor.css",
            get(|| async {
                (
                    [
                        ("content-type", "text/css; charset=utf-8"),
                        ("content-encoding", "gzip"),
                    ],
                    &include_bytes!("../editor/bundle.css.gz")[..],
                )
            }),
        )
        .route(
            "/api/v1/admin/kws",
            get(|h: HeaderMap| async move {
                check_host(&h)?;
                Ok::<_, Error>(Json(kws::info()))
            }),
        )
        .route(
            "/api/v1/admin/config",
            get(read)
                .put(write)
                .layer(DefaultBodyLimit::max(512 * 1024)),
        )
        .route(
            "/api/v1/admin/routing",
            get(sections::read_routes).put(sections::routes),
        )
        .route(
            "/api/v1/admin/scripts",
            get(sections::list)
                .put(sections::scripts)
                .post(sections::create),
        )
        .route("/api/v1/admin/agents", get(catalog::list::<false>))
        .route(
            "/api/v1/admin/agents/:id",
            get(catalog::get::<false>).put(catalog::put::<false>),
        )
        .route(
            "/api/v1/admin/agents/:id/test",
            axum::routing::post(catalog::probe::<false>),
        )
        .route("/api/v1/admin/tts", get(catalog::list::<true>))
        .route(
            "/api/v1/admin/tts/:id",
            get(catalog::get::<true>).put(catalog::put::<true>),
        )
        .route(
            "/api/v1/admin/tts/:id/test",
            axum::routing::post(catalog::probe::<true>),
        )
        .route(
            "/api/v1/admin/scripts/:id",
            get(sections::one)
                .put(sections::replace)
                .delete(sections::remove),
        )
        .route("/api/v1/admin/events", get(status::events))
        .route("/api/v1/admin/status", get(status::read))
        .route(
            "/api/v1/admin/variables",
            get(variables::read).put(variables::write),
        )
        .route(
            "/api/v1/admin/routes/test",
            axum::routing::post(routing::preview),
        )
        .route(
            "/api/v1/admin/script/test",
            axum::routing::post(script::test),
        )
        .route("/api/v1/admin/tokens", get(tokens::read).put(tokens::write))
        .route("/api/v1/admin/password", axum::routing::put(lan::password))
        .nest("/api/v1/user", user::router())
        .layer(axum::middleware::from_fn(sections::json_errors))
        .layer(DefaultBodyLimit::max(65536))
        .with_state(state);
    let lan_router = router.clone();
    tokio::spawn(async move {
        if lan::serve(lan_router).await.is_err() {
            eprintln!("[LAN] HTTPS unavailable, check lan.json and network settings");
        }
    });
    axum::serve(listener, lan::local(router).await?).await?;
    Ok(())
}
