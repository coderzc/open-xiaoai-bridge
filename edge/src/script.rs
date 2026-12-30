use super::{check_host, invalid, Error};
use axum::{http::HeaderMap, Json};
use reqwest::{Client, Url};
use rquickjs::{Context, Function, Runtime};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    cell::Cell,
    collections::BTreeMap,
    time::{Duration, Instant},
};
use tokio::sync::{watch, Semaphore};

static SLOT: Semaphore = Semaphore::const_new(1);
const LIMIT: usize = 16384;
type Result<T> = std::result::Result<T, &'static str>;

#[derive(Default, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Script {
    pub enabled: bool,
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    http_timeout_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub secrets: Vec<super::secrets::Secret>,
    #[serde(default)]
    pub origin: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
}

impl Script {
    pub fn origin(&self) -> Result<Option<Url>> {
        super::secrets::validate(&self.secrets)?;
        if self
            .http_timeout_secs
            .is_some_and(|s| !(1..=20).contains(&s))
        {
            return Err("HTTP 超时范围为 1–20 秒");
        }
        if self.source.len() > LIMIT {
            return Err("脚本不能超过 16 KiB");
        }
        if self.enabled && self.source.trim().is_empty() {
            return Err("请填写脚本");
        }
        if self.env.len() > 32 {
            return Err("最多可用 32 个环境变量");
        }
        for (name, value) in &self.env {
            if name.is_empty()
                || name.len() > 64
                || !name.bytes().enumerate().all(|(i, c)| {
                    c == b'_' || c.is_ascii_alphabetic() || (i > 0 && c.is_ascii_digit())
                })
            {
                return Err(
                    "变量名须以字母或下划线开头，仅含英文字母、数字和下划线，最多 64 个字符",
                );
            }
            if value.len() > 4096 {
                return Err("单个环境变量值不能超过 4 KiB");
            }
        }
        let origin = self.env.get("BASE_URL").map_or("", String::as_str);
        if origin.is_empty() {
            return Ok(None);
        }
        let url = Url::parse(origin).map_err(|_| "BASE_URL 地址无效")?;
        if !matches!(url.scheme(), "http" | "https")
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err("BASE_URL 需要 HTTP(S) 地址，不含账号、查询参数或片段");
        }
        Ok(Some(url))
    }
}

fn resolve_url(input: &str, origin: Option<&Url>) -> Result<Url> {
    if input.contains('\\') || input.chars().any(char::is_control) || input.starts_with("//") {
        return Err("HTTP 地址不能包含反斜线、控制字符或以 // 开头");
    }
    if input.starts_with('/') {
        let base = origin.ok_or("请直接使用完整 HTTP 地址，或设置 BASE_URL 后使用相对路径")?;
        let url = Url::parse(&format!("{}{}", base.as_str().trim_end_matches('/'), input))
            .map_err(|_| "HTTP 路径无效")?;
        if url.origin() != base.origin() {
            return Err("相对路径不能更换主机");
        }
        return Ok(url);
    }
    let url = Url::parse(input).map_err(|_| "请填写完整的 http:// 或 https:// 地址")?;
    if !matches!(url.scheme(), "http" | "https")
        || !input
            .split_once("://")
            .is_some_and(|(scheme, _)| scheme.eq_ignore_ascii_case(url.scheme()))
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return Err("只允许不含账号密码的 HTTP 或 HTTPS 地址");
    }
    Ok(url)
}

async fn request(
    url: Url,
    body: String,
    secret: Option<&super::secrets::Secret>,
    headers: BTreeMap<String, String>,
    timeout: Duration,
) -> Option<String> {
    let client = Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(timeout)
        .build()
        .ok()?;
    let req = if body.is_empty() {
        client.get(url)
    } else {
        client
            .post(url)
            .header("Content-Type", "application/json")
            .body(body)
    };
    let req = match secret {
        Some(s) => s.attach(req)?,
        None => req,
    };
    let mut req = req;
    for (key, value) in headers {
        req = req.header(key, value);
    }
    let mut response = req.send().await.ok()?;
    if !response.status().is_success() {
        return None;
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.ok()? {
        if bytes.len() + chunk.len() > 65536 {
            return None;
        }
        bytes.extend_from_slice(&chunk);
    }
    if bytes.is_empty() {
        return Some("null".into());
    }
    String::from_utf8(bytes).ok()
}

pub enum Mode {
    Validate,
    Live,
}

pub async fn run(mut script: Script, text: String, mode: Mode) -> Result<Option<String>> {
    if !script.origin.is_empty() && !script.env.contains_key("BASE_URL") {
        script
            .env
            .insert("BASE_URL".into(), std::mem::take(&mut script.origin));
    }
    let origin = script.origin()?;
    let permit = SLOT.acquire().await.map_err(|_| "脚本引擎不可用")?;
    let (sender, cancel) = watch::channel(());
    let result =
        tokio::task::spawn_blocking(move || execute(script, text, mode, origin, sender, permit))
            .await
            .map_err(|_| "脚本任务异常")?;
    drop(cancel);
    result
}

fn execute(
    script: Script,
    text: String,
    mode: Mode,
    origin: Option<Url>,
    sender: watch::Sender<()>,
    _permit: tokio::sync::SemaphorePermit<'static>,
) -> Result<Option<String>> {
    let rt = Runtime::new().map_err(|_| "无法启动脚本引擎")?;
    rt.set_memory_limit(2 * 1024 * 1024);
    rt.set_max_stack_size(256 * 1024);
    let start = Instant::now();
    let http_timeout = Duration::from_secs(script.http_timeout_secs.unwrap_or(3));
    let budget = if matches!(mode, Mode::Live) {
        http_timeout + Duration::from_secs(1)
    } else {
        Duration::from_millis(250)
    };
    // Check cancellation between JS instructions as well as during I/O.
    let check = sender.clone();
    rt.set_interrupt_handler(Some(Box::new(move || {
        start.elapsed() > budget || check.is_closed()
    })));
    let context = Context::full(&rt).map_err(|_| "无法创建脚本环境")?;
    context.with(|ctx| {
            let constructor:Function=ctx.globals().get("Function").map_err(|_|"无法初始化脚本")?;
            let body = format!("\"use strict\";\n{}", script.source);
            let handler: Function = constructor.call(("text", body))
                .map_err(|_| "JavaScript 语法错误，请检查函数体")?;
            if matches!(mode,Mode::Validate){return Ok(None)}
            let install_env:Function=ctx.eval(r#"(name,json) => {
                const values = Object.assign(Object.create(null),JSON.parse(json));
                Object.defineProperty(globalThis,name,{value:Object.freeze(values)});
            }"#).map_err(|_|"无法初始化环境变量")?;
            let values=serde_json::to_string(&script.env).map_err(|_|"无法读取环境变量")?;
            install_env.call::<_,()>(("env",values)).map_err(|_|"无法加载环境变量")?;
            let direct:BTreeMap<_,_>=script.secrets.iter().filter_map(|s|s.direct()).collect();
            let values=serde_json::to_string(&direct).map_err(|_|"无法读取脚本密钥")?;
            install_env.call::<_,()>(("secrets",values)).map_err(|_|"无法加载脚本密钥")?;
            let cancel=sender.clone();
            let wait=Function::new(ctx.clone(),move |ms:u32|->bool{
                let delay=Duration::from_millis(ms.into());
                if delay>budget.saturating_sub(start.elapsed()){return false}
                tokio::runtime::Handle::current().block_on(async{
                    tokio::select!{
                        biased;
                        _=cancel.closed()=>false,
                        _=tokio::time::sleep(delay)=>true,
                    }
                })
            }).map_err(|_|"无法绑定延时函数")?;
            ctx.globals().set("sleep",wait).map_err(|_|"无法注册延时函数")?;
            let keys=script.secrets.clone();
            let error = std::rc::Rc::new(Cell::new(None));
            let failure = error.clone();
            let calls=Cell::new(0);
            let fetch = move |path: String, body: String, name:String, raw_headers:String| -> Option<String> {
                failure.set(Some("HTTP 调用超出次数或大小限制"));
                calls.set(calls.get()+1);
                if calls.get() > 4 || path.len() > 2048 || body.len() > LIMIT || raw_headers.len() > LIMIT {
                    return None;
                }
                failure.set(Some("请求头仅支持 Authorization 和 X- 开头的字符串字段"));
                let headers:BTreeMap<String,String>=serde_json::from_str(&raw_headers).ok()?;
                if headers.keys().any(|k| !k.eq_ignore_ascii_case("Authorization") && !k.to_ascii_lowercase().starts_with("x-")) {
                    return None;
                }
                let url=match resolve_url(&path,origin.as_ref()){
                    Ok(url)=>url,
                    Err(reason)=>{failure.set(Some(reason));return None}
                };
                let secret=match super::secrets::resolve(&script.secrets,&name,&url){
                    Ok(s)=>s,Err(reason)=>{failure.set(Some(reason));return None}
                };
                let remaining=budget.checked_sub(start.elapsed())?;

                failure.set(Some("HTTP 请求失败，请检查服务地址、路径和响应状态"));
                let response=tokio::runtime::Handle::current().block_on(async {
                    tokio::select! {
                        biased;
                        _ = sender.closed() => None,
                        answer = tokio::time::timeout(remaining, request(url, body, secret, headers,http_timeout)) => answer.ok().flatten(),
                    }
                })?;
                if secret.is_some_and(|s|s.echoed(&response)){
                    failure.set(Some("接口响应包含密钥，已阻止返回"));
                    return None;
                }
                if serde_json::from_str::<Value>(&response).is_err(){
                    failure.set(Some("HTTP 响应不是有效 JSON，请检查接口返回格式"));
                    return None;
                }
                failure.set(None);
                Some(response)
            };
            let send = Function::new(ctx.clone(), fetch).map_err(|_| "无法绑定 HTTP")?;
            let factory:Function=ctx.eval(include_str!("http.js")).map_err(|_|"无法初始化 HTTP")?;
            let http:rquickjs::Object=factory.call((send,)).map_err(|_|"无法初始化 HTTP")?;
            ctx.globals().set("http",http).map_err(|_|"无法注册 HTTP 工具")?;
            let value: rquickjs::Value = handler.call((text,)).map_err(|_| {
                if start.elapsed() >= budget {
                    "脚本执行超时"
                } else {
                    error.get().unwrap_or("脚本运行时出错，请检查变量和字段。可用 try/catch 处理预期异常")
                }
            })?;
            if value.is_null(){return Ok(None)}
            if value.is_undefined(){return Err("缺少返回值，请用 return 返回字符串或 null")}
            let reply = value.as_string()
                .and_then(|s| s.to_string().ok())
                .ok_or("请返回播报字符串或 null，暂不支持 Promise")?;
            if reply.trim().is_empty(){return Err("播报内容不能为空")}
            if keys.iter().any(|key| key.echoed(&reply)) {
                return Err("返回内容包含密钥，请检查脚本");
            }
            Ok(Some(reply.chars().take(300).collect()))
        })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Test {
    #[serde(default)]
    name: String,
    script: Script,
    text: String,
}
pub async fn test(
    axum::extract::State(state): axum::extract::State<super::Shared>,
    h: HeaderMap,
    Json(mut t): Json<Test>,
) -> std::result::Result<Json<Value>, Error> {
    check_host(&h)?;
    let current = state.lock().await;
    super::secrets::merge(&mut t.script.secrets, current.saved_secrets(&t.name))
        .map_err(invalid)?;
    let script = current.variables.apply(t.script);
    drop(current);
    let reply = run(script, t.text, Mode::Live).await.map_err(invalid)?;
    Ok(Json(json!({"reply":reply})))
}
