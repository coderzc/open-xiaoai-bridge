use crate::{check_host, invalid, kws, routing, script, Error, Shared, Update};
use axum::{
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    response::IntoResponse,
    Json,
};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Routes {
    if_version: Option<u64>,
    revision: u64,
    enabled: bool,
    kws: kws::Settings,
    routing: routing::Routing,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Edit {
    if_version: Option<u64>,
    id: Option<String>,
    revision: u64,
    previous: Option<String>,
    item: Option<routing::Named>,
}
pub async fn routes(
    State(state): State<Shared>,
    h: HeaderMap,
    Json(mut change): Json<Routes>,
) -> axum::response::Result<Json<Value>> {
    check_host(&h)?;
    let mut u = snapshot(&state, change.revision, Some("routing"), change.if_version).await?;
    if !change.routing.scripts.is_empty() {
        return Err(invalid("请单独保存脚本").into());
    }
    change.routing.scripts = library(&mut u)?.scripts.clone();
    if change.routing.rules.len() > 48 {
        return Err(invalid("最多配置 48 条规则").into());
    }
    if h.get("accept").is_some_and(|v| v == "application/json") {
        for (index, r) in change.routing.rules.iter().enumerate() {
            if let Err(message) = change.routing.validate_rule(index, r) {
                return Err((StatusCode::UNPROCESSABLE_ENTITY,Json(json!({"error":{"code":"invalid_rule","index":index,"field":"keyword","message":message}}))).into_response().into());
            }
        }
    }
    u.settings.routing = Some(change.routing);
    u.settings.enabled = change.enabled;
    u.settings.kws = change.kws;
    Ok(super::commit(state, u).await?)
}
pub async fn snapshot(
    state: &Shared,
    revision: u64,
    scope: Option<&str>,
    expected: Option<u64>,
) -> Result<Update, Error> {
    let c = state.lock().await;
    if match (scope, expected) {
        (Some(key), Some(v)) => c.version(key) != v,
        _ => revision != c.revision,
    } {
        return Err((
            StatusCode::CONFLICT,
            "其他页面已更新配置，请先复制未保存的内容再刷新",
        ));
    }
    Ok(Update {
        revision: c.revision,
        settings: c.settings.clone(),
        api_key: None,
        keys: Default::default(),
        key_refs: Default::default(),
    })
}
fn library(u: &mut Update) -> Result<&mut routing::Routing, Error> {
    u.settings
        .routing
        .as_mut()
        .ok_or(invalid("请先保存旧版规则以完成升级"))
}
pub async fn scripts(
    State(state): State<Shared>,
    h: HeaderMap,
    Json(change): Json<Edit>,
) -> Result<Json<Value>, Error> {
    check_host(&h)?;
    let scope = change.id.as_ref().map(|id| format!("script:{id}"));
    let mut u = snapshot(&state, change.revision, scope.as_deref(), change.if_version).await?;
    let r = library(&mut u)?;
    if let Some(item) = &change.item {
        script::run(item.script.clone(), String::new(), script::Mode::Validate)
            .await
            .map_err(invalid)?;
    }
    if change.id.is_some() || change.previous.is_some() {
        let i = r
            .scripts
            .iter()
            .position(|s| match &change.id {
                Some(id) => &s.id == id,
                None => Some(&s.name) == change.previous.as_ref(),
            })
            .ok_or(invalid("原脚本不存在"))?;
        let old = r.scripts[i].name.clone();
        if let Some(mut item) = change.item {
            item.id = r.scripts[i].id.clone();
            super::secrets::merge(&mut item.script.secrets, &r.scripts[i].script.secrets)
                .map_err(invalid)?;
            for rule in &mut r.rules {
                if rule.target == format!("script:{old}") {
                    rule.target = format!("script:{}", item.name)
                }
            }
            r.scripts[i] = item;
        } else {
            if r.rules.iter().any(|x| x.target == format!("script:{old}")) {
                return Err(invalid("请先保存规则，解除对该脚本的引用"));
            }
            r.scripts.remove(i);
        }
    } else {
        let mut item = change.item.ok_or(invalid("请提供脚本内容"))?;
        item.id = uuid::Uuid::new_v4().to_string();
        r.scripts.push(item);
    }
    super::commit(state, u).await
}

pub async fn read_routes(State(state): State<Shared>, h: HeaderMap) -> Result<Json<Value>, Error> {
    check_host(&h)?;
    let c = state.lock().await;
    Ok(Json(
        json!({"revision":c.revision,"version":c.version("routing"),"enabled":c.settings.enabled,"kws":c.settings.kws,"routing":c.settings.routing.as_ref().map(|r|json!({"rules":r.rules,"native_continuous":r.native_continuous}))}),
    ))
}
pub async fn list(State(state): State<Shared>, h: HeaderMap) -> Result<Json<Value>, Error> {
    check_host(&h)?;
    let c = state.lock().await;
    let scripts: Vec<_> = c
        .settings
        .routing
        .iter()
        .flat_map(|r| &r.scripts)
        .map(|s| json!({"name":s.name,"id":s.id,"version":c.version(&format!("script:{}",s.id))}))
        .collect();
    Ok(Json(json!({"revision":c.revision,"scripts":scripts})))
}
pub async fn one(
    State(state): State<Shared>,
    h: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Value>, Error> {
    check_host(&h)?;
    let mut c = state.lock().await.clone();
    c.redact();
    let item = c
        .settings
        .routing
        .iter()
        .flat_map(|r| &r.scripts)
        .find(|s| s.id == id)
        .ok_or((StatusCode::NOT_FOUND, "脚本不存在"))?;
    Ok(Json(
        json!({"revision":c.revision,"version":c.version(&format!("script:{id}")),"item":item}),
    ))
}
pub async fn create(
    state: State<Shared>,
    h: HeaderMap,
    Json(e): Json<Edit>,
) -> Result<Json<Value>, Error> {
    if e.previous.is_some() || e.id.is_some() {
        return Err(invalid("新建脚本无需指定原脚本"));
    }
    scripts(state, h, Json(e)).await
}
pub async fn replace(
    state: State<Shared>,
    h: HeaderMap,
    Path(id): Path<String>,
    Json(mut e): Json<Edit>,
) -> Result<Json<Value>, Error> {
    if e.item.is_none() {
        return Err(invalid("请提供脚本内容"));
    }
    e.id = Some(id);
    scripts(state, h, Json(e)).await
}
#[derive(Deserialize)]
pub struct Delete {
    revision: u64,
    if_version: Option<u64>,
}
pub async fn remove(
    state: State<Shared>,
    h: HeaderMap,
    Path(id): Path<String>,
    Query(q): Query<Delete>,
) -> Result<Json<Value>, Error> {
    scripts(
        state,
        h,
        Json(Edit {
            revision: q.revision,
            if_version: q.if_version,
            id: Some(id),
            item: None,
            previous: None,
        }),
    )
    .await
}

pub async fn json_errors(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let path = req.uri().path().to_owned();
    let wants_json = path.starts_with("/api/v1/admin/")
        && req
            .headers()
            .get("accept")
            .is_some_and(|v| v == "application/json");
    let res = next.run(req).await;
    let status = res.status();
    if !wants_json
        || status.is_success()
        || res
            .headers()
            .get("content-type")
            .is_some_and(|v| v == "application/json")
    {
        return res;
    }
    let bytes = axum::body::to_bytes(res.into_body(), 4096)
        .await
        .unwrap_or_default();
    let text = std::str::from_utf8(&bytes).unwrap_or("");
    let (code, message) = match status.as_u16() {
        409 => (
            "conflict",
            "此项已被其他页面更新。草稿已保留，可放弃修改并载入最新版本。",
        ),
        413 => ("too_large", "请求内容过大"),
        404 => ("not_found", "配置项不存在"),
        400 | 422 if text.starts_with("Failed") || text.starts_with("Expected") => {
            ("invalid_request", "字段缺失或格式错误")
        }
        400 | 422 => ("invalid_field", text),
        _ => ("request_failed", "操作失败，请检查连接或存储空间"),
    };
    let field = if status == StatusCode::CONFLICT {
        "revision"
    } else if text.contains("正则") || text.contains("关键词") {
        "keyword"
    } else if text.contains("唤醒词") {
        "kws.words"
    } else if text.contains("脚本名") {
        "name"
    } else if text.contains("语法") {
        "source"
    } else if text.contains("密钥") || text.contains("令牌") {
        "key_ref"
    } else if text.contains("地址") {
        "endpoint"
    } else {
        ""
    };
    (
        status,
        Json(json!({"error":{"code":code,"message":message,"path":path,"field":field}})),
    )
        .into_response()
}
