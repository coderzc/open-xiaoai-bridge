use crate::{storage, Error};
use axum::{
    http::{header, HeaderMap, StatusCode},
    Json,
};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use ring::{
    digest::{digest, SHA256},
    rand::{SecureRandom, SystemRandom},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::Mutex;

const FILE: &str = "api-tokens.json";
#[derive(Clone, Default, Deserialize, Serialize)]
struct Tokens {
    admin: Option<[u8; 32]>,
    user: Option<[u8; 32]>,
    revision: u64,
}
static TOKENS: Mutex<Tokens> = Mutex::const_new(Tokens {
    admin: None,
    user: None,
    revision: 0,
});
pub async fn load() -> std::io::Result<()> {
    if let Some(b) = storage::load(FILE).await? {
        *TOKENS.lock().await = serde_json::from_slice(&b)?
    }
    if tokio::fs::try_exists("api-tokens.json.tmp").await? {
        tokio::fs::remove_file("api-tokens.json.tmp").await?
    }
    Ok(())
}
pub async fn allowed(
    headers: &HeaderMap,
    user_path: bool,
    basic: Option<[u8; 32]>,
    local_setup: bool,
) -> Result<(), StatusCode> {
    let Some(auth) = headers.get(header::AUTHORIZATION) else {
        return if local_setup && !user_path {
            Ok(())
        } else {
            Err(StatusCode::UNAUTHORIZED)
        };
    };
    if headers.get_all(header::AUTHORIZATION).iter().count() != 1 {
        return Err(StatusCode::UNAUTHORIZED);
    }
    let hash = digest(&SHA256, auth.as_bytes());
    if basic.as_ref().is_some_and(|b| hash.as_ref() == b) {
        return Ok(());
    }
    if !auth.as_bytes().starts_with(b"Bearer ") {
        return Err(StatusCode::UNAUTHORIZED);
    }
    let tokens = TOKENS.lock().await;
    if tokens.admin.as_ref().is_some_and(|b| hash.as_ref() == b) {
        return Ok(());
    }
    if tokens.user.as_ref().is_some_and(|b| hash.as_ref() == b) {
        return if user_path {
            Ok(())
        } else {
            Err(StatusCode::FORBIDDEN)
        };
    }
    Err(StatusCode::UNAUTHORIZED)
}
impl Tokens {
    fn view(&self) -> Value {
        json!({"admin":self.admin.is_some(),"user":self.user.is_some(),"revision":self.revision})
    }
}
pub async fn read() -> Json<Value> {
    Json(TOKENS.lock().await.view())
}
#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Role {
    Admin,
    User,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Change {
    role: Role,
    revision: u64,
    revoke: bool,
}
pub async fn write(Json(change): Json<Change>) -> Result<Json<Value>, Error> {
    tokio::spawn(async move {
        let mut current = TOKENS.lock().await;
        if current.revision != change.revision {
            return Err((StatusCode::CONFLICT, "令牌已更新，请重新打开接口令牌"));
        }
        let mut next = current.clone();
        let mut token = None;
        let slot = match change.role {
            Role::Admin => &mut next.admin,
            Role::User => &mut next.user,
        };
        *slot = if change.revoke {
            None
        } else {
            let mut bytes = [0; 32];
            SystemRandom::new()
                .fill(&mut bytes)
                .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "无法生成令牌"))?;
            let value = URL_SAFE_NO_PAD.encode(bytes);
            let hash = digest(&SHA256, format!("Bearer {value}").as_bytes());
            token = Some(value);
            Some(hash.as_ref().try_into().unwrap())
        };
        next.revision += 1;
        storage::save(FILE, &serde_json::to_vec(&next).unwrap())
            .await
            .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "令牌写入失败"))?;
        *current = next;
        let mut result = current.view();
        if let Some(value) = token {
            result["token"] = json!(value)
        }
        Ok(Json(result))
    })
    .await
    .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "令牌操作失败"))?
}
