use super::{services::Result, storage, Config};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD as B64, Engine};
use futures_util::{SinkExt, StreamExt};
use ring::{
    digest,
    rand::SystemRandom,
    signature::{Ed25519KeyPair, KeyPair},
};
use serde_json::{json, Value};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::net::TcpStream;
use tokio_tungstenite::{
    connect_async_with_config,
    tungstenite::{protocol::WebSocketConfig, Message},
    MaybeTlsStream, WebSocketStream,
};
use uuid::Uuid;
type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;
pub const IDENTITY: &str = "openclaw-device.pk8";
pub async fn check_identity() -> Result<()> {
    let error = "OpenClaw 设备身份不可用";
    if let Some(bytes) = storage::load(IDENTITY).await.map_err(|_| error)? {
        Ed25519KeyPair::from_pkcs8(&bytes).map_err(|_| error)?;
    }
    Ok(())
}

async fn identity() -> Result<Ed25519KeyPair> {
    static LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    let _guard = LOCK.lock().await;
    let error = "OpenClaw 设备身份不可用";
    let bytes = match storage::load(IDENTITY).await.map_err(|_| error)? {
        Some(b) => b,
        None => {
            let b = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).map_err(|_| error)?;
            storage::save(IDENTITY, b.as_ref())
                .await
                .map_err(|_| error)?;
            b.as_ref().to_vec()
        }
    };
    Ed25519KeyPair::from_pkcs8(&bytes).map_err(|_| error)
}
async fn receive(ws: &mut Socket) -> Result<Value> {
    loop {
        match ws.next().await {
            Some(Ok(Message::Text(t))) => {
                return serde_json::from_str(&t).map_err(|_| "网关返回格式错误")
            }
            Some(Ok(Message::Ping(_))) => ws.flush().await.map_err(|_| "网关心跳失败")?,
            Some(Ok(Message::Close(_))) | None | Some(Err(_)) => return Err("OpenClaw 连接已断开"),
            _ => continue,
        }
    }
}
async fn send(ws: &mut Socket, method: &str, params: Value) -> Result<String> {
    let id = Uuid::new_v4().to_string();
    let req = json!({"type":"req","id":id,"method":method,"params":params});
    ws.send(Message::Text(req.to_string().into()))
        .await
        .map_err(|_| "网关发送失败")?;
    Ok(id)
}
async fn connect(c: &Config) -> Result<Socket> {
    let s = &c.settings.services;
    let limits = WebSocketConfig::default()
        .max_message_size(Some(524288))
        .max_frame_size(Some(524288));
    let (mut ws, _) = connect_async_with_config(&s.gateway, Some(limits), true)
        .await
        .map_err(|_| "无法连接 OpenClaw")?;
    let challenge = receive(&mut ws).await?;
    if challenge["event"] != "connect.challenge" {
        return Err("网关缺少设备认证挑战");
    }
    let nonce = challenge["payload"]["nonce"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or("网关认证挑战无效")?;
    let key = identity().await?;
    let public = key.public_key().as_ref();
    let device: String = digest::digest(&digest::SHA256, public)
        .as_ref()
        .iter()
        .map(|v| format!("{v:02x}"))
        .collect();
    let at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| "请检查音箱时间")?
        .as_millis() as u64;
    let token = c.key("claw");
    let msg=format!("v3|{device}|gateway-client|backend|operator|operator.read,operator.write|{at}|{token}|{nonce}|linux|");
    let auth = json!({"id":device,"publicKey":B64.encode(public),"signature":B64.encode(key.sign(msg.as_bytes()).as_ref()),"signedAt":at,"nonce":nonce});
    let connect=send(&mut ws,"connect",json!({"minProtocol":3,"maxProtocol":4,"client":{"id":"gateway-client","mode":"backend","version":"0.1.0","displayName":"XiaoAI Bridge Edge","platform":"linux","instanceId":Uuid::new_v4().to_string()},"locale":"zh-CN","role":"operator","caps":[],"scopes":["operator.read","operator.write"],"auth":{"token":token},"device":auth})).await?;
    loop {
        let r = receive(&mut ws).await?;
        if r["type"] == "res" && r["id"] == connect {
            if r["ok"] != true {
                return Err("OpenClaw 认证失败，请检查令牌或批准设备配对");
            }
            break;
        }
    }
    Ok(ws)
}
/// Authenticates without starting a task.
pub async fn check(c: &Config) -> Result<()> {
    connect(c).await.map(drop)
}
pub async fn run(c: &Config, text: &str) -> Result<String> {
    let s = &c.settings.services;
    let mut ws = connect(c).await?;
    let mut run = Uuid::new_v4().to_string();
    let id = send(
        &mut ws,
        "agent",
        json!({"message":text,"sessionKey":s.session_key,"deliver":false,"idempotencyKey":run}),
    )
    .await?;
    let mut reply = String::new();
    loop {
        let r = receive(&mut ws).await?;
        let p = &r["payload"];
        if r["type"] == "res" && r["id"] == id {
            if r["ok"] != true {
                return Err("OpenClaw 拒绝了请求");
            }
            if let Some(v) = p["runId"].as_str() {
                run = v.into()
            }
            if let Some(v) = p.pointer("/result/payloads/0/text").and_then(Value::as_str) {
                return Ok(v.into());
            }
            continue;
        }
        if p["runId"] != run {
            continue;
        }
        let d = &p["data"];
        match r["event"].as_str() {
            Some("agent") if p["stream"] == "assistant" => {
                if let Some(v) = d["text"].as_str().filter(|v| !v.is_empty()) {
                    reply = v.into()
                } else if let Some(v) = d["delta"].as_str() {
                    reply.push_str(v)
                }
                if reply.len() > 65536 {
                    return Err("网关回复过长");
                }
            }
            Some("agent") if p["stream"] == "lifecycle" && d["phase"] == "end" => break,
            Some("agent") if p["stream"] == "lifecycle" && d["phase"] == "error" => {
                return Err("OpenClaw 任务失败")
            }
            Some("run.output") => {
                reply.push_str(p["output"]["text"].as_str().unwrap_or(""));
                if reply.len() > 65536 {
                    return Err("网关回复过长");
                }
            }
            Some("run.completed" | "run.text") => {
                if let Some(v) = p["output"]["text"].as_str().or_else(|| p["text"].as_str()) {
                    reply = v.into()
                }
                break;
            }
            _ => {}
        }
    }
    if reply.trim().is_empty() {
        Err("OpenClaw 没有返回文字")
    } else {
        Ok(reply)
    }
}
