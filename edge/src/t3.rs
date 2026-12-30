use super::{
    services::{client, Result},
    Config,
};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use reqwest::header::HeaderValue;
use serde_json::{json, Value};
use std::{
    sync::Mutex,
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use tokio::{
    fs,
    time::{sleep, Duration},
};
use uuid::Uuid;

const DAY: u64 = 86_400_000;
static LAST_NOTICE: Mutex<Option<Instant>> = Mutex::new(None);

/// Expiry in Unix milliseconds. T3 Code tokens start with base64url JSON claims.
/// That is not a public format, so an unreadable token only means "unknown".
pub fn expires_at(token: &str) -> Option<u64> {
    let claims = URL_SAFE_NO_PAD.decode(token.split('.').next()?).ok()?;
    serde_json::from_slice::<Value>(&claims).ok()?["exp"].as_u64()
}
/// Spoken reminder for the last three days before the token expires.
fn reminder(expires_at: u64, now: u64) -> Option<String> {
    let left = expires_at
        .checked_sub(now)
        .filter(|v| (1..=3 * DAY).contains(v))?;
    let left = match left / DAY {
        0 => "将在一天内到期".into(),
        days => format!("还有{days}天到期"),
    };
    Some(format!("另外，T3 Code 的令牌{left}，请及时更换。"))
}
/// The reminder, at most once a day.
fn notice(token: &str) -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64);
    let Some(text) = expires_at(token).and_then(|at| reminder(at, now)) else {
        return String::new();
    };
    let mut last = LAST_NOTICE.lock().unwrap();
    if last.is_some_and(|t| t.elapsed() < Duration::from_millis(DAY)) {
        return String::new();
    }
    *last = Some(Instant::now());
    text
}

struct Mcp<'a> {
    cfg: &'a Config,
    http: reqwest::Client,
    session: Option<HeaderValue>,
    version: String,
    id: u64,
}
fn parse(data: &[u8], sse: bool, id: u64) -> Option<Value> {
    if !sse {
        return serde_json::from_slice::<Value>(data)
            .ok()
            .filter(|v| v["id"] == id);
    }
    let raw = std::str::from_utf8(data).ok()?.replace("\r\n", "\n");
    for event in raw.split("\n\n").take(raw.matches("\n\n").count()) {
        let msg = event
            .lines()
            .filter_map(|l| l.strip_prefix("data:"))
            .collect::<Vec<_>>()
            .join("\n");
        if let Ok(v) = serde_json::from_str::<Value>(&msg) {
            if v["id"] == id {
                return Some(v);
            }
        }
    }
    None
}
impl Mcp<'_> {
    async fn rpc(&mut self, method: &str, params: Value) -> Result<Value> {
        self.id += 1;
        let notice = method == "notifications/initialized";
        let mut body = json!({"jsonrpc":"2.0","method":method,"params":params});
        if !notice {
            body["id"] = self.id.into()
        }
        let mut req = self
            .http
            .post(self.cfg.settings.services.mcp_url.trim_end_matches('/'))
            .bearer_auth(self.cfg.key("t3"))
            .header("accept", "application/json, text/event-stream")
            .timeout(Duration::from_secs(40))
            .json(&body);
        if method != "initialize" {
            req = req.header("MCP-Protocol-Version", &self.version)
        }
        if let Some(s) = &self.session {
            req = req.header("Mcp-Session-Id", s)
        }
        let mut res = req.send().await.map_err(|_| "无法连接 T3")?;
        if matches!(res.status().as_u16(), 401 | 403) {
            return Err("T3 Code 的令牌无效或已过期，请重新获取并更换");
        }
        if !res.status().is_success() {
            return Err("T3 请求失败，请检查地址和授权");
        }
        if method == "initialize" {
            self.session = res.headers().get("mcp-session-id").cloned()
        }
        if notice {
            return Ok(Value::Null);
        }
        let sse = res
            .headers()
            .get("content-type")
            .and_then(|h| h.to_str().ok())
            .is_some_and(|s| s.starts_with("text/event-stream"));
        let mut data = vec![];
        while let Some(b) = res.chunk().await.map_err(|_| "T3 响应中断")? {
            if data.len() + b.len() > 524288 {
                return Err("T3 响应过大");
            }
            data.extend_from_slice(&b);
            if let Some(mut v) = parse(&data, sse, self.id) {
                if !v["error"].is_null() || !v["result"].is_object() {
                    return Err("T3 协议请求失败");
                }
                return Ok(v["result"].take());
            }
        }
        Err("T3 未返回有效结果")
    }
    async fn tool(&mut self, name: &str, args: Value) -> Result<Value> {
        let mut r = self
            .rpc("tools/call", json!({"name":name,"arguments":args}))
            .await?;
        if r["isError"] == true {
            return Err("T3 工具执行失败");
        }
        let data = if r["structuredContent"].is_object() {
            r["structuredContent"].take()
        } else {
            serde_json::from_str(r["content"][0]["text"].as_str().unwrap_or(""))
                .map_err(|_| "T3 响应格式错误")?
        };
        if !data.is_object() || !data["error"].is_null() {
            return Err("T3 任务请求失败");
        }
        Ok(data)
    }
}
async fn connect(c: &Config) -> Result<Mcp<'_>> {
    let mut m = Mcp {
        cfg: c,
        http: client()?,
        session: None,
        version: "2025-06-18".into(),
        id: 0,
    };
    let hello=m.rpc("initialize",json!({"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"xiaoai-bridge-edge","version":"0.1.0"}})).await?;
    m.version = hello["protocolVersion"]
        .as_str()
        .ok_or("T3 协议版本错误")?
        .into();
    m.rpc("notifications/initialized", json!({})).await?;
    Ok(m)
}
/// Authenticates without starting a task.
pub async fn check(c: &Config) -> Result<()> {
    connect(c).await.map(drop)
}
pub async fn run(c: &Config, text: &str) -> Result<String> {
    let s = &c.settings.services;
    let mut m = connect(c).await?;
    let message = if s.rule_prompt.is_empty() {
        text.into()
    } else {
        format!("{text}\n\n{}", s.rule_prompt)
    };
    let mut a = json!({"clientRequestId":Uuid::new_v4().to_string(),"message":message,"outputSchema":{"type":"object","properties":{"summary":{"type":"string"}},"required":["summary"],"additionalProperties":false}});
    let key = json!([s.mcp_url, s.project_id, s.worktree_base, s.runtime_mode]);
    let file = "t3-threads.json";
    let mut saved: Value = match fs::read(file).await {
        Ok(bytes) => serde_json::from_slice(&bytes).map_err(|_| "T3 线程记录无效")?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => json!({}),
        _ => return Err("读取 T3 线程失败"),
    };
    let name = key.to_string();
    let mut thread = if s.thread_id.is_empty() {
        saved[&name].as_str().unwrap_or("").to_owned()
    } else {
        s.thread_id.clone()
    };
    let submitted = if thread.is_empty() {
        a["projectId"] = json!(s.project_id);
        a["title"] = json!("小爱语音任务");
        a["runtimeMode"] = json!(s.runtime_mode);
        if !s.worktree_base.is_empty() {
            a["workspaceStrategy"] = json!({"type":"worktree","baseRef":s.worktree_base})
        }
        let launch = m.tool("t3_thread_launch", a).await?;
        thread = launch["threadId"]
            .as_str()
            .filter(|v| !v.is_empty())
            .ok_or("缺少线程编号")?
            .into();
        saved[name] = json!(thread);
        fs::write("t3-threads.tmp", saved.to_string())
            .await
            .map_err(|_| "保存线程失败")?;
        fs::rename("t3-threads.tmp", file)
            .await
            .map_err(|_| "保存线程失败")?;
        launch
    } else {
        m.tool("t3_thread_interrupt", json!({"threadId":thread}))
            .await?;
        a["threadId"] = json!(thread);
        a["mode"] = json!("queue");
        let sent = m.tool("t3_thread_send", a).await?;
        if sent["threadId"] != thread {
            return Err("T3 线程不匹配");
        }
        sent
    };
    let run = submitted["runId"]
        .as_str()
        .filter(|v| !v.is_empty())
        .ok_or("缺少任务编号")?;
    loop {
        let result = m
            .tool(
                "t3_thread_wait",
                json!({"threadId":thread,"runId":run,"timeoutMs":15000}),
            )
            .await?;
        if result["runId"] != run {
            return Err("T3 任务不匹配");
        }
        if result["status"] == "waiting"
            || result["pendingQuestionRequestIds"]
                .as_array()
                .is_some_and(|v| !v.is_empty())
        {
            return Ok("T3 正在等待确认，请打开任务线程。".into());
        }
        if result["status"] == "completed" {
            let summary = result["output"]["summary"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("T3 任务已完成，请打开线程查看结果。");
            let notice = notice(c.key("t3"));
            // Replies are cut at 300 characters, which must not drop the reminder.
            let room = 300 - notice.chars().count();
            return Ok(summary.chars().take(room).collect::<String>() + &notice);
        }
        if result["timedOut"] != true {
            return Err("T3 任务未完成，请查看线程");
        }
        sleep(Duration::from_secs(1)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn token_expiry() {
        let token = URL_SAFE_NO_PAD.encode(r#"{"kind":"session","exp":1800000000000}"#);
        assert_eq!(
            expires_at(&format!("{token}.signature")),
            Some(1_800_000_000_000)
        );
        for unknown in ["", "test-t3", "e30.signature"] {
            assert_eq!(expires_at(unknown), None);
        }
        let now = 1_800_000_000_000;
        assert!(reminder(now + 5 * DAY / 2, now)
            .unwrap()
            .contains("还有2天到期"));
        assert!(reminder(now + DAY / 2, now).unwrap().contains("一天内"));
        for silent in [now + 4 * DAY, now, now - DAY] {
            assert!(reminder(silent, now).is_none());
        }
    }
    #[test]
    fn sse_matching() {
        let events = b": ping\r\n\r\ndata: {\"id\":1}\r\n\r\ndata: {\"id\":2}\r\n\r\n";
        assert_eq!(parse(events, true, 2).unwrap()["id"], 2);
        assert!(parse(events, true, 3).is_none());
    }
}
