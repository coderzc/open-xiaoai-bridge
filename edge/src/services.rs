use super::{invalid, Config, Error, Settings};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Duration;

pub type Keys = BTreeMap<String, String>;
pub type Result<T> = std::result::Result<T, &'static str>;

#[derive(Default, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Speech {
    #[default]
    Xiaoai,
    Openai,
    MlxAudio,
    Doubao,
}

#[derive(Clone, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct Playback {
    pub tts: Option<Speech>,
    pub speaker: String,
    pub speed: Option<f64>,
    /// Spoken after this agent's custom wake word, before listening.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub greeting: String,
    /// Spoken when a conversation with this agent ends.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub farewell: String,
    /// Sentences that end the conversation. Empty uses the built-in list.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub exit_words: String,
    /// How long to keep listening for a question. Unset means 30 seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wait_secs: Option<u16>,
}
#[derive(Clone, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct Route {
    pub enabled: bool,
    pub prefix: String,
    pub wake: String,
    pub tts: Option<Speech>,
    pub speaker: String,
    pub speed: Option<f64>,
    /// Spoken after this agent's custom wake word, before listening.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub greeting: String,
    /// Spoken when a conversation with this agent ends.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub farewell: String,
    /// Sentences that end the conversation. Empty uses the built-in list.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub exit_words: String,
    /// How long to keep listening for a question. Unset means 30 seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wait_secs: Option<u16>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Services {
    pub openai: Playback,
    pub script: Playback,
    pub default_speaker: String,
    pub t3: Route,
    pub claw: Route,
    pub mcp_url: String,
    pub project_id: String,
    pub thread_id: String,
    pub rule_prompt: String,
    pub runtime_mode: String,
    pub worktree_base: String,
    pub gateway: String,
    pub session_key: String,
    /// Sent as `X-Hermes-Session-Key` with OpenAI-compatible chats. Empty sends nothing.
    pub openai_session_key: String,
    /// Sent as `X-Hermes-Session-Id`. The server then keeps the conversation,
    /// so none is stored or sent from here.
    pub openai_session_id: String,
    pub tts: Speech,
    pub speech_url: String,
    pub speech_model: String,
    pub voice: String,
    pub mlx_url: String,
    pub mlx_model: String,
    pub mlx_voice: String,
    pub lang_code: String,
    pub instruct: String,
    pub voice_design: bool,
    pub app_id: String,
    pub resource_id: String,
    pub speaker: String,
    pub speed: f64,
    pub history_turns: u8,
    pub t3_timeout: u64,
    pub claw_timeout: u64,
    #[serde(skip_serializing)]
    agent_timeout: Option<u64>,
}
impl Default for Services {
    fn default() -> Self {
        Self {
            openai: Default::default(),
            script: Default::default(),
            default_speaker: String::new(),
            t3: Route {
                prefix: "让小白".into(),
                wake: "小白小白".into(),
                ..Default::default()
            },
            claw: Route {
                prefix: "让龙虾".into(),
                wake: "龙虾龙虾".into(),
                ..Default::default()
            },
            mcp_url: String::new(),
            project_id: String::new(),
            thread_id: String::new(),
            worktree_base: String::new(),
            runtime_mode: "approval-required".into(),
            rule_prompt: "请提供一段简短的中文语音摘要，说明实际结果以及是否需要用户处理。".into(),
            gateway: String::new(),
            session_key: "agent:main:main".into(),
            openai_session_key: String::new(),
            openai_session_id: String::new(),
            tts: Speech::Xiaoai,
            speech_url: "https://api.openai.com/v1".into(),
            speech_model: "tts-1".into(),
            voice: "alloy".into(),
            mlx_url: String::new(),
            mlx_model: "Qwen3-TTS".into(),
            mlx_voice: String::new(),
            lang_code: "zh".into(),
            instruct: String::new(),
            voice_design: false,
            app_id: String::new(),
            resource_id: "seed-tts-2.0".into(),
            speaker: String::new(),
            speed: 1.,
            history_turns: 4,
            t3_timeout: 300,
            claw_timeout: 300,
            agent_timeout: None,
        }
    }
}
impl Services {
    /// Turns of OpenAI history to keep and send from here.
    pub fn local_turns(&self) -> u8 {
        if self.openai_session_id.is_empty() {
            self.history_turns
        } else {
            0
        }
    }
}
fn check_speaker(value: &str) -> Result<()> {
    if value.len() > 256 || value.trim() != value || value.chars().any(char::is_control) {
        return Err("音色 ID 最多 256 字节，不能含首尾空格或控制字符");
    }
    Ok(())
}
pub fn resource_for(id: &str) -> &'static str {
    if include_str!("doubao-v2-ids.txt")
        .lines()
        .any(|known| known == id)
    {
        "seed-tts-2.0"
    } else if id.starts_with("S_") || id.starts_with("DiT_") || id.starts_with("saturn_") {
        "seed-icl-2.0"
    } else if id.to_lowercase().starts_with("icl_") {
        "seed-icl-1.0"
    } else {
        "seed-tts-1.0"
    }
}
pub fn endpoint(s: &str, ws: bool) -> Result<()> {
    let url = reqwest::Url::parse(s).map_err(|_| "服务地址无效")?;
    let local = match url.host_str().unwrap_or_default() {
        "localhost" | "[::1]" => true,
        host => host.parse::<std::net::Ipv4Addr>().is_ok_and(|a| {
            a.is_private()
                || a.is_loopback()
                || a.is_link_local()
                || (a.octets()[0] == 100 && (64..128).contains(&a.octets()[1]))
        }),
    };
    let (secure, plain) = if ws { ("wss", "ws") } else { ("https", "http") };
    if (url.scheme() != secure && !(local && url.scheme() == plain))
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(
            "请填写 HTTPS 或 WSS 地址，局域网 IP 可使用 HTTP 或 WS，地址不能含凭据或查询参数",
        );
    }
    Ok(())
}
impl Services {
    /// Greeting, farewell and exit words. Scripts and native chat have none.
    pub fn manner(&self, target: Target) -> (&str, &str, &str) {
        match target {
            Target::Default => (
                &self.openai.greeting,
                &self.openai.farewell,
                &self.openai.exit_words,
            ),
            Target::T3 => (&self.t3.greeting, &self.t3.farewell, &self.t3.exit_words),
            Target::Claw => (
                &self.claw.greeting,
                &self.claw.farewell,
                &self.claw.exit_words,
            ),
            Target::Script(_) | Target::Native => ("", "", ""),
        }
    }
    /// Silence allowed before an agent conversation ends. Scripts and native
    /// chat are left to the firmware, which gives up after about 7 seconds.
    pub fn wait(&self, target: Target) -> Duration {
        let secs = match target {
            Target::Default => self.openai.wait_secs,
            Target::T3 => self.t3.wait_secs,
            Target::Claw => self.claw.wait_secs,
            Target::Script(_) | Target::Native => return Duration::ZERO,
        };
        Duration::from_secs(secs.unwrap_or(30).into())
    }
    pub fn migrate_timeout(&mut self) {
        if let Some(seconds) = self.agent_timeout.take() {
            self.t3_timeout = seconds;
            self.claw_timeout = seconds;
        }
    }

    fn destinations(&self) -> [(&'static str, &str); 5] {
        [
            ("t3", &self.mcp_url),
            ("claw", &self.gateway),
            ("speech", &self.speech_url),
            ("mlx", &self.mlx_url),
            ("doubao", &self.app_id),
        ]
    }
    pub fn merge_keys(&self, old: &Config, mut updates: Keys) -> std::result::Result<Keys, Error> {
        let mut keys = old.keys.clone();
        for ((name, url), (_, prev)) in self
            .destinations()
            .into_iter()
            .zip(old.settings.services.destinations())
        {
            if let Some(key) = updates.remove(name) {
                if !key.bytes().all(|b| b.is_ascii_graphic()) {
                    return Err(invalid("令牌含有空格或非法字符"));
                }
                if key.is_empty() {
                    keys.remove(name);
                } else {
                    keys.insert(name.into(), key);
                }
            } else if url != prev && (keys.contains_key(name) || old.key_refs.contains_key(name)) {
                return Err(invalid("服务地址变更，请重新选择、填写或清除对应令牌"));
            }
        }
        if !updates.is_empty() {
            return Err(invalid("未知凭据类型"));
        }
        Ok(keys)
    }
    pub fn validate(&self, s: &Settings, keys: &Keys, refs: &Keys) -> Result<()> {
        if [
            self.openai.wait_secs,
            self.t3.wait_secs,
            self.claw.wait_secs,
        ]
        .iter()
        .any(|v| v.is_some_and(|v| !(7..=60).contains(&v)))
        {
            return Err("等待提问时间应为 7 至 60 秒");
        }
        for target in [Target::Default, Target::T3, Target::Claw] {
            let (greeting, farewell, exit_words) = self.manner(target);
            if [greeting, farewell, exit_words]
                .iter()
                .any(|v| v.chars().count() > 100 || v.chars().any(char::is_control))
            {
                return Err("欢迎语、告别语和退出词各限 100 字，不能换行");
            }
        }
        let mut prefixes = vec![s.prefix.as_str()];
        let mut wakes = Vec::new();
        for r in [&self.t3, &self.claw]
            .into_iter()
            .filter(|r| r.enabled && s.routing.is_none())
        {
            if r.prefix.trim().is_empty()
                || r.prefix.trim() != r.prefix
                || prefixes
                    .iter()
                    .any(|p| p.starts_with(&r.prefix) || r.prefix.starts_with(p))
            {
                return Err("已启用的指令前缀不能为空或互相包含");
            }
            prefixes.push(&r.prefix);
            if !r.wake.is_empty() {
                if wakes.contains(&r.wake) {
                    return Err("两个服务不能绑定同一唤醒词");
                }
                wakes.push(r.wake.clone());
            }
        }
        if self.t3.enabled {
            endpoint(&self.mcp_url, false)
                .map_err(|_| "请在「Agent 提供方」中填写有效的 T3 Code MCP 地址")?;
            if !self.mcp_url.trim_end_matches('/').ends_with("/mcp")
                || (!keys.contains_key("t3") && !refs.contains_key("t3"))
                || (self.thread_id.is_empty() && self.project_id.is_empty())
            {
                return Err("T3 需要 /mcp 地址、令牌以及项目或线程 ID");
            }
            if !matches!(
                self.runtime_mode.as_str(),
                "approval-required" | "auto-accept-edits" | "auto" | "full-access"
            ) {
                return Err("无效的 T3 权限模式");
            }
        }
        if self.claw.enabled {
            endpoint(&self.gateway, true)
                .map_err(|_| "请在「Agent 提供方」中填写有效的 OpenClaw 网关地址")?;
            if self.session_key.trim().is_empty() {
                return Err("请填写 OpenClaw 会话键");
            }
        }
        if self.history_turns > 20 {
            return Err("OpenAI 上下文保留轮数应为 0–20");
        }
        if self.openai_session_key.len() > 256
            || !self
                .openai_session_key
                .bytes()
                .all(|b| b.is_ascii_graphic())
        {
            return Err("会话标识最多 256 个字符，只能用英文字母、数字和符号，不能含空格");
        }
        // Hermes uses the ID in file names and rejects anything path-like.
        if self.openai_session_id.len() > 256
            || self.openai_session_id.contains("..")
            || !self
                .openai_session_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
        {
            return Err("对话 ID 最多 256 个字符，只能用英文字母、数字、-、_ 和 .，不能有连续的点");
        }
        if !(5..=1800).contains(&self.t3_timeout) {
            return Err("T3 Code 超时需在 5–1800 秒之间");
        }
        if !(5..=1800).contains(&self.claw_timeout) {
            return Err("OpenClaw 超时需在 5–1800 秒之间");
        }
        if !(0.5..=2.).contains(&self.speed) {
            return Err("语速超出范围");
        }
        check_speaker(&self.default_speaker)?;
        for (target, active) in [
            (Target::T3, self.t3.enabled),
            (Target::Claw, self.claw.enabled),
            (Target::Default, true),
            (Target::Script(0), true),
            (Target::Native, true),
        ] {
            let (_, speaker, speed) = self.overrides(target);
            check_speaker(speaker)?;
            if speed.is_some_and(|v| !(0.5..=2.).contains(&v)) {
                return Err("服务语速需在 0.5–2 之间");
            }
            if active {
                let mut effective = self.clone();
                let provider = effective.apply_playback(target);
                effective.validate_speech(provider, keys, refs)?;
            }
        }
        Ok(())
    }
    fn overrides(&self, target: Target) -> (Option<Speech>, &str, Option<f64>) {
        match target {
            Target::T3 => (self.t3.tts, &self.t3.speaker, self.t3.speed),
            Target::Claw => (self.claw.tts, &self.claw.speaker, self.claw.speed),
            Target::Default => (self.openai.tts, &self.openai.speaker, self.openai.speed),
            Target::Script(_) => (self.script.tts, &self.script.speaker, self.script.speed),
            Target::Native => (None, "", None),
        }
    }
    // Resolve overrides on a per-request copy, never the stored settings.
    pub fn apply_playback(&mut self, target: Target) -> Speech {
        let (selected, speaker, speed) = self.overrides(target);
        let provider = selected.unwrap_or(self.tts);
        let speaker = speaker.to_owned();
        if provider != Speech::Xiaoai {
            self.speed = speed.unwrap_or(self.speed);
            self.apply_speaker(provider, &speaker);
        }
        provider
    }
    pub fn apply_speaker(&mut self, provider: Speech, speaker: &str) {
        let id = if speaker.is_empty() && provider == self.tts {
            &self.default_speaker
        } else {
            speaker
        };
        if id.is_empty() {
            return;
        }
        match provider {
            Speech::Xiaoai => (),
            Speech::Openai => self.voice = id.into(),
            Speech::MlxAudio => {
                self.mlx_voice = id.into();
                self.voice_design = false
            }
            Speech::Doubao => {
                if self.speaker != id {
                    self.speaker = id.into();
                    self.resource_id = resource_for(id).into()
                }
            }
        }
    }
    pub fn validate_speech(&self, t: Speech, keys: &Keys, refs: &Keys) -> Result<()> {
        match t {
            Speech::Xiaoai => (),
            Speech::Openai => {
                endpoint(&self.speech_url, false)?;
                if self.voice.is_empty() || self.speech_model.is_empty() {
                    return Err("请填写 OpenAI 语音模型和音色");
                }
            }
            Speech::MlxAudio => {
                endpoint(&self.mlx_url, false)?;
                if self.mlx_model.is_empty() || self.voice_design && self.instruct.trim().is_empty()
                {
                    return Err("请填写 MLX 模型，声音设计模式还需要声音描述");
                }
            }
            Speech::Doubao => {
                if self.app_id.is_empty()
                    || (!keys.contains_key("doubao") && !refs.contains_key("doubao"))
                    || self.speaker.is_empty()
                    || self.resource_id.is_empty()
                {
                    return Err("请填写豆包应用、密钥、资源和音色");
                }
            }
        }
        Ok(())
    }
}
#[derive(Clone, Copy, PartialEq)]
pub enum Target {
    Native,
    Default,
    Script(usize),
    T3,
    Claw,
}
impl Config {
    pub fn key(&self, name: &str) -> &str {
        if let Some(target) = self.key_refs.get(name) {
            return self.variables.value(target).unwrap_or("");
        }
        if name == "openai" {
            return &self.api_key;
        }
        self.keys.get(name).map(String::as_str).unwrap_or("")
    }
    pub fn route<'a>(&self, text: &'a str, wake: Option<&str>) -> Option<(Target, &'a str)> {
        if let Some(routes) = &self.settings.routing {
            return routes.route(text, wake);
        }
        let s = &self.settings.services;
        if wake.is_none() {
            // Legacy agent commands correspond to the explicit forwarding rules.
            for (r, target) in [(&s.t3, Target::T3), (&s.claw, Target::Claw)] {
                if r.enabled && text.starts_with(&r.prefix) {
                    return super::voice::prompt(text, &r.prefix).map(|q| (target, q));
                }
            }
            return text
                .starts_with(&self.settings.prefix)
                .then_some((Target::Default, text));
        }
        let word = wake?;
        let target = if s.t3.enabled && s.t3.wake == word {
            Target::T3
        } else if s.claw.enabled && s.claw.wake == word {
            Target::Claw
        } else {
            Target::Default
        };
        Some((target, text))
    }
    pub async fn agent(&self, target: Target, text: &str) -> Result<String> {
        tokio::time::timeout(
            Duration::from_secs(match target {
                Target::T3 => self.settings.services.t3_timeout,
                Target::Claw => self.settings.services.claw_timeout,
                _ => unreachable!(),
            }),
            async {
                match target {
                    Target::T3 => super::t3::run(self, text).await,
                    Target::Claw => super::claw::run(self, text).await,
                    Target::Native | Target::Default | Target::Script(_) => unreachable!(),
                }
            },
        )
        .await
        .map_err(|_| "等待回复超时，请在服务端查看任务状态")?
    }
}
pub fn client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(8))
        .build()
        .map_err(|_| "无法初始化网络客户端")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_speakers_and_speed() {
        let mut s = Services {
            tts: Speech::Doubao,
            default_speaker: "zh_female_vv_uranus_bigtts".into(),
            speed: 1.25,
            ..Default::default()
        };
        s.t3.speaker = "S_custom".into();
        s.claw.tts = Some(Speech::Doubao);
        s.claw.speaker = "private_voice".into();
        s.claw.speed = Some(0.8);
        s.script.tts = Some(Speech::Openai);
        for (target, id, resource, speed) in [
            (
                Target::Default,
                "zh_female_vv_uranus_bigtts",
                "seed-tts-2.0",
                1.25,
            ),
            (Target::T3, "S_custom", "seed-icl-2.0", 1.25),
            (Target::Claw, "private_voice", "seed-tts-1.0", 0.8),
        ] {
            let mut config = s.clone();
            assert!(config.apply_playback(target) == Speech::Doubao);
            assert_eq!(config.speaker, id);
            assert_eq!(config.resource_id, resource);
            assert_eq!(config.speed, speed);
        }
        assert!(s.apply_playback(Target::Script(4)) == Speech::Openai);
        assert_eq!(s.voice, "alloy");
        assert_eq!(s.speed, 1.25);
    }

    #[test]
    fn migrate_shared_timeout_once() {
        let mut s: Services = serde_json::from_str(r#"{"agent_timeout":123}"#).unwrap();
        s.migrate_timeout();
        assert_eq!((s.t3_timeout, s.claw_timeout), (123, 123));
        s.claw_timeout = 48;
        s.migrate_timeout();
        assert_eq!((s.t3_timeout, s.claw_timeout), (123, 48));
        assert!(serde_json::to_value(s)
            .unwrap()
            .get("agent_timeout")
            .is_none());
    }

    #[test]
    fn old_explicit_native_and_mlx_design() {
        let mut s: Services = serde_json::from_str(
            r#"{"tts":"mlx_audio","t3":{"tts":"xiaoai"},"voice_design":true}"#,
        )
        .unwrap();
        assert!(s.apply_playback(Target::T3) == Speech::Xiaoai);
        assert!(s.apply_playback(Target::Default) == Speech::MlxAudio);
        assert!(s.voice_design);
        s.script.speaker = "custom".into();
        assert!(s.apply_playback(Target::Script(0)) == Speech::MlxAudio);
        assert!(!s.voice_design);
        assert_eq!(s.mlx_voice, "custom");
    }

    #[test]
    fn local_urls_only_for_plaintext() {
        assert!(endpoint("http://192.168.1.10:8000/v1", false).is_ok());
        assert!(endpoint("ws://192.168.1.20:1234", true).is_ok());
        assert!(endpoint("ws://public.example", true).is_err());
        assert!(endpoint("https://a:b@public.example", false).is_err());
        assert!(endpoint("http://8.8.8.8/mcp", false).is_err());
    }
    #[test]
    fn routing() {
        let mut c:Config=serde_json::from_value(serde_json::json!({"revision":0,"api_key":"","settings":{"enabled":true,"prefix":"问小白","base_url":"https://example.org","model":"test","timeout_secs":10}})).unwrap();
        c.settings.services.t3.enabled = true;
        c.settings.services.claw.enabled = true;
        assert!(matches!(
            c.route("让龙虾，测试", None),
            Some((Target::Claw, "测试"))
        ));
        assert!(matches!(
            c.route("测试", Some("小白小白")),
            Some((Target::T3, "测试"))
        ));
        assert!(matches!(
            c.route("测试", Some("龙虾龙虾")),
            Some((Target::Claw, "测试"))
        ));
        assert!(matches!(
            c.route("问小白，测试", None),
            Some((Target::Default, "问小白，测试"))
        ));
        assert!(matches!(
            c.route("让龙虾，测试", Some("小白小白")),
            Some((Target::T3, "让龙虾，测试"))
        ));
        assert!(c.route("测试", None).is_none());
    }
}
