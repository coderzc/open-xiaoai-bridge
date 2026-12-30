use super::{check_host, invalid, script::Script, services::Target, Error, Settings, Shared};
use axum::{extract::State, http::HeaderMap, Json};
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::OnceLock;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Routing {
    pub rules: Vec<Rule>,
    #[serde(default)]
    pub native_continuous: bool,
    #[serde(default)]
    pub scripts: Vec<Named>,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Named {
    #[serde(default)]
    pub id: String,
    pub name: String,
    pub script: Script,
    #[serde(default = "default_error_reply")]
    pub error_reply: String,
    // Read the old option without honoring or re-serializing it.
    #[serde(default, rename = "fallback", skip_serializing)]
    _legacy_fallback: bool,
}
pub const SCRIPT_ERROR: &str = "脚本执行失败，请检查设置。";
fn default_error_reply() -> String {
    SCRIPT_ERROR.into()
}
#[derive(Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Trigger {
    Wake,
    Once,
    Prefix,
    Contains,
    Exact,
    Regex,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rule {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub disabled: bool,
    trigger: Trigger,
    keyword: String,
    pub target: String,
    #[serde(default)]
    continuous: bool,
    #[serde(skip)]
    compiled: OnceLock<Result<Regex, &'static str>>,
}

impl Rule {
    fn pattern(&self) -> Result<&Regex, &'static str> {
        self.compiled
            .get_or_init(|| {
                RegexBuilder::new(&self.keyword)
                    .size_limit(128 * 1024)
                    .nest_limit(32)
                    .build()
                    .map_err(|err| match err {
                        regex::Error::CompiledTooBig(_) => {
                            "正则表达式过于复杂，请缩小重复次数或简化字符范围"
                        }
                        _ => "正则表达式无效，请检查括号、转义和重复符号。不支持前后查找和反向引用",
                    })
            })
            .as_ref()
            .map_err(|reason| *reason)
    }

    pub fn name(&self) -> &str {
        if self.trigger == Trigger::Wake {
            self.keyword.split('=').next().unwrap_or("")
        } else {
            &self.keyword
        }
    }
}
impl Routing {
    fn normalize(&mut self) {
        for rule in &mut self.rules {
            if rule.target.starts_with("script:") {
                rule.continuous = false;
            }
        }
    }
    fn target(&self, r: &Rule) -> Option<Target> {
        match r.target.as_str() {
            "xiaoai" => Some(Target::Native),
            "openai" => Some(Target::Default),
            "t3" => Some(Target::T3),
            "claw" => Some(Target::Claw),
            other => {
                let name = other.strip_prefix("script:")?;
                self.scripts
                    .iter()
                    .position(|s| s.name == name)
                    .map(Target::Script)
            }
        }
    }
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.scripts.len() > 16 || self.rules.len() > 48 {
            return Err("最多配置 16 个脚本和 48 条规则");
        }
        for (i, s) in self.scripts.iter().enumerate() {
            if !s.id.is_empty()
                && (s.id.len() > 128
                    || !s
                        .id
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
                    || self.scripts[..i].iter().any(|x| x.id == s.id))
            {
                return Err("脚本 ID 无效或重复");
            }
            if s.name.trim().is_empty()
                || s.name.trim() != s.name
                || s.name.chars().count() > 32
                || self.scripts[..i].iter().any(|x| x.name == s.name)
            {
                return Err("脚本名须为 1–32 个字符，不能重复或带首尾空格");
            }
            if s.error_reply.chars().count() > 100 || s.error_reply.chars().any(char::is_control) {
                return Err("脚本报错提示最多 100 个字符，不能包含控制字符");
            }
            if !s.script.enabled {
                return Err("请启用规则中的脚本");
            }
        }
        for (i, r) in self.rules.iter().enumerate() {
            self.validate_rule(i, r)?;
        }
        Ok(())
    }
    pub fn validate_rule(&self, i: usize, r: &Rule) -> Result<(), &'static str> {
        if r.keyword.trim().is_empty()
            || r.keyword.trim() != r.keyword
            || r.keyword.chars().any(char::is_control)
        {
            return Err("请填写匹配内容，不能带首尾空格或控制字符");
        }
        if r.trigger == Trigger::Regex {
            if r.keyword.chars().count() > 256 {
                return Err("正则表达式最多 256 个字符");
            }
            r.pattern()?;
        } else if r.keyword.chars().count() > 64 {
            return Err("规则关键词最多 64 个字符");
        }
        if !r.disabled
            && self.rules[..i]
                .iter()
                .any(|p| !p.disabled && p.trigger == r.trigger && p.name() == r.name())
        {
            return Err("同一种匹配方式下不能重复使用相同的词");
        }
        if r.trigger == Trigger::Once && r.target == "xiaoai" {
            return Err("原生小爱直接处理原话，请使用关键词规则");
        }
        if r.trigger == Trigger::Once {
            if r.target.starts_with("script:") {
                return Err("指令转问请选择对话服务，执行脚本请使用关键词规则");
            }
            if self.rules.iter().any(|p| {
                !p.disabled && !r.disabled && p.trigger == Trigger::Prefix && p.keyword == r.keyword
            }) {
                return Err("指令转问与开头匹配不能使用相同的指令");
            }
        }
        self.target(r).ok_or("规则引用了不存在的服务或脚本")?;
        Ok(())
    }
    fn find<'a>(&self, text: &'a str, wake: Option<&str>) -> Option<(&Rule, &'a str)> {
        if text.is_empty() {
            return None;
        }
        // Explicit one-shot requests take precedence over general keyword rules.
        if wake.is_none() {
            if let Some(rule) = self
                .rules
                .iter()
                .filter(|r| !r.disabled && r.trigger == Trigger::Once && text.starts_with(r.name()))
                .max_by_key(|r| r.name().len())
            {
                return super::voice::prompt(text, rule.name()).map(|q| (rule, q));
            }
        }
        self.rules.iter().filter(|r| !r.disabled).find_map(|r| {
            let word = r.name();
            let question = match (&r.trigger, wake) {
                (Trigger::Wake, Some(w)) if w == word => text,
                (Trigger::Prefix, None) if text.starts_with(word) => text,
                (Trigger::Contains, None) if text.contains(word) => text,
                (Trigger::Exact, None) if text == word => text,
                (Trigger::Regex, None) if r.pattern().is_ok_and(|re| re.is_match(text)) => text,
                _ => return None,
            };
            Some((r, question))
        })
    }
    pub fn record_hit(&self, text: &str, wake: Option<&str>) {
        if let Some((r, _)) = self.find(text, wake) {
            super::status::hit(r)
        }
    }
    pub fn continuous(&self, text: &str, wake: Option<&str>) -> bool {
        self.find(text, wake)
            .is_some_and(|(r, _)| r.continuous && !r.target.starts_with("script:"))
    }
    pub fn route<'a>(&self, text: &'a str, wake: Option<&str>) -> Option<(Target, &'a str)> {
        let (r, q) = self.find(text, wake)?;
        let target = self.target(r)?;
        Some((target, if target == Target::Native { text } else { q }))
    }
}

impl Settings {
    pub fn sync_routes(&mut self) {
        if let Some(routes) = &mut self.routing {
            routes.normalize();
            for item in &mut routes.scripts {
                if item.id.is_empty() {
                    item.id = uuid::Uuid::new_v4().to_string()
                }
            }
            self.kws.words = routes
                .rules
                .iter()
                .filter(|r| !r.disabled && r.trigger == Trigger::Wake)
                .map(|r| r.keyword.clone())
                .collect();
            self.services.t3.enabled = routes.rules.iter().any(|r| !r.disabled && r.target == "t3");
            self.services.claw.enabled = routes
                .rules
                .iter()
                .any(|r| !r.disabled && r.target == "claw");
        }
    }
}
#[derive(Deserialize)]
pub struct Preview {
    routing: Routing,
    #[serde(default)]
    names: Vec<String>,
    text: String,
    wake: Option<String>,
    follow_up: Option<String>,
}
pub async fn preview(
    State(state): State<Shared>,
    h: HeaderMap,
    Json(mut p): Json<Preview>,
) -> Result<Json<Value>, Error> {
    check_host(&h)?;
    if let Some(t) = p.follow_up.filter(|_| p.wake.is_none()) {
        if !matches!(t.as_str(), "xiaoai" | "openai" | "t3" | "claw") {
            return Err(invalid("请选择对话服务"));
        }
        let target = match t.as_str() {
            "openai" => Target::Default,
            "t3" => Target::T3,
            "claw" => Target::Claw,
            _ => Target::Native,
        };
        let c = state.lock().await;
        let exit = super::voice::exit_phrase(p.text.trim(), c.settings.services.manner(target).2);
        return Ok(Json(json!({"hit":null,"follow_up":t,"exit":exit})));
    }
    if !p.names.is_empty() {
        if !p.routing.scripts.is_empty() {
            return Err(invalid("请仅提供脚本名"));
        }
        p.routing.scripts = p
            .names
            .into_iter()
            .map(|name| Named {
                id: String::new(),
                name,
                script: {
                    let mut s = Script::default();
                    s.enabled = true;
                    s
                },
                error_reply: String::new(),
                _legacy_fallback: false,
            })
            .collect();
    }
    p.routing.normalize();
    p.routing.validate().map_err(invalid)?;
    let hit = p
        .routing
        .find(p.text.trim(), p.wake.as_deref())
        .map(|(r, q)| json!({"rule":r,"text":if r.target=="xiaoai"{p.text.trim()}else{q}}));
    Ok(Json(json!({"hit":hit})))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn once_forwards_only_the_question() {
        let r: Routing = serde_json::from_value(json!({"scripts":[],"rules":[
            {"trigger":"contains","keyword":"温度","target":"openai"},
            {"trigger":"once","keyword":"让龙","target":"t3"},
            {"trigger":"once","keyword":"让龙虾","target":"claw"}
        ]}))
        .unwrap();
        r.validate().unwrap();
        assert!(matches!(
            r.route("让龙虾，查温度", None),
            Some((Target::Claw, "查温度"))
        ));
        assert!(r.route("让龙虾，", None).is_none());
        assert!(r.route("继续说", None).is_none());
        assert!(r.route("让龙虾查温度", Some("小白小白")).is_none());
    }
    #[test]
    fn regex_matches_without_rewriting() {
        let rules = |pattern: &str| {
            serde_json::from_value::<Routing>(json!({"scripts":[],"rules":[
                {"trigger":"regex","keyword":pattern,"target":"t3","continuous":true},
                {"trigger":"once","keyword":"让龙虾","target":"claw"},
                {"trigger":"contains","keyword":"温度","target":"openai"}
            ]}))
            .unwrap()
        };
        let r = rules(r"(客厅|卧室)温度");
        r.validate().unwrap();
        assert!(matches!(
            r.route("查客厅温度吧", None),
            Some((Target::T3, "查客厅温度吧"))
        ));
        assert!(r.continuous("查客厅温度吧", None));
        assert!(matches!(
            r.route("让龙虾，查卧室温度", None),
            Some((Target::Claw, "查卧室温度"))
        ));
        assert!(matches!(
            r.route("厨房温度", None),
            Some((Target::Default, "厨房温度"))
        ));
        assert!(r.route("客厅温度", Some("小白")).is_none());
        assert!(rules(r"^第\d+集$").route("第12集", None).is_some());
        assert!(rules("^开灯$").route("请开灯", None).is_none());
        for bad in ["(", "(?=abc)", "a{1000000}", &"a".repeat(257)] {
            assert!(rules(bad).validate().is_err());
        }
    }

    #[test]
    fn ordered_and_scoped() {
        let mut routes:Routing=serde_json::from_value(json!({"scripts":[{"name":"室温","script":{"enabled":true,"source":"return text","origin":""}}],"rules":[
        {"trigger":"wake","keyword":"龙虾龙虾=龙瞎龙瞎","target":"claw"},
        {"trigger":"exact","keyword":"问温度","target":"t3"},
        {"trigger":"contains","keyword":"温度","target":"script:室温"},
        {"trigger":"prefix","keyword":"问","target":"openai"}]})).unwrap();
        routes.validate().unwrap();
        assert!(matches!(
            routes.route("问温度", Some("龙虾龙虾")),
            Some((Target::Claw, "问温度"))
        ));
        assert!(matches!(
            routes.route("问温度", None),
            Some((Target::T3, "问温度"))
        ));
        assert!(matches!(
            routes.route("问客厅温度", None),
            Some((Target::Script(0), "问客厅温度"))
        ));
        assert!(matches!(
            routes.route("问，时间", None),
            Some((Target::Default, "问，时间"))
        ));
        assert!(matches!(
            routes.route("问", None),
            Some((Target::Default, "问"))
        ));
        assert!(routes.route("时间", None).is_none());
        routes.rules.swap(2, 3);
        assert!(matches!(
            routes.route("问客厅温度", None),
            Some((Target::Default, "问客厅温度"))
        ));
        routes.scripts.clear();
        assert!(routes.validate().is_err());
    }
}
