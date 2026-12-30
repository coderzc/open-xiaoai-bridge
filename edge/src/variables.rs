use crate::{check_host, invalid, script::Script, secrets::Secret, Config, Error, Shared};
use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    Json,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Variables {
    revision: u64,
    env: BTreeMap<String, String>,
    secrets: Vec<Secret>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Change {
    revision: u64,
    name: String,
    secret: bool,
    #[serde(default)]
    delete: bool,
    value: Option<String>,
}

impl Variables {
    pub fn value(&self, name: &str) -> Option<&str> {
        self.secrets
            .iter()
            .find(|s| s.name == name)?
            .direct()
            .map(|(_, value)| value)
    }
    fn view(&self) -> Json<Value> {
        let names: Vec<_> = self.secrets.iter().map(|s| &s.name).collect();
        Json(json!({"revision":self.revision,"env":self.env,"secrets":names}))
    }
    pub fn apply(&self, mut script: Script) -> Script {
        for (k, v) in &self.env {
            script.env.entry(k.clone()).or_insert_with(|| v.clone());
        }
        for s in &self.secrets {
            if !script.secrets.iter().any(|item| item.name == s.name) {
                script.secrets.push(s.clone());
            }
        }
        script
    }
    fn change(&mut self, c: Change) -> Result<(), Error> {
        if c.revision != self.revision {
            return Err((
                StatusCode::CONFLICT,
                "变量已更新，请关闭弹窗并重新打开变量页面",
            ));
        }
        if c.delete == c.value.is_some() {
            return Err(invalid("请提供变量值或明确指定删除"));
        }
        if c.secret {
            self.secrets.retain(|s| s.name != c.name);
            if let Some(value) = c.value {
                self.secrets.push(Secret::new(c.name, value));
            }
        } else if let Some(value) = c.value {
            self.env.insert(c.name, value);
        } else {
            self.env.remove(&c.name);
        }
        self.revision += 1;
        Ok(())
    }
}

impl Config {
    fn references(&self) -> BTreeMap<String, Vec<&str>> {
        static ACCESS: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
            regex::Regex::new(
                r#"\b(env|secrets)\s*(?:\?\s*\.\s*)?(?:\.\s*|\[\s*["'])([a-zA-Z_][a-zA-Z_0-9]*)\b"#,
            )
            .unwrap()
        });
        let mut refs: BTreeMap<String, Vec<&str>> = BTreeMap::new();
        if let Some(r) = &self.settings.routing {
            for item in &r.scripts {
                let script = &item.script;
                for m in ACCESS.captures_iter(&script.source) {
                    let (kind, name) = (&m[1], &m[2]);
                    if (kind == "env" && script.env.contains_key(name))
                        || (kind == "secrets" && script.secrets.iter().any(|s| s.name == name))
                    {
                        continue;
                    }
                    let users = refs.entry(format!("{kind}.{name}")).or_default();
                    if users.last() != Some(&item.name.as_str()) {
                        users.push(&item.name)
                    }
                }
            }
        }
        refs
    }
    fn variable_view(&self) -> Json<Value> {
        let Json(mut data) = self.variables.view();
        data["references"] = json!(self.references());
        data["services"] = json!(self.key_refs);
        Json(data)
    }

    pub fn validate_variables(&self) -> Result<(), Error> {
        for target in self.key_refs.values() {
            // A deleted secret leaves its reference behind, so the service
            // stays configured and shows what needs to be chosen again.
            let value = self.variables.value(target).unwrap_or_default();
            if !value.bytes().all(|b| b.is_ascii_graphic()) {
                return Err(invalid("服务令牌不能包含空格或不可见字符，请检查所选密钥"));
            }
        }
        self.variables
            .apply(Script::default())
            .origin()
            .map_err(invalid)?;
        if let Some(r) = &self.settings.routing {
            for item in &r.scripts {
                self.variables
                    .apply(item.script.clone())
                    .origin()
                    .map_err(invalid)?;
            }
        } else {
            self.variables
                .apply(self.settings.script.clone())
                .origin()
                .map_err(invalid)?;
        }
        Ok(())
    }
    pub fn migrate_variables(&mut self) {
        let mut scripts: Vec<&mut Script> = match &mut self.settings.routing {
            Some(r) => r.scripts.iter_mut().map(|s| &mut s.script).collect(),
            None => vec![&mut self.settings.script],
        };
        // Leave ambiguous or endpoint-bound entries local to their original scripts.
        for script in &mut scripts {
            if !script.origin.is_empty() {
                script
                    .env
                    .entry("BASE_URL".into())
                    .or_insert_with(|| std::mem::take(&mut script.origin));
            }
        }
        let mut globals = Variables::default();
        for script in &scripts {
            for (k, v) in &script.env {
                if scripts.iter().all(|s| s.env.get(k).is_none_or(|x| x == v)) {
                    globals.env.insert(k.clone(), v.clone());
                }
            }
            for key in &script.secrets {
                if key.direct().is_some()
                    && !globals.secrets.iter().any(|s| s.name == key.name)
                    && scripts
                        .iter()
                        .flat_map(|s| &s.secrets)
                        .all(|s| s.name != key.name || s.direct() == key.direct())
                {
                    globals.secrets.push(key.clone());
                }
            }
        }
        if scripts
            .iter()
            .any(|s| globals.apply((**s).clone()).origin().is_err())
        {
            return;
        }
        for script in scripts {
            script.env.retain(|k, _| !globals.env.contains_key(k));
            script
                .secrets
                .retain(|key| !globals.secrets.iter().any(|s| s.name == key.name));
        }
        self.variables = globals;
    }
}

pub async fn read(State(state): State<Shared>, h: HeaderMap) -> Result<Json<Value>, Error> {
    check_host(&h)?;
    Ok(state.lock().await.variable_view())
}

pub async fn write(
    State(state): State<Shared>,
    h: HeaderMap,
    Json(change): Json<Change>,
) -> Result<Json<Value>, Error> {
    check_host(&h)?;
    tokio::spawn(async move {
        let mut current = state.lock().await;
        let mut next = current.clone();
        next.variables.change(change)?;
        next.validate_variables()?;
        current
            .reconcile_history(&mut next)
            .await
            .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "更新对话历史失败"))?;
        next.persist().await.map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "变量写入失败，请检查目录权限和空间",
            )
        })?;
        *current = next;
        Ok(current.variable_view())
    })
    .await
    .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "保存任务失败"))?
}
