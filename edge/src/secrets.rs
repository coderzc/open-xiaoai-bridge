use crate::Config;
use reqwest::{RequestBuilder, Url};
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Header {
    Bearer,
    ApiKey,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Secret {
    pub name: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    header: Option<Header>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    value: Option<String>,
    #[serde(default)]
    configured: bool,
}

type Result<T> = std::result::Result<T, &'static str>;

impl Secret {
    pub fn new(name: String, value: String) -> Self {
        Self {
            name,
            url: String::new(),
            header: None,
            value: Some(value),
            configured: true,
        }
    }
    pub fn direct(&self) -> Option<(&str, &str)> {
        if self.header.is_some() || !self.url.is_empty() {
            return None;
        }
        Some((&self.name, self.value.as_deref()?))
    }

    fn endpoint(&self) -> Result<Url> {
        let url = Url::parse(&self.url).map_err(|_| "请填写密钥绑定的完整接口地址")?;
        let local = matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
        if !(url.scheme() == "https" || (url.scheme() == "http" && local))
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err("密钥仅绑定 HTTPS 接口，不含账号、查询或片段。回环调试可用 HTTP");
        }
        Ok(url)
    }
    pub fn echoed(&self, raw: &str) -> bool {
        self.value.as_ref().is_some_and(|v| raw.contains(v))
    }
    pub fn attach(&self, req: RequestBuilder) -> Option<RequestBuilder> {
        let value = self.value.as_ref()?;
        Some(match self.header.as_ref()? {
            Header::Bearer => req.bearer_auth(value),
            Header::ApiKey => req.header("X-API-Key", value),
        })
    }
}

pub fn resolve<'a>(items: &'a [Secret], name: &str, url: &Url) -> Result<Option<&'a Secret>> {
    if name.is_empty() {
        return Ok(None);
    }
    let s = items
        .iter()
        .find(|s| s.name == name)
        .ok_or("未找到当前脚本的密钥")?;
    let mut endpoint = url.clone();
    endpoint.set_query(None);
    endpoint.set_fragment(None);
    if s.header.is_none() {
        return Err("请通过 secrets 读取脚本密钥，并显式设置请求头");
    }
    if s.endpoint()? != endpoint {
        return Err("请求地址与密钥绑定的接口不一致");
    }
    if s.value.is_none() {
        return Err("密钥未加载，请重新填写");
    }
    Ok(Some(s))
}

pub fn validate(items: &[Secret]) -> Result<()> {
    if items.len() > 8 {
        return Err("最多可用 8 个密钥");
    }
    for (i, s) in items.iter().enumerate() {
        if s.name.is_empty()
            || s.name.len() > 64
            || !s
                .name
                .bytes()
                .enumerate()
                .all(|(i, c)| c.is_ascii_alphabetic() || c == b'_' || (i > 0 && c.is_ascii_digit()))
            || items[..i].iter().any(|old| old.name == s.name)
        {
            return Err("密钥名称需唯一，以字母或下划线开头，最多 64 个英文、数字或下划线");
        }
        if s.header.is_some() {
            s.endpoint()?;
        } else if !s.url.is_empty() {
            return Err("旧版接口密钥缺少认证方式");
        }
        if s.value.as_ref().is_some_and(|v| {
            v.is_empty()
                || v.len() > 4096
                || (s.header.is_some() && !v.bytes().all(|b| b.is_ascii_graphic()))
        }) {
            return Err("密钥需为 1–4096 字节，旧版接口密钥仅支持无空格的可见 ASCII 字符");
        }
    }
    Ok(())
}

pub fn merge(items: &mut [Secret], old: &[Secret]) -> Result<()> {
    validate(items)?;
    for s in items {
        if s.value.is_none() {
            let prev = old
                .iter()
                .find(|p| p.name == s.name && p.url == s.url && p.header == s.header)
                .ok_or("新增密钥或更改脚本名、密钥名、接口或认证方式后，请重新填写密钥")?;
            s.value.clone_from(&prev.value);
        }
        s.configured = s.value.is_some();
    }
    Ok(())
}

impl Config {
    pub fn saved_secrets(&self, name: &str) -> &[Secret] {
        self.settings
            .routing
            .as_ref()
            .and_then(|r| r.scripts.iter().find(|s| s.name == name))
            .map_or(&[], |s| s.script.secrets.as_slice())
    }
    pub fn redact(&mut self) {
        let scripts = self
            .settings
            .routing
            .iter_mut()
            .flat_map(|r| r.scripts.iter_mut().map(|s| &mut s.script));
        for script in scripts.chain(std::iter::once(&mut self.settings.script)) {
            for s in &mut script.secrets {
                s.configured = s.value.take().is_some();
            }
        }
    }
}
