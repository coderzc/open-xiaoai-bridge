use crate::{check_host, status, storage, Config, Error, Shared};
use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
};
use ring::digest::{digest, SHA256};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{io, sync::Arc};

pub const FILE: &str = "openai-history.json";

#[derive(Default, Serialize, Deserialize)]
pub struct History {
    scope: Vec<u8>,
    turns: Vec<(String, String)>,
}

impl History {
    pub fn messages(&self) -> Vec<Value> {
        self.turns
            .iter()
            .flat_map(|(q, a)| {
                [
                    json!({"role":"user","content":q}),
                    json!({"role":"assistant","content":a}),
                ]
            })
            .collect()
    }
}

impl Config {
    fn history_scope(&self) -> Vec<u8> {
        let s = &self.settings;
        let scope = json!([s.base_url, s.model, self.key_refs.get("openai")]);
        digest(&SHA256, scope.to_string().as_bytes())
            .as_ref()
            .to_vec()
    }

    pub async fn load_history(&mut self) -> io::Result<()> {
        let Some(bytes) = storage::load(FILE).await? else {
            return Ok(());
        };
        let saved = serde_json::from_slice::<History>(&bytes);
        match saved {
            Ok(h) if h.scope == self.history_scope() && !h.turns.is_empty() => {
                self.history = Arc::new(h);
                self.trim_history(self.settings.services.history_turns)
                    .await
            }
            _ => self.replace_history(Vec::new()).await,
        }
    }

    async fn replace_history(&mut self, turns: Vec<(String, String)>) -> io::Result<()> {
        let history = Arc::new(History {
            scope: self.history_scope(),
            turns,
        });
        if history.turns.is_empty() {
            match tokio::fs::remove_file(FILE).await {
                Err(e) if e.kind() == io::ErrorKind::NotFound => (),
                result => {
                    result?;
                    tokio::fs::File::open(".").await?.sync_all().await?;
                }
            }
        } else {
            storage::save(FILE, &serde_json::to_vec(&*history)?).await?;
        }
        self.history = history;
        Ok(())
    }

    async fn trim_history(&mut self, count: u8) -> io::Result<()> {
        let turns = &self.history.turns;
        if turns.len() > count as usize {
            self.replace_history(turns[turns.len() - count as usize..].to_vec())
                .await?;
        }
        Ok(())
    }

    pub async fn reconcile_history(&mut self, next: &mut Config) -> io::Result<()> {
        if self.history_scope() != next.history_scope() || self.key("openai") != next.key("openai")
        {
            self.replace_history(Vec::new()).await?;
        } else {
            self.trim_history(next.settings.services.history_turns)
                .await?;
        }
        next.history = self.history.clone();
        Ok(())
    }
}

// Finish atomic writes even if playback is interrupted. A clear invalidates in-flight replies.
pub async fn remember(
    state: Shared,
    previous: Arc<History>,
    revision: u64,
    question: String,
    reply: String,
) {
    let _ = tokio::spawn(async move {
        let mut c = state.lock().await;
        if revision != c.revision || !Arc::ptr_eq(&previous, &c.history) {
            return;
        }
        let limit = c.settings.services.history_turns as usize;
        if limit == 0 {
            return;
        }
        let mut turns = previous.turns.clone();
        turns.push((question, reply));
        turns.drain(..turns.len().saturating_sub(limit));
        if c.replace_history(turns).await.is_err() {
            status::failure("OpenAI 对话历史保存失败");
        }
    })
    .await;
}

pub async fn clear(State(state): State<Shared>, h: HeaderMap) -> Result<StatusCode, Error> {
    check_host(&h)?;
    let error = (StatusCode::INTERNAL_SERVER_ERROR, "清空对话历史失败");
    tokio::spawn(async move { state.lock().await.replace_history(Vec::new()).await })
        .await
        .map_err(|_| error)?
        .map_err(|_| error)?;
    Ok(StatusCode::NO_CONTENT)
}
