use reqwest::Client;
use serde_json::{json, Value};
use std::time::Duration;
use tokio::io::AsyncBufReadExt;
use tokio::sync::mpsc;
use tokio::sync::oneshot;
use tokio_stream::StreamExt;

const DEFAULT_URL: &str = "https://openspeech.bytedance.com/api/v3/tts/unidirectional";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);

/// Doubao TTS client
pub struct DoubaoStreamClient {
    app_id: String,
    access_key: String,
    resource_id: String,
    speaker: String,
    v3: Option<(String, String)>,
}

impl DoubaoStreamClient {
    pub fn new(app_id: String, access_key: String, resource_id: String, speaker: String, v3: Option<(String, String)>) -> Self {
        Self {
            app_id,
            access_key,
            resource_id,
            speaker,
            v3,
        }
    }

    fn request(&self, client: &Client, payload: Value) -> Result<reqwest::RequestBuilder, String> {
        if let Some((key, _)) = &self.v3 {
            if matches!(self.speaker.as_str(), "" | "." | "..") {
                return Err("Invalid Doubao voice ID".into());
            }
            let mut url = reqwest::Url::parse("https://voice.cn-beijing.volces.com/api/v3/text-to-speech")
                .map_err(|e| e.to_string())?;
            url.path_segments_mut().map_err(|_| "Invalid TTS URL")?
                .push(&self.speaker).push("streaming");
            return Ok(client.post(url).header("X-Api-Key", key).json(&payload));
        }
        Ok(client.post(DEFAULT_URL)
            .header("X-Api-App-Id", &self.app_id)
            .header("X-Api-Access-Key", &self.access_key)
            .header("X-Api-Resource-Id", &self.resource_id)
            .header("Connection", "keep-alive")
            .json(&payload))
    }

    fn build_payload(
        &self,
        text: &str,
        format: &str,
        sample_rate: u32,
        speed: f32,
        context_texts: Option<Vec<String>>,
        emotion: Option<String>,
    ) -> Result<Value, String> {
        if let Some((_, options)) = &self.v3 {
            let mut payload: Value = serde_json::from_str(options).map_err(|e| e.to_string())?;
            let params = payload.as_object_mut().ok_or("Invalid v3_options")?;
            params.insert("text".into(), json!(text));
            params.insert("model_id".into(), json!("doubao-seed-tts-3.0"));
            params.insert("output_format".into(), json!({"format": format, "sample_rate": sample_rate}));
            let settings = params.entry("voice_settings").or_insert_with(|| json!({}))
                .as_object_mut().ok_or("Invalid voice_settings")?;
            settings.entry("speed").or_insert(json!(speed));
            return Ok(payload);
        }
        let additions = json!({
            "explicit_language": "zh",
            "disable_markdown_filter": true,
        });

        let mut audio_params = json!({
            "format": format,
            "sample_rate": sample_rate,
            "enable_timestamp": false,
            "speed": speed,
        });

        if let Some(ref emo) = emotion {
            audio_params["emotion"] = json!(emo);
        }

        let mut req_params = json!({
            "text": text,
            "speaker": self.speaker,
            "audio_params": audio_params,
            "additions": additions.to_string(),
        });

        if self.resource_id == "seed-tts-2.0" {
            if let Some(ref ctx) = context_texts {
                if !ctx.is_empty() {
                    req_params["context_texts"] = json!(ctx);
                }
            }
        }

        if self.resource_id == "seed-tts-1.0" {
            req_params["model"] = json!("seed-tts-1.1");
        }

        Ok(json!({
            "user": { "uid": "open-xiaoai-bridge" },
            "req_params": req_params,
        }))
    }

    /// Parse one JSON line from the API response.
    /// Returns Some(audio_bytes) for data, None for final marker.
    fn parse_line(&self, line: &str) -> Result<Option<Vec<u8>>, String> {
        let data: Value =
            serde_json::from_str(line).map_err(|e| format!("JSON parse error: {}", e))?;

        if self.v3.is_some() {
            return match data["event"].as_str() {
                Some("ready" | "alignment") => Ok(Some(Vec::new())),
                Some("audio") => {
                    let chunk = data["audio"].as_str().ok_or("Missing TTS audio")?;
                    base64::Engine::decode(&base64::engine::general_purpose::STANDARD, chunk)
                        .map(Some).map_err(|e| format!("TTS audio decode error: {e}"))
                }
                Some("final") => Ok(None),
                Some("error") => Err(format!("Doubao TTS 3.0: {}", data["error"])),
                event => Err(format!("Unexpected Doubao TTS event: {event:?}")),
            };
        }

        let code = data.get("code").and_then(|v| v.as_i64()).unwrap_or(0);

        if code == 0 {
            if let Some(b64_data) = data.get("data").and_then(|v| v.as_str()) {
                if !b64_data.is_empty() {
                    let audio_bytes = base64::Engine::decode(
                        &base64::engine::general_purpose::STANDARD,
                        b64_data,
                    )
                    .map_err(|e| format!("Base64 decode error: {}", e))?;
                    return Ok(Some(audio_bytes));
                }
            }
            Ok(Some(Vec::new()))
        } else if code == 20000000 {
            Ok(None)
        } else {
            let msg = data
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            Err(format!("API error code {}: {}", code, msg))
        }
    }

    /// Stream audio chunks via channel (for streaming playback).
    pub async fn stream_audio(
        &self,
        text: &str,
        format: &str,
        sample_rate: u32,
        speed: f32,
        context_texts: Option<Vec<String>>,
        emotion: Option<String>,
        tx: mpsc::Sender<Vec<u8>>,
    ) -> Result<(), String> {
        self.stream_audio_with_ready(
            text,
            format,
            sample_rate,
            speed,
            context_texts,
            emotion,
            tx,
            None,
        )
        .await
    }

    /// Stream audio chunks via channel and notify when the request is accepted.
    pub async fn stream_audio_with_ready(
        &self,
        text: &str,
        format: &str,
        sample_rate: u32,
        speed: f32,
        context_texts: Option<Vec<String>>,
        emotion: Option<String>,
        tx: mpsc::Sender<Vec<u8>>,
        ready_tx: Option<oneshot::Sender<Result<(), String>>>,
    ) -> Result<(), String> {
        crate::pylog!(
            "[TTS] Sending stream request to Doubao: format={}, resource_id={}, speaker={}, text_len={}",
            format,
            self.resource_id,
            self.speaker,
            text.chars().count()
        );

        let client = Client::builder()
            .timeout(REQUEST_TIMEOUT)
            .build()
            .map_err(|e| format!("Client build error: {}", e))?;

        let payload = self.build_payload(text, format, sample_rate, speed, context_texts, emotion)?;
        let response = self.request(&client, payload)?
            .send()
            .await
            .map_err(|e| format!("HTTP request failed: {}", e))?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            if let Some(ready_tx) = ready_tx {
                let _ = ready_tx.send(Err(format!("API returned status {}: {}", status, body)));
            }
            return Err(format!("API returned status {}: {}", status, body));
        }

        let byte_stream = response.bytes_stream();
        let stream_reader = tokio_util::io::StreamReader::new(
            byte_stream.map(|r| r.map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))),
        );
        let mut lines = tokio::io::BufReader::new(stream_reader).lines();
        let mut ready_tx = ready_tx;

        let mut finished = false;
        let mut received_audio = false;
        while let Some(line) = lines
            .next_line()
            .await
            .map_err(|e| format!("Read line error: {}", e))?
        {
            if line.is_empty() {
                continue;
            }
            let parsed_line = match self.parse_line(&line) {
                Ok(parsed_line) => parsed_line,
                Err(err) => {
                    if let Some(tx_ready) = ready_tx.take() {
                        let _ = tx_ready.send(Err(err.clone()));
                    }
                    return Err(err);
                }
            };

            match parsed_line {
                Some(bytes) if !bytes.is_empty() => {
                    received_audio = true;
                    if let Some(tx_ready) = ready_tx.take() {
                        let _ = tx_ready.send(Ok(()));
                    }
                    if tx.send(bytes).await.is_err() {
                        return Ok(());
                    }
                }
                Some(_) if self.v3.is_some() => continue,
                Some(_) => {
                    if let Some(tx_ready) = ready_tx.take() {
                        let _ = tx_ready.send(Ok(()));
                    }
                    continue;
                }
                None => {
                    finished = true;
                    if self.v3.is_some() && !received_audio {
                        break;
                    }
                    if let Some(tx_ready) = ready_tx.take() {
                        let _ = tx_ready.send(Ok(()));
                    }
                    break;
                }
            }
        }

        if self.v3.is_some() && (!finished || !received_audio) {
            return Err("Doubao TTS 3.0: missing audio or final event".into());
        }
        if let Some(tx_ready) = ready_tx.take() {
            let _ = tx_ready.send(Err("TTS synthesis returned empty stream".to_string()));
        }

        Ok(())
    }

    /// Fetch all audio data at once (for non-streaming playback).
    pub async fn fetch_audio(
        &self,
        text: &str,
        format: &str,
        sample_rate: u32,
        speed: f32,
        context_texts: Option<Vec<String>>,
        emotion: Option<String>,
    ) -> Result<Vec<u8>, String> {
        crate::pylog!(
            "[TTS] Sending non-stream request to Doubao: format={}, resource_id={}, speaker={}, text_len={}",
            format,
            self.resource_id,
            self.speaker,
            text.chars().count()
        );

        let client = Client::builder()
            .timeout(REQUEST_TIMEOUT)
            .build()
            .map_err(|e| format!("Client build error: {}", e))?;

        let payload = self.build_payload(text, format, sample_rate, speed, context_texts, emotion)?;
        let response = self.request(&client, payload)?
            .send()
            .await
            .map_err(|e| format!("HTTP request failed: {}", e))?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(format!("API returned status {}: {}", status, body));
        }

        let byte_stream = response.bytes_stream();
        let stream_reader = tokio_util::io::StreamReader::new(
            byte_stream.map(|r| r.map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))),
        );
        let mut lines = tokio::io::BufReader::new(stream_reader).lines();
        let mut all_data = Vec::new();

        let mut finished = false;
        let mut received_audio = false;
        while let Some(line) = lines
            .next_line()
            .await
            .map_err(|e| format!("Read line error: {}", e))?
        {
            if line.is_empty() {
                continue;
            }
            match self.parse_line(&line)? {
                Some(bytes) if !bytes.is_empty() => {
                    received_audio = true;
                    all_data.extend_from_slice(&bytes);
                }
                Some(_) => continue,
                None => {
                    finished = true;
                    break;
                }
            }
        }

        if self.v3.is_some() && (!finished || !received_audio) {
            return Err("Doubao TTS 3.0: missing audio or final event".into());
        }
        if all_data.is_empty() {
            return Err("TTS synthesis returned empty audio".to_string());
        }

        Ok(all_data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v3_clone_request_and_events() {
        let options = json!({"language_code":"auto","voice_settings":{
            "similarity_boost":true,"fidelity_boost":false
        }});
        let client = DoubaoStreamClient::new(
            String::new(), String::new(), "doubao-seed-tts-3.0".into(),
            "S_test".into(), Some(("test-key".into(), options.to_string())),
        );
        let body = client.build_payload("测试", "pcm", 24000, 1.25, None, None).unwrap();
        assert_eq!(body["voice_settings"]["speed"], 1.25);
        assert_eq!(body["voice_settings"]["similarity_boost"], true);
        assert_eq!(body["voice_settings"]["fidelity_boost"], false);
        assert_eq!(body["output_format"]["sample_rate"], 24000);
        let request = client.request(&Client::new(), body).unwrap().build().unwrap();
        assert_eq!(request.url().path(), "/api/v3/text-to-speech/S_test/streaming");
        assert_eq!(request.headers()["X-Api-Key"], "test-key");
        assert!(!request.headers().contains_key("X-Api-Access-Key"));
        for event in ["ready", "alignment"] {
            assert_eq!(client.parse_line(&json!({"event":event}).to_string()).unwrap(), Some(vec![]));
        }
        assert_eq!(client.parse_line(r#"{"event":"audio","audio":"AQI="}"#).unwrap(), Some(vec![1, 2]));
        assert_eq!(client.parse_line(r#"{"event":"final"}"#).unwrap(), None);
        assert!(client.parse_line(r#"{"event":"error","error":{"code":"denied"}}"#).unwrap_err().contains("denied"));
        assert!(client.parse_line(r#"{"event":"audio","audio":"!"}"#).is_err());
    }

    #[test]
    fn legacy_request_and_events() {
        let client = DoubaoStreamClient::new(
            "app".into(), "key".into(), "seed-icl-2.0".into(), "S_test".into(), None,
        );
        let body = client.build_payload("测试", "mp3", 24000, 1.0, None, None).unwrap();
        assert_eq!(body["req_params"]["speaker"], "S_test");
        let request = client.request(&Client::new(), body).unwrap().build().unwrap();
        assert_eq!(request.url().as_str(), DEFAULT_URL);
        assert_eq!(request.headers()["X-Api-Resource-Id"], "seed-icl-2.0");
        assert_eq!(client.parse_line(r#"{"code":0,"data":"AQI="}"#).unwrap(), Some(vec![1, 2]));
        assert_eq!(client.parse_line(r#"{"code":20000000}"#).unwrap(), None);
    }
}
