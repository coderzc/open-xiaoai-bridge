use super::{
    services::{client, Result, Speech},
    Config,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use tokio::{
    fs,
    io::AsyncWriteExt,
    process::Command,
    time::{timeout, Duration},
};
use uuid::Uuid;

const MAX: usize = 4 * 1024 * 1024;
pub struct Audio(pub std::path::PathBuf);
impl Drop for Audio {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
fn chunk(line: &[u8]) -> Result<Option<Vec<u8>>> {
    let v: Value = serde_json::from_slice(line).map_err(|_| "豆包响应格式错误")?;
    match v["code"].as_i64() {
        Some(20000000) => Ok(None),
        Some(0) => STANDARD
            .decode(v["data"].as_str().unwrap_or(""))
            .map(Some)
            .map_err(|_| "音频解码失败"),
        _ => Err("豆包合成失败"),
    }
}
pub async fn play(c: &Config, provider: Speech, text: &str) -> Result<()> {
    synthesize(c, provider, text, &[], "").await
}
pub async fn synthesize(
    c: &Config,
    provider: Speech,
    text: &str,
    context: &[String],
    emotion: &str,
) -> Result<()> {
    let s = &c.settings.services;
    let http = client()?;
    let mlx = provider == Speech::MlxAudio;
    let doubao = provider == Speech::Doubao;
    let format = if mlx { "wav" } else { "mp3" };
    let req = if doubao {
        let mut params = json!({"text":text,"speaker":s.speaker,"audio_params":{"format":"mp3","sample_rate":24000,"enable_timestamp":false,"speed":s.speed},"additions":json!({"explicit_language":"zh","disable_markdown_filter":true}).to_string()});
        if !context.is_empty() && s.resource_id == "seed-tts-2.0" {
            params["context_texts"] = json!(context)
        }
        if !emotion.is_empty() {
            params["audio_params"]["emotion"] = json!(emotion)
        }
        if s.resource_id == "seed-tts-1.0" {
            params["model"] = json!("seed-tts-1.1")
        }
        http.post("https://openspeech.bytedance.com/api/v3/tts/unidirectional")
            .header("X-Api-App-Id", &s.app_id)
            .header("X-Api-Access-Key", c.key("doubao"))
            .header("X-Api-Resource-Id", &s.resource_id)
            .json(&json!({"user":{"uid":"open-xiaoai-bridge"},"req_params":params}))
    } else {
        let (base, key, model, voice) = if mlx {
            (&s.mlx_url, c.key("mlx"), &s.mlx_model, &s.mlx_voice)
        } else {
            (&s.speech_url, c.key("speech"), &s.speech_model, &s.voice)
        };
        let base = base.trim_end_matches('/');
        let url = if base.ends_with("/audio/speech") {
            base.into()
        } else {
            format!("{base}/audio/speech")
        };
        let mut body = json!({"model":model,"input":text,"response_format":format,"speed":s.speed});
        if !(voice.is_empty() || mlx && s.voice_design) {
            body["voice"] = json!(voice)
        }
        if mlx {
            if !s.instruct.is_empty() {
                body["instruct"] = json!(s.instruct)
            }
            if !s.lang_code.is_empty() {
                body["lang_code"] = json!(s.lang_code)
            }
        }
        let mut r = http.post(url).json(&body);
        if !key.is_empty() {
            r = r.bearer_auth(key)
        }
        r
    };
    let mut res = req
        .timeout(Duration::from_secs(120))
        .send()
        .await
        .map_err(|_| "语音服务不可达")?;
    if matches!(res.status().as_u16(), 401 | 403) {
        return Err("语音服务拒绝了密钥");
    }
    if !res.status().is_success() {
        return Err("语音服务拒绝请求");
    }
    let path = std::env::temp_dir().join(format!("edge-{}.{format}", Uuid::new_v4()));
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)
        .await
        .map_err(|_| "无法创建语音文件")?;
    let audio = Audio(path);
    let mut total = 0;
    let mut pending = Vec::new();
    let mut done = false;
    while let Some(bytes) = res.chunk().await.map_err(|_| "下载音频失败")? {
        if doubao {
            pending.extend_from_slice(&bytes);
            if pending.len() > 1024 * 1024 {
                return Err("豆包分片过大");
            }
            while let Some(n) = pending.iter().position(|b| *b == b'\n') {
                let line: Vec<_> = pending.drain(..=n).collect();
                if line.iter().all(u8::is_ascii_whitespace) {
                    continue;
                }
                let Some(data) = chunk(&line)? else {
                    done = true;
                    break;
                };
                total += data.len();
                if total > MAX {
                    return Err("音频过大");
                }
                f.write_all(&data).await.map_err(|_| "写入音频失败")?;
            }
            if done {
                break;
            }
        } else {
            total += bytes.len();
            if total > MAX {
                return Err("音频过大");
            }
            f.write_all(&bytes).await.map_err(|_| "写入音频失败")?;
        }
    }
    if doubao && !done && !pending.is_empty() {
        if let Some(data) = chunk(&pending)? {
            total += data.len();
            if total > MAX {
                return Err("音频过大");
            }
            f.write_all(&data).await.map_err(|_| "写入音频失败")?;
        }
    }
    if total == 0 {
        return Err("语音服务返回空音频");
    }
    f.flush().await.map_err(|_| "写入音频失败")?;
    drop(f);
    super::kws::mute(Duration::from_secs(
        2 + (text.chars().count() as u64).div_ceil(4),
    ));
    let status = timeout(
        Duration::from_secs(150),
        Command::new("miplayer")
            .arg("-f")
            .arg(&audio.0)
            .kill_on_drop(true)
            .stdout(std::process::Stdio::null())
            .status(),
    )
    .await
    .map_err(|_| "播放超时")?
    .map_err(|_| "无法启动播放器")?;
    if !status.success() {
        return Err("播放失败");
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn doubao_chunks() {
        assert_eq!(
            chunk(br#"{"code":0,"data":"YWJj"}"#).unwrap().unwrap(),
            b"abc"
        );
        assert!(chunk(br#"{"code":20000000}"#).unwrap().is_none());
        assert!(chunk(br#"{"code":400}"#).is_err());
    }
}
