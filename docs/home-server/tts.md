# 语音合成

Bridge 的 TTS provider 配置跟随各个后端，配置层级保持不变：

- `openai.tts_provider`、`openclaw.tts_provider` 和 `qwenpaw.tts_provider` 都可以选择小爱原生、豆包、官方 OpenAI / 兼容服务或本地 MLX-Audio。
- 各后端继续使用自己的 `tts_speaker`、`session_tts_speakers` 或 `agent_tts_speakers`；不填写 `tts_provider` 时，保持旧逻辑：`xiaoai` 使用小爱原生，其他音色 ID 使用豆包。

## 选择 TTS provider

在对应后端配置中增加 `tts_provider` 即可，原有的 `tts_speaker` 不需要删除：

```python
"openai": {
    "tts_provider": "mlx_audio",  # xiaoai / doubao / openai / mlx_audio
    "tts_speaker": "xiaoai",
}
```

同样的字段也可以放在 `openclaw` 和 `qwenpaw` 中：

```python
"openclaw": {
    "tts_provider": "doubao",
    "tts_speaker": "zh_male_raphael_bigtts",
},
"qwenpaw": {
    "tts_provider": "xiaoai",
    "tts_speaker": "xiaoai",
}
```

| `tts_provider` | 运行位置 | 额外配置 |
|---|---|---|
| `xiaoai` | 音箱本地原生 TTS | 无，音色由小爱设备决定 |
| `doubao` | 火山引擎云端 TTS | `tts.doubao`，需要 `app_id` 和 `access_key` |
| `openai` | 官方 OpenAI 或其他兼容服务 | `tts.openai` |
| `mlx_audio` | Mac 本地 MLX-Audio 服务 | `tts.mlx_audio` |

## 小爱原生 TTS

不需要启动额外服务，直接使用音箱自带的合成能力：

```python
"openai": {
    "tts_provider": "xiaoai",
    "tts_speaker": "xiaoai",
}
```

## 豆包 TTS

先在 [火山引擎语音合成控制台](https://www.volcengine.com/docs/6561/1871062) 开通服务，然后配置鉴权信息和默认音色：

```python
"tts": {
    "doubao": {
        "app_id": "你的 App ID",
        "access_key": "你的 Access Key",
        "default_speaker": "zh_female_vv_uranus_bigtts",
        "audio_format": "pcm",
        "stream": True,
    },
},
"openai": {
    "tts_provider": "doubao",
    # 填豆包音色 ID 可覆盖 default_speaker；填 xiaoai 则使用 default_speaker
    "tts_speaker": "xiaoai",
}
```

音色 ID 见 [火山引擎音色库](https://www.volcengine.com/docs/6561/1257544?lang=zh)。豆包的流式配置和声音复刻说明见 [豆包 TTS 常见问题](#豆包-tts-常见问题)。

## OpenAI / 兼容服务 TTS

适用于官方 OpenAI，以及实现 `POST /v1/audio/speech` 的其他服务。在需要使用它的后端中配置 `tts_provider = "openai"`，然后填写共享的 `tts.openai`：

```python
"tts": {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "api_key": "your-api-key",
        "model": "gpt-4o-mini-tts",
        "voice": "alloy",
        "instructions": "自然、放松地说话，不要播音腔。",
        "response_format": "wav",
        "speed": 1.0,
        "timeout": 120,
        "stream_format": "audio",
        "extra_body": {},
    },
},
"openai": {
    "tts_provider": "openai",
    "tts_speaker": "xiaoai",  # 改成具体 voice ID 可覆盖 tts.openai.voice
}
```

适配器发送标准非流式字段：`model`、`input`、`voice`、`instructions`、`response_format` 和 `speed`。当前音箱播放链路支持 `mp3`、`flac`、`wav`、`ogg`、`pcm`；协议层虽然接受 `opus` 和 `aac`，但这两种格式不适合作为 Bridge 的音箱播放格式。当前不支持流式 TTS，设置 `stream_format = "sse"` 或在 `extra_body` 中启用 `stream` 会明确报错。

## MLX-Audio TTS

适用于 Apple Silicon 本地部署的 [MLX-Audio](https://github.com/Blaizzy/mlx-audio) 服务。在需要使用它的后端中配置 `tts_provider = "mlx_audio"`；Bridge 在 Docker 中运行时，通过 `host.docker.internal` 访问 Mac 宿主机：

```python
"tts": {
    "mlx_audio": {
        "base_url": "http://host.docker.internal:8000/v1",
        "api_key": "",
        "model": "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit",
        "mode": "voice_design",  # 或 "custom_voice"
        "voice": None,             # VoiceDesign 不需要预设音色
        "lang_code": "Chinese",
        "response_format": "wav",
        "speed": 1.0,
        "instruct": "年轻男性，自然聊天，标准普通话，无明显地域口音。",
        "timeout": 120,
        "extra_body": {},
    },
},
"openai": {
    "tts_provider": "mlx_audio",
    "tts_speaker": "xiaoai",
}
```

`voice_design` 用 `instruct` 描述音色，`custom_voice` 使用模型提供的 `voice`。适配器复用 OpenAI TTS 的 HTTP、鉴权、超时和错误处理，同时把标准 `instructions` 映射为 MLX-Audio 的 `instruct`，并额外支持 `lang_code` 等本地模型参数。协议层支持 `wav`、`mp3`、`flac`、`ogg` 和 `opus`；交给音箱播放时建议使用 `wav`、`mp3`、`flac` 或 `ogg`，不支持 `stream=true`。

## 音频格式与流式限制

- 本地音箱播放优先使用 `wav`；云端服务可根据延迟和带宽选择 `mp3` 或 `pcm`。
- OpenAI / MLX-Audio 适配器当前采用“完整音频文件 → 音箱播放”，不把 SSE 音频流当作完整文件处理。
- 豆包 TTS 保留独立的 `stream` 配置，可使用 PCM 或 MP3 流式播放。

## 豆包 TTS 常见问题

1. **如何配置豆包 TTS？**

    配置示例、provider 选择和音色说明见 [🔊 TTS 配置]() 的「豆包 TTS」小节。

2. **如何使用声音复刻？**

   1. 在[火山引擎控制台](https://console.volcengine.com/speech/service/10036?AppID=)「声音复刻详情」中获取预分配的 Speaker ID（格式 `S_xxxxxxxx`）
   2. 准备一段 10-30 秒清晰人声音频（支持 wav/mp3/m4a 等，≤10MB）
   3. 运行克隆脚本：
   ```bash
   python3 scripts/clone_voice.py --speaker-id S_xxxxxxxx --audio sample.wav
   ```
   训练完成后会输出 demo 试听链接和可用的模型类型（ICL 1.0 / ICL 2.0）。
   4. **重要**：确保复刻音色与 `tts.doubao.app_id` 属于**同一个火山引擎项目**，否则无法使用。
3. **如何将指定文本转成特定音色的音频文件？**

   可以使用脚本 [scripts/generate\_tts.py](../../home-server/scripts/generate_tts.py)：
   ```bash
   python3 scripts/generate_tts.py \
     --speaker-id zh_male_lengkugege_emo_v2_mars_bigtts \
     --text "你好，今天心情很好" \
     --emotion happy \
     --output ./output/happy.wav
   ```
   其中 `--speaker-id` 必填，`--text` 和 `--text-file` 二选一，`--output` 用来指定输出文件名；`--emotion` 仅部分多情感音色支持。

4. **支持流式播放吗？怎么配置？**

   支持。推荐配置：
   ```python
   "tts": {
       "doubao": {
           "stream": True,           # 流式播放，首音延迟更低
           "audio_format": "pcm",    # 局域网推荐，首音更快
           # "audio_format": "auto", # 短文本 PCM，长文本 MP3
       }
   }
   ```
   - `pcm`：首音快，流式稳定，长文本总耗时可能更高
   - `mp3`：传输效率高，长文本更早结束
   - `auto`：折中方案，按文本长度自动选择

   冒烟测试（无需音箱，验证 TTS 是否正常）：
   ```bash
   python3 tests/test_tts_stream.py                                           # 测试流式 TTS 连通性
   python3 tests/test_tts_latency.py --formats mp3,pcm --rounds 3 --repeat 8  # 对比 mp3/pcm 延迟
   ```
