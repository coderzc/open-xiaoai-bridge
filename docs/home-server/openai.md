# OpenAI 兼容服务

用于接入 Hermes Agent API Server、OpenAI、Ollama、LM Studio 等兼容 OpenAI Chat Completions 的服务。它是独立后端，不依赖 OpenClaw 协议。

设置 `OPENAI_ENABLE=1` 启用。

`config.py` 示例：

```python
"openai": {
    "base_url": "http://127.0.0.1:8000/v1",
    "api_key": "",
    "model": "gpt-4o-mini",
    "input_mode": "local_asr",  # 或 "xiaoai_asr"
    "session_key": "default",
    "system_prompt": "",
    "temperature": 0.7,
    "max_tokens": 512,
    "history_max_messages": 20,
    "tts_provider": "mlx_audio",  # 详见「🔊 TTS 配置」
    "tts_speaker": "xiaoai",
}
```

TTS provider 的选择和音频参数见 [🔊 TTS 配置](tts.md)。

触发连续对话时，在 `before_wakeup` 中返回 `"openai"`：

```python
async def before_wakeup(speaker, text, source, app):
    if source == "kws" and "小黑" in text:
        await speaker.play(text="小黑来了")
        return "openai"

    if source == "xiaoai" and text == "召唤小黑":
        await speaker.abort_xiaoai()
        return "openai"
```

单次发送并播报：

```python
if "让小黑" in text:
    await speaker.abort_xiaoai()
    await app.send_to_openai_and_play_reply(text.replace("让小黑", ""))
    return None
```

`base_url` 可以直接填到 `/v1`，框架会自动调用 `/chat/completions`；如果你的服务已经给出完整 `/v1/chat/completions` 地址，也可以直接填写完整地址。连续对话会按 `session_key` 保存最近 `history_max_messages` 条上下文；需要隔离多个助手时，可在唤醒前调用 `app.set_openai_session_key("assistant-name")`。
