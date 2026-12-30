# QwenPaw

用于接入阿里的 [QwenPaw](https://github.com/agentscope-ai/QwenPaw)。桥接器会调用 QwenPaw 的 HTTP Console 后台任务接口，将小爱音箱识别到的文本发送给指定 Agent，并把回复通过小爱或豆包 TTS 播放出来。

推荐使用 Docker Compose 运行桥接器。先启动 QwenPaw（可在宿主机或同一 Docker 网络中运行），然后在 `docker-compose.yml` 中启用：

```yaml
services:
  open-xiaoai-bridge:
    environment:
      - QWENPAW_ENABLE=1
```

修改完成后启动桥接器：

```bash
docker compose up -d
```

如果 QwenPaw 运行在宿主机，容器里的 `127.0.0.1` 指向容器自身，需将 `base_url` 改为宿主机可访问地址，例如宿主机局域网 IP：

```python
"qwenpaw": {
    "base_url": "http://192.168.1.10:8088",
    "agent_id": "default",
    "session_key": "open-xiaoai-bridge",
}
```

也可以按 [Docker 常见问题](troubleshooting.md#docker) 使用 `network_mode: host`，此时可继续使用 `http://127.0.0.1:8088`。

`config.py` 示例：

```python
"qwenpaw": {
    "base_url": "http://127.0.0.1:8088",
    "agent_id": "default",
    "user_id": "open-xiaoai-bridge",
    "input_mode": "local_asr",  # 或 "xiaoai_asr"
    "session_key": "open-xiaoai-bridge",
    "send_path": "/api/console/chat/task",
    "task_status_path": "/api/console/chat/task/{task_id}",
    "auth_token": "",
    "tts_speaker": "xiaoai",
}
```

触发连续对话时，在 `before_wakeup` 中返回 `"qwenpaw"`：

```python
async def before_wakeup(speaker, text, source, app):
    if source == "kws" and "小爪" in text:
        await speaker.play(text="小爪来了")
        return "qwenpaw"

    if source == "xiaoai" and text == "召唤小爪":
        await speaker.abort_xiaoai()
        return "qwenpaw"
```

单次发送并播报：

```python
if "让小爪" in text:
    await speaker.abort_xiaoai()
    await app.send_to_qwenpaw_and_play_reply(text.replace("让小爪", ""))
    return None
```

`agent_id` 会通过 `X-Agent-Id` 请求头发送给 QwenPaw；`session_key` 对应 QwenPaw 请求里的 `session_id`，需要隔离多个对话时可在唤醒前调用 `app.set_qwenpaw_session_key("speaker-session")`。

`auth_token` 是可选项，非空时程序默认会附带 `Authorization` 认证头，不需要额外配置 `auth_header` / `auth_scheme`。如果你的部署要求自定义认证头，可按需增加：

```python
"qwenpaw": {
    "auth_header": "X-API-Key",
    "auth_scheme": "",
    "auth_token": "your-token",
}
```

`auth_scheme` 设为空字符串时，请求头会直接发送 `auth_token` 原始值。
