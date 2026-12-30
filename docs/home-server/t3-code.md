# T3 Code

设置 `T3_ENABLE=1` 并填写 `t3_code.mcp_url` 后启用。启动时会检查配置、授权和连接，结果打印在 `[T3 Code]` 日志中。

桥接进程直接访问 T3 Code 的 MCP 端点，支持 HTTPS，以及本机或局域网 IP（`192.168.x.x`、`10.x.x.x`、`172.16-31.x.x`、Tailscale `100.x.x.x`）上的 HTTP。单条指令由小爱原生识别触发，提交后播报确认，完成后播报中文摘要。首次语音指令会创建并记录线程，后续指令和 bridge 重启后都会继续用该线程。线程里有任务在运行时，新的语音指令会打断它并立即执行。

1. 在 T3 Code 的 **Settings → Sharing & access** 复制 MCP URL，并填入 `config.py` 的 `APP_CONFIG["t3_code"]["mcp_url"]`。同一台机器可用本机地址。局域网内可直接填写 `http://<T3 机器的局域网 IP>:<端口>/mcp`，此时 T3 Code 需要监听局域网（例如 `t3 serve --lan`），HTTP 不加密，只建议在可信的家庭网络中使用。若使用 T3 Connect 或 Tailscale Serve，填写桥接机器可访问的 HTTPS URL。授权凭据绑定授权时的地址，更换地址后需要重新授权。
2. 在桥接机器上执行首次授权。打开命令给出的登录链接，为桥接器授予 **Supervised** 权限。跳转到本机回调后，即使浏览器显示无法连接，也可以把地址栏中的完整 URL 粘贴回授权命令。授权命令会显示远端项目及其 ID。

   ```bash
   uv run python -m core.t3_code
   ```

3. 将项目 ID 填入 `t3_code.project_id` 并启动桥。默认使用该项目的主工作区。需要独立工作区时，将 `t3_code.worktree_base` 设为要检出的分支、标签或提交。

   `t3_code.runtime_mode` 控制桥接器新建线程的权限模式，默认 `approval-required`（Supervised，命令和文件修改都需要在 T3 Code 中批准）。可选 `auto-accept-edits`、`auto`、`full-access`，但不能超过首次授权时选择的权限等级，需要更高权限时请重新授权。修改模式后，下一条语音指令会用新模式新建线程。语音指令不验证说话人身份，放宽权限前请确认音箱所在环境可信，建议配合 `worktree_base` 使用独立工作区。

   ```python
   # In APP_CONFIG
   "t3_code": {
       "mcp_url": "http://127.0.0.1:3773/mcp",
       "input_mode": "local_asr",  # 或 "xiaoai_asr"
       "exit_keywords": ["退出", "停止", "再见"],
       "project_id": "your-project-id",
       "thread_id": "",
       "worktree_base": "",
       "runtime_mode": "approval-required",
       "tts_provider": "xiaoai",
       "tts_speaker": "",
       "rule_prompt": "请提供一段简短的中文语音摘要，说明实际结果以及是否需要用户处理。",
       "auth_file": "",
   },
   ```

   ```bash
   uv run main.py
   ```

4. 对音箱说「小爱同学，召唤 T3」进入连续对话，听到提示音后直接说话。每次播报完会自动恢复监听，说「退出」「停止」或「再见」结束（可通过 `t3_code.exit_keywords` 修改）。连续对话默认用本地 VAD + SherpaASR 识别（`input_mode: "local_asr"`，需要 `core/models` 下的 VAD/KWS/ASR 模型，启用 T3 后会自动启动本地音频输入），也可以设为 `"xiaoai_asr"` 接管小爱原生识别。只想提交一条指令时，可以说「小爱同学，让 T3 检查这个项目的测试」。`t3_code.name` 可以给 T3 Code 换个称呼（如「小白」），指令变成「让小白 …」和「召唤小白」，播报里的名称也随之改变。自定义唤醒词可在 `before_wakeup` 中 `return "t3_code"` 进入连续对话，或 `return "t3_code", "once"` 只听一句（立即关麦，任务完成后播报结果，不限时长）。第二个值对 `openclaw`、`openai`、`qwenpaw` 同样适用，它们的等待时长仍受各自的 `response_timeout` 限制。

回复默认用小爱原生语音朗读。`t3_code.tts_provider` 可改为 `doubao`、`openai` 或 `mlx_audio`，`tts_speaker` 和 `tts_speed` 的用法与其他后端一致（见 [TTS 配置](tts.md)）。`t3_code.rule_prompt` 是附加在每条语音指令后的要求，留空字符串则不附加；朗读内容最多取摘要的前 300 字。

需要审批或补充信息时，在 T3 Code 线程里处理。每轮最多等待五分钟，超时后仍可在 T3 Code 中查看远端任务。

## 复用或指定 T3 线程

bridge 按 MCP 地址、项目 ID 和工作区基准保存自动创建的线程。已有任务在运行时，新的语音指令会打断当前任务。默认记录文件是 `~/.config/open-xiaoai-bridge/t3-code.json.threads.json`，使用自定义凭据文件时，记录文件在同目录、文件名追加 `.threads.json`。如需让下一条指令重新创建线程，可以清除对应的记录。

如果想改用 T3 Code 里已有的线程，可以手动设置 `t3_code.thread_id`，它优先于自动记录。在目标 T3 Code 主机运行 `t3 thread list --project <项目 ID>`，按标题找到目标线程，第一列就是线程 ID。

固定线程会沿用该线程所在的项目、工作区和权限设置。此模式只需要 MCP 地址和线程 ID。

OAuth 凭据默认保存到 `~/.config/open-xiaoai-bridge/t3-code.json`。可用 `t3_code.auth_file` 指定文件路径。授权有效期 30 天，T3 Code 不提供自动续期。到期前三天，回复后面会附带语音提醒，每天最多一次，启动日志也会显示剩余天数。到期或被撤销后，语音会提示重新授权，此时重新运行第 2 步的授权命令即可。直接运行时不需要重启；容器只挂载单个凭据文件时，更换后要重启容器。容器部署时，在宿主机完成授权，把凭据文件以只读方式挂载到容器，并将容器内路径填入 `t3_code.auth_file`。凭据所在目录需要可写并持久化，以保存自动创建的线程。

[T3 Code 外部 MCP 授权说明](https://github.com/pingdotgg/t3code/blob/main/docs/user/outside-agents.md)
