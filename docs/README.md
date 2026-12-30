# 文档

两个版本互相独立，先确认你用的是哪一个：程序装在音箱里的是**内置版**，装在 NAS 或电脑上的是**家庭服务器版**。

## 内置版（`edge/`）

| 文档 | 内容 |
|---|---|
| [安装](edge/install.md) | 安装、升级、卸载、忘记密码、在其他机型上试用 |
| [语音指令](edge/voice-commands.md) | 唤醒词、让小爱传话、自定义指令、连续对话、插话打断 |
| [接入 Agent](edge/agents.md) | T3 Code、OpenClaw、OpenAI 兼容服务，以及欢迎语和等待时间 |
| [语音合成](edge/tts.md) | 豆包、OpenAI 兼容语音、MLX-Audio |
| [脚本](edge/scripts.md) | 用 JavaScript 控制设备、变量与密钥、运行限制 |
| [让 AI 助手管理](edge/agent-skill.md) | 安装技能，让 Claude Code、Codex 等帮你改配置和排错 |
| [HTTP 接口](edge/api.md) | 让其他程序控制音箱，或用程序修改设置 |
| [安全](edge/security.md) | 数据存在哪、谁能访问、怎么启用 HTTPS |
| [排错](edge/troubleshooting.md) | 按现象查原因 |

## 家庭服务器版（`home-server/`）

| 文档 | 内容 |
|---|---|
| [安装](home-server/install.md) | Docker 部署、源码运行、环境变量、从旧目录升级 |
| [T3 Code](home-server/t3-code.md) | 授权和语音任务 |
| [OpenClaw](home-server/openclaw.md) | 连接、自定义唤醒词、多 Agent 路由 |
| [OpenAI 兼容服务](home-server/openai.md) | Ollama、LM Studio 等 |
| [QwenPaw](home-server/qwenpaw.md) | 指定 Agent 和会话 |
| [小智 AI](home-server/xiaozhi.md) | 连接 xiaozhi-esp32-server |
| [语音合成](home-server/tts.md) | 选择服务和音色 |
| [HTTP API](home-server/api.md) | 远程播放和控制，[完整字段](home-server/reference/voice-api.md) |
| [常见问题](home-server/troubleshooting.md) | Docker、唤醒词和连续对话 |

火山引擎接口资料：[语音合成](home-server/reference/doubao-tts-api.md)、[声音复刻](home-server/reference/doubao-clone-api.md)。

## 设计文档

给修改代码的人看，正常使用不需要读。

| 文档 | 内容 |
|---|---|
| [内置版概览](design/edge.md) | 进程、数据流、模块和取舍 |
| [小爱原生识别](design/native-asr.md) | 怎么借用小爱的识别，又不让它自己回答 |
| [自定义唤醒词](design/wake-word.md) | 模型、匹配方法和真机实验记录 |
| [插话打断](design/barge-in.md) | 回声消除和录音接管 |
| [家庭服务器版架构](design/home-server.md) | 模块和工作流程 |

## open-xiaoai 存档

上游 [open-xiaoai](https://github.com/idootop/open-xiaoai) 已归档，本目录保存文档引用到的资料副本：[刷机教程](open-xiaoai/flash.md)、[补丁固件](open-xiaoai/client-patch.md)、[macOS 刷机工具](open-xiaoai/flash-tool.md)、[Client 补丁说明](open-xiaoai/client-rust.md)、[TTS 打断讨论](open-xiaoai/issue-36.md)、[仓库 README](open-xiaoai/repo-readme.md)、[用户协议](open-xiaoai/agreement.md)。来源和快照信息见 [目录说明](open-xiaoai/README.md)。
