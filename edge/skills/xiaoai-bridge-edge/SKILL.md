---
name: xiaoai-bridge-edge
description: 通过 HTTP 接口管理装在小爱音箱里的 XiaoAI Bridge Edge（open-xiaoai-bridge 内置版）。用户要让音箱说话或放音频、打断播放、查看或修改唤醒词和语音指令、配置 Agent 和语音合成、编写脚本、升级版本，或排查“喊了没反应”“Agent 不回答”“网页打不开”时使用。不适用于运行在 NAS 或电脑上的家庭服务器版。
---

# 管理 XiaoAI Bridge Edge

内置版直接运行在音箱里，网页和接口是同一个地址：`http://音箱IP:9080`（启用 HTTPS 后是 `https://音箱IP:9443`）。

## 连接

需要两样东西，缺了就请用户提供或准备：

1. 音箱 IP。
2. 接口令牌，在网页「设备 → 登录与令牌」生成，只显示一次。

| 令牌 | 能做什么 |
|---|---|
| 用户令牌 | `/api/v1/user/*`：说话、放音频、唤醒、打断、查播放状态 |
| 管理员令牌 | 全部接口，包括读写配置、脚本和排错信息 |

按任务选权限小的那个。令牌不要让用户贴进对话，让用户自己在终端写进文件：

```sh
mkdir -p ~/.config/xiaoai-bridge-edge
(umask 077; printf '令牌: '; read -rs T; echo; printf 'Authorization: Bearer %s\n' "$T" > ~/.config/xiaoai-bridge-edge/auth)
```

之后每条请求用 `-H @文件` 带上令牌，不要读出或打印这个文件：

```sh
BASE=http://音箱IP:9080
curl -sS -m 40 -w '\nHTTP %{http_code}\n' -H @"$HOME/.config/xiaoai-bridge-edge/auth" -H 'Accept: application/json' "$BASE/api/v1/user/health"
```

限制：`BASE` 必须是音箱的 IP（用域名返回 403），本机要和音箱在同一个网段（IP 前三段相同，否则连接直接断开，Tailscale 之类的地址不行）。HTTPS 用自签名证书，加 `--cacert speaker.pem`。`speaker.pem` 不从音箱下载，是用户[启用 HTTPS](https://github.com/coderzc/open-xiaoai-bridge/blob/main/docs/edge/security.md#启用-https) 时在自己电脑上用 `setup-lan.py` 生成的，向用户要它的路径。找不到就重做一遍启用步骤（网页密码会随之更换），不要用 `-k` 跳过校验。

## 操作前

- 只读请求可以直接做。
- 这些操作会让音箱出声或对外产生动作，用户明确要求了才做：播放、唤醒、打断、`/tts/{id}/test`（可能计费）、`/agents/openai/test`（可能计费）、`/script/test`（**真的执行脚本**，可能开关设备）。
- 改配置前告诉用户要改什么，改完重新读一遍确认。
- 删除脚本、清空对话历史、撤销或轮换令牌、改网页密码，每次单独确认。轮换管理员令牌会让你正在用的令牌立即失效。
- 配置接口返回的普通变量是明文，脚本源码里也可能写着凭据，不要整段贴给用户或发到别处。

## 日常控制（用户令牌即可）

路径前缀 `/api/v1/user`。

| 请求 | 参数 |
|---|---|
| `GET /health` | `speaker_ready` 表示小爱播报进程是否存在 |
| `GET /status` | `playing`、`paused`、`idle` |
| `POST /tts` | `provider`（`xiaoai`、`openai`、`mlx_audio`、`doubao`）、`text`，可选 `speaker`、`speed`（0.5–2）、`blocking` |
| `POST /play/text` | `text`，小爱原声 |
| `POST /play/url` | `url`，仅 HTTP(S) |
| `POST /play/file?blocking=&sample_rate=` | multipart 字段 `file`，最大 4 MiB，WAV、MP3 或单声道 S16_LE PCM |
| `POST /wakeup` | 可选 `silent` |
| `POST /interrupt` | 停止播放和连续对话 |

```sh
curl -sS -H @"$HOME/.config/xiaoai-bridge-edge/auth" -H 'Content-Type: application/json' \
  -d '{"provider":"xiaoai","text":"你好"}' "$BASE/api/v1/user/tts"
```

默认立即返回 `accepted`，只代表已接收；要知道播没播成功传 `"blocking":true`。返回 409 表示正在播放，先问用户要不要打断。

## 按任务查阅

- 修改唤醒词、语音指令、Agent、语音合成、脚本、变量：读 [references/admin.md](references/admin.md)。
- 出问题了要查原因：读 [references/troubleshoot.md](references/troubleshoot.md)。
