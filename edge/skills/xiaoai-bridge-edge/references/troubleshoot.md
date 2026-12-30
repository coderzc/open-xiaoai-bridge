# 排错

先只读地收集信息，给出结论和证据，再建议改什么。

## 1. 连得上吗

| 现象 | 原因 |
|---|---|
| 超时、拒绝连接 | 音箱关机、IP 变了（让用户在路由器里查）、程序没运行 |
| 连上后立即断开 | 本机和音箱不在同一网段 |
| 401 | 令牌错误或已被轮换 |
| 403 | 用了域名而不是 IP，或者用用户令牌访问管理接口 |
| 404 | 音箱上的版本较旧，没有这个接口 |

## 2. 读取状态

需要管理员令牌（`api` 和 `A` 见 [admin.md](admin.md)）：

```sh
api "$A/status"
```

只有用户令牌时只能看 `/api/v1/user/health` 和 `/api/v1/user/status`。

| 字段 | 怎么看 |
|---|---|
| `version` | 版本号，反馈问题时带上 |
| `enabled` | `false`：总开关关着，所有话都由小爱处理 |
| `system.aivs`、`system.brain` | `false`：小爱的识别、播报进程没运行，常见原因是内存不足，重启音箱 |
| `system.available_kib` | 可用内存 |
| `kws.status` | `监听中` 正常；`已关闭` 是监听没开；`正在启动` 稍等；其他文字是出错原因 |
| `kws.audio_recent` | 监听中却为 `false`：麦克风没有数据 |
| `kws.count`、`kws.last` | 听到唤醒词的次数和上次的词 |
| `kws.barge.status` | 插话打断的状态 |
| `last_error` | 最近一次失败，`age` 是秒数 |
| `t3_expires_at` | T3 Code 令牌的到期时间，`null` 表示没启用或读不出来 |
| `events` | 最近 32 条处理记录，重启后清空 |
| `hits` | 每条规则命中过几次 |

`at` 是毫秒时间戳。记录里没有用户说的话。进程存在不代表识别或播报一定正常。

## 3. 按现象查

**喊唤醒词没反应**

1. `enabled`、`GET /routing` 里的 `kws.enabled` 是否为 `true`。
2. `kws.detect_only` 为 `true` 时只计数，不唤醒。
3. 请用户喊几次，看 `kws.count`。不增加就调低 `kws.threshold`（每次 0.05），或换一个三到四个字、发音差别大的词。
4. 次数增加但没唤醒，看 `events` 里唤醒之后发生了什么。

**说了指令，交给了错误的对象**

用 `POST /routes/test` 复现，检查规则顺序和匹配方式。对照 `hits` 看实际命中了哪条。如果 `hits` 和 `events` 都没有动静，说明话没到达程序，查识别进程和网络（原生识别需要联网）。

**Agent 不回答或提示出错**

看 `last_error` 和 `events`，再用 `GET /agents/{id}` 检查地址（不能是 `127.0.0.1`）、`key_ref` 和 `key_set`。`POST /agents/{id}/test` 会给出具体原因，T3 Code 和 OpenClaw 只做认证握手。OpenClaw 第一次连接可能要在网关上批准设备。T3 Code 的令牌 30 天到期，不会自动续期，提示令牌无效或已过期时要重新获取并更换。

**声音不对或变成了小爱原声**

外部语音服务失败会回退到小爱原声，`events` 里有“外部播报失败”。用 `POST /tts/{id}/test` 验证，检查音色 ID 是否属于当前提供方。

**脚本出错**

`POST /script/test` 会返回错误原因。它会真实执行请求，先征得同意。

**小爱自己也回答了一遍**

偶尔漏一点是正常的；每次都这样多半是固件差异，请用户带上机型和固件版本反馈。

## 4. 需要登录音箱时

接口查不到的，在用户给了 SSH 访问后才能看：

```sh
ssh -o HostKeyAlgorithms=+ssh-rsa root@音箱IP
pidof xiaoai-bridge-edge mico_aivs_lab mibrain_service
df -h /tmp
grep 'Killed process' /var/log/messages | tail
grep xiaoai-bridge-edge /tmp/log/messages | tail -50
```

`/data/xiaoai-bridge-edge/` 里的文件含明文密钥，不要读取或复制出来。不要转发完整系统日志，小爱自己的日志可能带账号信息。重启音箱前先问用户。

反馈问题到 <https://github.com/coderzc/open-xiaoai-bridge/issues>，附版本号、机型、固件和相关日志。
