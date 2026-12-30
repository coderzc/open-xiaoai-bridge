# HTTP 接口

地址是网页的地址，例如 `http://音箱IP:9080`。请求必须直接使用音箱的 IP，并且来自同一网段。

最简单的用法是让音箱说一句话：

```sh
curl -X POST http://音箱IP:9080/api/v1/user/tts \
  -H "Authorization: Bearer 用户令牌" \
  -H "Content-Type: application/json" \
  -d '{"provider":"xiaoai","text":"你好"}'
```

## 令牌与控制接口

在网页的「设备 → 登录与令牌」生成接口令牌。按角色各保留一个有效令牌，轮换和撤销立即生效。令牌由系统随机生成，仅返回一次。音箱的 `api-tokens.json` 仅保存摘要和版本，权限为 0600，与脚本可读取的全局密钥分开。不要把管理员令牌放入脚本变量。HTTP 会明文传输令牌，见[安全](security.md)。

- `/api/v1/admin/*` 包含配置、变量、脚本测试、运行状态与令牌管理。管理员令牌和网页账号均可使用。
- `/api/v1/user/*` 为日常控制接口，用户和管理员均可使用。用户令牌可以使用已配置的语音合成服务额度，不能读取配置或执行脚本。
- 客户端通过 `Authorization: Bearer <token>` 发送令牌。未认证返回 401，权限不足返回 403。旧的无角色路径已移除。原 Python 客户端将 `/api/` 前缀改为 `/api/v1/user/`，再添加请求头。
- `GET /api/v1/admin/tokens` 仅返回 revision、admin 和 user 是否已启用。`PUT` 提交 `{"revision":0,"role":"user","revoke":false}`，将 role 改为 admin 可管理管理员令牌。生成或轮换时返回 token，撤销时传 revoke 为 true。

| 方法 | 用户路径后缀 | 参数 |
|---|---|---|
| GET | /health | 服务健康及小爱进程是否存在 |
| GET | /status | 播放状态 playing、paused、idle |
| POST | /play/text | JSON 字段 text，使用小爱原生播报 |
| POST | /play/url | JSON 字段 url，限 HTTP(S) |
| POST | /play/file | multipart 字段 file，最大 4 MiB，支持 MP3、WAV、单声道 S16_LE PCM。查询参数 sample_rate 默认为 24000，仅 PCM 使用 |
| POST | /wakeup | 可选 JSON 字段 silent，默认 false |
| POST | /interrupt | 停止播放和连续对话，无法撤回已经发出的外部请求 |
| POST | /tts | 必填 provider、text，可选 speaker、blocking 和外部服务语速 speed（0.5–2） |

向 `POST /api/v1/user/tts` 发送 `{"provider":"doubao","text":"你好","speaker":"zh_female_vv_uranus_bigtts","blocking":true}`。音色 ID 以各服务和模型的文档为准。省略 speaker 时沿用该服务的配置，按次指定的参数不会写回设置。请求仍接受旧字段 `voice` 和 `speaker_id`，三者只能传一个。响应统一使用 `speaker`。

- xiaoai 使用系统音色 default，不能覆盖语速。
- openai 使用已配置的兼容语音端点和模型。
- mlx_audio 可传 instruct 和 lang_code，显式传 speaker 时本次关闭声音设计。
- doubao 支持 context_texts、emotion、resource_id。默认使用音箱凭据，临时覆盖需同时传 app_id 和 access_key。

播放默认后台执行，返回 accepted 代表已接收。等待完成时提供布尔值 blocking，文件通过查询参数传递，其余通过 JSON。文本和 URL 的 timeout 单位为毫秒，最长 600000。局域网连接上限 120 秒，长音频请使用后台模式。播放器占用时可能返回 409。文件仅在临时目录中使用，播放结束后删除。

## 管理接口

以下路径均相对于 `/api/v1/admin`。GET /config 返回全局 revision 和各项 versions。首次使用时，缺少的版本按当前 revision 处理。写入时提供 revision，修改现有项还可传 if_version（对应 GET 返回的 version）。携带 if_version 时校验该项版本，允许合并其他项已完成的修改。同一项版本过期返回 409。提交成功返回最新脱敏配置。旧版全量 PUT /config 仍可用，最大 512 KiB。请求头 `Accept: application/json` 可获取结构化错误 error.code、message、field 和部分规则错误的 index（从 0 开始）。

| 接口 | 用法 |
|---|---|
| GET、PUT /routing | 提交 enabled、kws 和 routing（仅 rules 与 native_continuous），规则可选 disabled，默认 false |
| GET、POST /scripts | 列出脚本 ID、名称和版本。创建时提交 revision 和 item |
| GET、PUT、DELETE /scripts/{id} | 读写单个脚本。修改时带 item，删除时把 revision 和 if_version 放到查询参数 |
| GET /agents、GET /tts | 分别列出对话服务和声音的配置，返回 revision 和 items。每项包含 id、version、fields 和密钥引用状态 |
| GET、PUT /agents/{id} | openai、t3、claw 分别管理连接、超时、回复播报方式、音色和语速。OpenAI 使用 timeout_secs（3–120 秒），T3 Code 使用 t3_timeout，OpenClaw 使用 claw_timeout（均为 5–1800 秒）。旧 agent_timeout 在升级时作为后两项的初始值 |
| GET、PUT /tts/{id} | general 管理默认播报。speech、mlx、doubao 管理语音提供方。reply-script 管理脚本共用的播报方式、音色和语速 |
| POST /agents/{id}/test、POST /tts/{id}/test | 用已保存的设置和密钥实际测试，返回 ok 与 message。T3 Code 和 OpenClaw 只做认证握手，不创建任务；OpenAI 问答发送一次最短的对话请求；TTS 合成一句话并在音箱上播放。OpenAI 和云端 TTS 可能按次计费 |
| GET /status | 系统进程、可用内存、最近三秒是否采集到音频、当前任务、连续追问目标、最近异常和运行记录。启用 T3 Code 且能读出令牌到期时间时，`t3_expires_at` 是毫秒时间戳，否则为 null。进程存在不能证明可正常识别或播报 |
| GET /events | 最近 32 条处理事件和规则命中统计，保存在内存中，重启清空，不记录问句或回复 |
| GET /variables | references 和 services 显示已保存的引用。直接引用如 `env.ROOM`、`secrets["HA_TOKEN"]` 会列为使用处，删除前供调用方提示用户。静态扫描可能包含字符串或注释，也可能遗漏动态访问。旧局部变量优先，可在脚本页移除覆盖后保存 |

旧版 PUT /scripts 仍接受 previous 和 item。

管理接口已移除 /services 及其子路径。调用方按配置项改用 /agents 或 /tts，每项独立校验版本。PUT 提交 revision、可选的 if_version 和 fields 对象。有凭据的提供方还可以传 key_ref，空字符串解除引用。原有音箱配置文件、全量 /config 和用户语音合成接口 /api/v1/user/tts 保持兼容。

### 版本与升级

| 接口 | 用法 |
|---|---|
| GET /update | 当前版本 `version`、升级状态 `state`（idle、running、done、failed）和安装过程的最后几行 `log` |
| POST /update/check | 返回 `latest`（下载源上的版本号，可能为空）、`available` 和 `older`（下载源上的版本比当前的旧，升级会被取消）。请求体 `{"source":"auto"}`，可选 auto、gitee、github |
| POST /update | 升级到 `main` 的最新版，请求体同上。返回 202 后在后台进行，正在升级时返回 409 |

升级时程序会重启，接口会短暂连不上，稍后重新读取 `state`。

修改网页登录用 `PUT /password`，提交 current_username、current_password、username 和 password，成功返回 204。

### 示例：修改一个 Agent 的声音

通过 `PUT /api/v1/admin/agents/claw` 单独修改 OpenClaw 的回复。用 GET 返回的实际 revision 和 version 替换示例数字。

```json
{"revision":12,"if_version":8,"fields":{"claw.tts":"openai","claw.speaker":"alloy","claw.speed":1.1}}
```

将这三个字段分别设为 `null`、`""`、`null` 可恢复继承。其他 Agent 将路径中的 `claw` 和字段前缀换成 `openai` 或 `t3`。脚本共用 `/tts/reply-script` 和 `script.` 前缀。全局设置位于 `general` 的 `tts`、`default_speaker` 和 `speed` 字段。

### 密钥

配置 PUT 可提交顶层 `key_refs`，例如 `{"openai":"OPENAI_KEY","speech":"OPENAI_KEY","mlx":"MLX_KEY","doubao":"DOUBAO_KEY","t3":"T3_TOKEN","claw":"CLAW_TOKEN"}`。其中 openai 对应问答，speech 对应 OpenAI 语音，两者可共用一个密钥。省略保留，空字符串解除绑定。更改服务地址或豆包应用 ID 时必须重新指定绑定。GET 仅返回引用名称。下列 `keys` 写法仍兼容旧客户端，同一服务不能同时提交两种方式。

所有服务参数位于 settings.services。PUT 时只提交需变更的顶层 keys 对象，键名为 t3、claw、speech、mlx、doubao。省略保留，空字符串清除。GET 的 keys_set 仅列出已保存的密钥名称。更换地址或豆包应用 ID 时需要重新输入或清除相应密钥。凭据在音箱本机以明文保存。仅在可信局域网使用 HTTP 或 WS，优先使用 HTTPS 或 WSS。

## 完整配置

首次用新版页面保存后，`settings.routing` 成为规则来源。旧配置中的 T3 和 OpenClaw 指令按转问处理，默认前缀按开头匹配处理，页面将已有绑定和旧脚本转换为可编辑的规则。保存前检查每个词的目标，尤其是原先共用默认脚本的唤醒词。新规则不再使用旧 prefix、script 或服务内的 wake、prefix 决定目标。服务端根据规则生成 kws.words、services.t3.enabled 和 services.claw.enabled。

`settings.routing` 示例（最多 48 条规则、16 个脚本，每个脚本最大 16 KiB）：

```json
{
  "rules": [
    {"trigger":"wake","keyword":"你好龙虾","target":"claw","continuous":true},
    {"trigger":"once","keyword":"让龙虾","target":"claw"},
    {"trigger":"contains","keyword":"温度","target":"script:室温"},
    {"trigger":"prefix","keyword":"问小黑","target":"openai"},
    {"trigger":"exact","keyword":"检查测试结果","target":"t3"}
  ],
  "scripts": [
    {"name":"室温","error_reply":"暂时无法读取温度。","script":{"enabled":true,"env":{"BASE_URL":"http://192.168.1.100:8080"},"source":"return Math.round(http.get('/sensor').temperature) + '度';"}}
  ]
}
```

POST /api/v1/admin/routes/test 接收 routing（只含规则）、names（脚本名数组）、text 和可选 wake（唤醒词名称）。返回 hit.rule、hit.text，未命中时 hit 为 null。页面还会检查接管开关和仅检测模式。传入 follow_up（xiaoai、openai、t3 或 claw）时模拟连续追问，返回 follow_up 和 exit。新自定义唤醒优先。选择「音箱当前对话」会先获取实时追问状态，未在追问时按小爱新一轮对话匹配。

GET /api/v1/admin/config 返回下列结构（示例省略 settings.services 和顶层 keys_set，编辑时请先读取完整配置并保留这些设置）。PUT 同一路径时使用 application/json，提交完整 settings 和读到的 revision，移除只读 key_set。旧版可选顶层 api_key 为问答专用密钥，省略保留，空字符串清除。已设置密钥时，更改地址必须显式重填或清除。返回新版本的脱敏配置。

```json
{
  "revision": 0,
  "key_set": false,
  "settings": {
    "enabled": false,
    "prefix": "问小白",
    "base_url": "https://api.openai.com/v1",
    "model": "gpt-4o-mini",
    "timeout_secs": 30,
    "kws": {"enabled": false, "detect_only": true, "threshold": 0.40, "words": ["小白小白", "龙虾龙虾", "小黑小黑"]},
    "script": {"enabled": false, "origin": "", "source": ""}
  }
}
```

前缀 1–24 字符，超时 3–120 秒。地址接受 HTTPS 服务根路径或完整的 /chat/completions 端点，本机调试允许回环 HTTP。响应正文最大 64 KiB，最多朗读 300 字符。版本过期返回 409，字段验证失败返回 422。配置在工作目录以 0600 权限写入临时文件再原子替换 edge-config.json。原版 config.py 不会自动迁移。
