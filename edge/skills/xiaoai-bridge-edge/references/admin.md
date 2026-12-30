# 管理接口

需要管理员令牌。下面的路径都相对于 `/api/v1/admin`。`$BASE` 和令牌文件见 [SKILL.md](../SKILL.md)，先定义：

```sh
api() { curl -sS -m 40 -w '\nHTTP %{http_code}\n' -H @"$HOME/.config/xiaoai-bridge-edge/auth" -H 'Accept: application/json' -H 'Content-Type: application/json' "$@"; }
A=$BASE/api/v1/admin
```

每次 Shell 调用相互独立时，把这两行和命令写在一起。`-w` 会在正文后追加一行状态码，用 `jq` 处理时去掉它。

## 版本号规则

写入都要带读到的 `revision`。修改单个配置项时再带 `if_version`（该项 GET 返回的 `version`），这样别处改了其他项也不会冲突。返回 409 时重新读取，在新内容上重做修改，不要只换版本号重发。

变量和令牌各有独立的 `revision`，不要和配置的混用。

加了 `Accept: application/json`，错误会返回 `error.code`、`message`、`field`，规则错误还有 `index`（从 0 开始）。

优先用下面的分项接口。全量 `PUT /config` 会覆盖所有设置，一般用不到。

## 唤醒词和语音指令

`GET /routing` 返回 `revision`、`version`、`enabled`（总开关）、`kws`、`routing`（`rules` 和 `native_continuous`）。`PUT /routing` 要整体提交，所以读出来改，再把 `version` 换成 `if_version`：

```sh
api "$A/routing" | sed '$d' |
  jq '{revision, if_version: .version, enabled, kws, routing}
      | .routing.rules += [{"trigger":"once","keyword":"让龙虾","target":"claw"}]' > routing.json
api -X PUT --data-binary @routing.json "$A/routing"
```

`kws` 和 `routing` 里没打算改的字段原样带回。

`routing` 是 `null` 表示刚装好或还是旧版配置，这时指令和脚本的写入接口都返回 422。请用户先在网页的「语音指令」保存一次（页面会把默认和旧版指令转成规则），再继续。

规则字段：`trigger`、`keyword`、`target`，可选 `continuous`（回答完继续听）、`disabled`。

| `trigger` | 含义 | 可用的 `target` |
|---|---|---|
| `wake` | 直接喊的唤醒词 | 全部 |
| `once` | 「小爱同学，让…」传话，只转发后半句 | `openai`、`t3`、`claw` |
| `exact`、`prefix`、`contains`、`regex` | 整句、开头、包含、正则，转发整句 | 全部 |

`target` 是 `openai`、`t3`、`claw`、`xiaoai` 或 `script:脚本名`。

- 最多 48 条。从上到下先匹配到的生效，传话优先于其他指令。
- 唤醒词最多 8 个，每个 2–12 个汉字；多音字读错时写成 `显示词=同音字`。`kws.words` 由服务端按规则生成。
- 唤醒词要生效，需要 `enabled` 和 `kws.enabled` 为 `true`、`kws.detect_only` 为 `false`。
- `kws.threshold` 0.05–0.95，越小越容易唤醒。

规则指向的 Agent 要先填好连接信息（见下文），否则返回 422，`field` 为 `endpoint`。

保存前可以试匹配，不会执行任何动作：

```sh
jq '{routing: {rules: .routing.rules}, names: ["室温"], text: "让龙虾查一下温度"}' routing.json |
  api -X POST --data-binary @- "$A/routes/test"
```

`names` 填规则里引用的脚本名。模拟唤醒后的那句话加 `"wake":"唤醒词"`。`hit` 为 `null` 表示交给小爱原生。

## Agent 和语音合成

- `GET /agents`：`openai`、`t3`、`claw`。
- `GET /tts`：`general`（默认声音）、`speech`（OpenAI 语音）、`mlx`、`doubao`、`reply-script`（脚本播报）。

每项返回 `fields`、`revision`、`version`、`key_ref`、`key_set`。修改时只提交要改的字段：

```sh
api -X PUT -d '{"revision":12,"if_version":8,"fields":{"claw.speed":1.1}}' "$A/agents/claw"
```

字段名以 GET 返回的为准。`*.speaker`、`*.speed`、`*.tts` 分别传 `""`、`null`、`null` 恢复跟随默认。地址要让音箱能访问到，`127.0.0.1` 指音箱自己；改了地址要同时传 `key_ref`。

`POST /agents/{id}/test`、`POST /tts/{id}/test` 用**已保存**的设置测试，返回 `ok` 和 `message`。

`DELETE /agents/openai/history` 清空问答历史。

## 密钥和变量

`GET /variables` 返回独立的 `revision`、`env`、`secrets`（只有名称）、`references`（哪些脚本在用）、`services`（哪些服务引用了哪个密钥）。`PUT /variables` 一次改一项：

```sh
api -X PUT -d '{"revision":0,"name":"ROOM","secret":false,"value":"客厅"}' "$A/variables"
```

删除时不传 `value`，传 `"delete":true`，删除前把使用处告诉用户。

密钥值不要经过对话或命令行参数。请用户在网页「脚本 → 变量与密钥」里填，你只负责用 `key_ref` 引用密钥名。

## 脚本

| 请求 | 说明 |
|---|---|
| `GET /scripts` | ID、名称、版本 |
| `GET /scripts/{id}` | `item`：`id`、`name`、`script`、`error_reply` |
| `POST /scripts` | `{"revision":…,"item":{"name":…,"script":{"enabled":true,"source":…},"error_reply":…}}` |
| `PUT /scripts/{id}` | `{"revision":…,"if_version":…,"item":…}`，在读到的 `item` 上改 |
| `DELETE /scripts/{id}?revision=…&if_version=…` | 要先删掉引用它的规则 |

`source` 是函数 `handle(text)` 的函数体，返回非空字符串（播报）或 `null`（静默）。运行在 QuickJS 里，只能写同步代码，没有 `require`、`fetch`、Node.js API。可用 `env.名称`、`secrets.名称`、`http.get(url, headers)`、`http.post(url, data, headers)`，单次最多 4 个请求。源码和请求体各限 16 KiB，最多 16 个脚本。

`POST /script/test` 接收 `{"name":脚本名,"script":{…},"text":…}`，返回 `reply`。请求是真实发出的。

## 令牌和网页密码

- `GET /tokens`：`revision`，以及 `admin`、`user` 是否已启用。
- `PUT /tokens`：`{"revision":0,"role":"user","revoke":false}`。生成时返回一次 `token`，要直接写进文件，不能出现在输出里。
- `PUT /password`：请让用户在网页上改。

## 升级音箱上的程序

升级会让语音功能中断几十秒，用户明确要求了才做。

```sh
api "$A/update"                                                   # 当前版本和状态
api -X POST -d '{"source":"auto"}' "$A/update/check"              # 有没有新版本
api -X POST -d '{"source":"auto"}' "$A/update"                    # 开始升级
```

`source` 可选 `auto`、`gitee`、`github`。检查结果里 `older` 为 `true` 表示下载源上的版本比当前的旧，不要发起升级。开始后每隔几秒读一次 `GET /update`，程序重启期间会连不上，继续重试。`state` 为 `done` 且 `version` 变了才算升级成功；`failed` 时看 `log`，原版本仍在使用。下载可能要几分钟。返回 404 说明音箱上的版本还没有这个功能，让用户 SSH 重跑一次安装命令。
