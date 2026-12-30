# 脚本

脚本适合做一件明确的事：查温度、开灯、触发 Home Assistant 场景。它收到你说的话，返回一段文字给音箱播报。

在「我的脚本」新建脚本。编辑器固定函数签名 `handle(text)`，只填写函数体。`text` 为语音规则传入的字符串，全局工具 `http` 提供可选的同步请求方法。返回非空字符串或 `null`。例如，以下函数体不需要网络。

```js
return text.trim().toUpperCase();
```

写好后点「运行」试一次，再到「语音指令」里把一条指令交给它。脚本每次只运行一次，不会继续听。

## 可以用什么

语言支持见 [QuickJS-NG 文档](https://quickjs-ng.github.io/quickjs/es_features)，网页里展开「能用哪些功能」也能查到函数和限制。编辑器支持行号、JavaScript 高亮、自动配对括号、自动缩进与撤销。输入 `env.`、`text.`、`http.`、`JSON.` 或 `Math.` 会自动列出常用方法。Ctrl + 空格重新打开补全，Esc 关闭，Shift + Alt + F 格式化。触屏设备可以点选建议。补全基于常用成员和本地声明的变量名，不会执行代码或分析远程接口的返回类型。

| 功能 | 可用示例 |
|---|---|
| 字符串、正则 | `text.trim()`、`text.includes("温度")`、`text.match(/\d+/)` |
| 数学和类型转换 | `Math.round(23.6)`、`Number("12")`、`String(42)` |
| 数据结构 | `Array.isArray(data)`、`Object.keys(data)`、`new Map()`、`new Set()` |
| 时间与序列化 | `Date.now()`、`JSON.stringify(data)`、`JSON.parse(text)` |
| URL 编码 | `encodeURIComponent(text)`、`decodeURIComponent(text)` |
| 脚本环境变量 | `env.ROOM`、`Number(env.LIMIT)` |
| 内置 HTTP 工具 | `http.get("https://example.com/status")`、`http.post(env.API_URL, {on: true})` |

脚本运行在音箱的 QuickJS-NG 中。没有 npm 包加载器、require、浏览器 DOM、fetch 或 Node.js API。请仅使用同步代码。标准内置对象可查阅 [MDN JavaScript 参考](https://developer.mozilla.org/zh-CN/docs/Web/JavaScript/Reference/Global_Objects)，具体支持情况以音箱的「运行」为准。

## 变量与密钥

打开「变量与密钥」，也可以从我的脚本点击「管理变量」。点击「添加变量」，填写名称和值，保存令牌时勾选「机密」。点击「确认」立即写入音箱，对所有脚本生效，不提交其他页面的草稿。普通变量最多 32 个，密钥最多 8 个。输入 `env.` 或 `secrets.` 自动补全。只让可信的人登录网页，所有脚本都能读取全局密钥。

`GET /api/v1/admin/variables` 返回独立的 revision、普通变量映射 env 和密钥名称列表 secrets。`PUT /api/v1/admin/variables` 一次操作一个条目，例如 `{"revision":0,"name":"ROOM","secret":false,"value":"客厅"}`。替换时提供新值，删除时省略 value 并传入 `"delete":true`。版本过期返回 409，重新打开变量页面获取最新版本。主配置更新不会覆盖全局变量。

```js
const data = http.get(env.API_URL, {
    Authorization: "Bearer " + secrets.TOKEN
});
return data.message;
```

POST 可以写成 `http.post(env.API_URL, {room: 1}, {"X-API-Key": secrets.TOKEN})`。请求头对象支持 Authorization 和 X- 开头的字符串字段。也可以在请求体中直接使用密钥。脚本可以将密钥发送到任意地址，包括运行测试时。仅运行可信脚本，使用可信 HTTPS 接口，避免把密钥拼入 URL 或返回内容。

保存后密钥随配置以明文写入音箱的 `edge-config.json`（0600），重启后自动加载。root 和持有配置备份的人可以读取。配置 API 不回显密钥值。保存后输入框为空，显示「已保存。输入新值即可替换。」取消替换会保留原值。确认删除会立即清除。开发者工具能看到提交时发送的新值。能编辑和运行脚本的人也可以读取密钥，只向可信用户开放管理页面。更改脚本名或密钥名后需重新填写。

旧版绑定接口的密钥仍使用 `http.get(url, "TOKEN")` 或 `http.post(url, data, "TOKEN")`，不会出现在 `secrets` 中。旧配置首次加载时，普通变量和无绑定密钥自动共享，下一次写入时落盘。同名不同值、旧接口绑定或合并超出容量时保留脚本局部配置，局部值优先，可通过原配置 API 管理。

## 地址与环境变量

可以直接写完整 URL，同一个脚本可以访问多个服务，无需单独配置地址。

```js
const data = http.get("http://192.168.1.100:8080/sensor");
return Math.round(data.temperature) + "度";
```

在「变量与密钥」中点击「添加变量」，保持「机密」未勾选，例如设置 ROOM 为「客厅」、BASE_URL 为 `http://192.168.1.100:8080`。输入 `env.` 可自动补全。全局 `env` 是只读字符串映射，未设置的变量为 undefined。不会读取系统环境。变量名区分大小写，最多 64 个英文字母、数字或下划线，不以数字开头。最多 32 个普通变量，每个值最多 4 KiB。配置 API 会回显变量，文件也会明文保存，请勿存放密钥。

保留变量 BASE_URL 可为以 / 开头的请求提供地址前缀，支持路径前缀，不含账号、查询参数或片段。旧版 origin 兼容映射为 BASE_URL，显式设置的 BASE_URL 优先。完整 URL 不受该前缀限制。

```js
if (text.includes("温度")) {
    const data = http.get("/sensor");
    return "室温" + Math.round(data.temperature) + "度";
}
if (text === "打开客厅灯") {
    const data = http.post("/lights", { room: env.ROOM, on: true });
    return data?.ok ? "灯已打开" : "开灯失败";
}
return null;
```

输入「室内温度是多少」并点击「运行」，音箱会实际调用 /sensor 并显示函数返回值。测试会执行真实操作，包括控制设备。在语音指令中添加「包含 温度」，选择这个脚本，开启接管并保存。对音箱说「小爱同学，室内温度是多少」。

- 脚本使用 QuickJS-NG，每轮独立运行。返回非空字符串直接播报，返回 null 正常结束，不播报也不转交模型。旧版 fallback 设置会被忽略。异常、超时或返回值无效时，按脚本的 error_reply 播报，留空则静默。测试时显示错误原因，不播报。可用 try/catch 处理预期异常，返回自定义提示或 null。仅支持同步函数体，不提供 Node.js、文件、命令执行或浏览器 API。
- http.get(url) 和 http.post(url, data) 同步返回解析后的 JSON，空响应为 null。只允许 HTTP(S)，不跟随重定向，不附带模型密钥。不要使用语音原文决定请求主机，拼接查询参数时使用 encodeURIComponent。请求失败抛出异常。只运行可信脚本，源码会随配置返回，勿在脚本内保存凭据。HTTP 明文仅建议在可信局域网使用。
- 单次运行最多 4 次请求，单次 HTTP 超时默认 3 秒，可通过 script.http_timeout_secs 配置为 1–20 秒。测试与语音执行的总预算为该值加 1 秒。sleep(ms) 等待指定毫秒，取消或剩余预算不足时返回 false。脚本和 POST 正文各限 16 KiB，响应限 64 KiB。每次执行的 JS 堆上限 2 MiB、栈上限 256 KiB，不包含 Rust 和网络开销。脚本在单独工作线程串行执行。取消无法撤销对端已执行的操作。
- POST /api/v1/admin/script/test 接收 JSON `{"script":{"enabled":true,"origin":"","source":"return text.toUpperCase()"},"text":"ok"}`，返回 `{"reply":"OK"}`。测试使用当前提交的函数体和真实 HTTP，不会转给模型、保存配置或播报。旧版 mock 字段会被拒绝。旧配置缺少 script 时默认关闭。PUT 提交完整 settings 时请保留 script 字段。
