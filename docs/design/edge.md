# 内置版概览

一个静态链接的 ARMv7 程序，约 5.5 MB，常驻内存数 MB，不依赖 Python、Node 或其他运行库。面向修改代码的人，使用方法见[用户文档](../README.md)。

## 约束

所有取舍都来自这几条：

- LX06 总内存约 115 MB，空闲三四十 MB，没有交换空间；`/data` 只有 13 MB。放不下本地语音识别模型，Sherpa-ONNX 加载时会触发 OOM。
- 固件不能改，只能利用它留下的接口：日志文件、`ubus`、`usock`、ALSA。
- 程序崩溃时，音箱必须还是一台正常的小爱音箱。

所以识别用小爱原生的，唤醒词用小模型，其余逻辑都放在一个程序里。

## 一句话怎么走

```text
小爱同学 + 指令 ─┐
                 ├─ 小爱原生识别 ─ instruction.log ─ voice.rs ─ routing.rs ─┬─ openai / t3.rs / claw.rs ─┐
自定义唤醒词 ────┘                                    │                      ├─ script.rs（QuickJS）──────┼─ tts.rs ─ 播放
（kws.rs 本地识别，再静默唤醒小爱）                    └─ mute.rs 拦住小爱   └─ 都不匹配：小爱自己回答     ┘
```

1. `voice.rs` 跟踪 `/tmp/mico_aivs_lab/instruction.log`，拿到最终识别文本。
2. `routing.rs` 决定交给谁。命中后由 `mute.rs` 拦住小爱自己的回答。
3. 请求 Agent 或运行脚本。
4. `tts.rs` 合成并播放，连续对话时播完后重新唤醒小爱。

## 模块

| 文件 | 职责 |
|---|---|
| `main.rs` | 配置结构、保存、HTTP 路由、启动 |
| `voice.rs` | 对话状态机：识别事件、连续对话、等待窗口、超时 |
| `routing.rs` | 规则匹配 |
| `kws.rs`、`fsmn.rs` | 自定义唤醒词，见[设计](wake-word.md) |
| `mute.rs`、`asr.rs` | 拦住小爱的回答，见[设计](native-asr.md) |
| `barge.rs`、`aec.rs` | 插话打断，见[设计](barge-in.md) |
| `t3.rs`、`claw.rs` | Agent 客户端。OpenAI 问答在 `voice.rs` 的 `answer` |
| `tts.rs`、`cue.rs` | 语音合成与播放、提示音 |
| `script.rs`、`http.js` | QuickJS 运行环境 |
| `services.rs`、`catalog.rs` | Agent 和 TTS 的设置、接口和连接测试 |
| `sections.rs`、`variables.rs`、`secrets.rs` | 分项保存、变量与密钥 |
| `lan.rs`、`tokens.rs`、`user.rs` | 局域网登录、接口令牌、用户接口 |
| `storage.rs`、`history.rs`、`status.rs` | 原子写文件、对话历史、状态与事件 |

`index.html` 是整个网页，编译时嵌入程序，没有构建步骤。脚本编辑器单独打包在 `editor/`。

## 开机脚本

安装和卸载用 `cmp` 逐字节比对当前和历史默认脚本。修改模板时保留旧版供识别。比对通过管道完成，内容相同时无需在 `/data` 写临时文件。升级、回滚和重置密码直接用内置模板启动主程序，避免重复执行用户添加的开机命令。网页升级运行的是当前程序内置的安装脚本，新逻辑从换版后的下一次网页升级起生效。

## 几个决定

- **密钥明文保存。** LX06 没有找到第三方程序能用的安全存储（unifykeys 只有出厂条目，没有 TPM 或 TEE 接口），在同一块闪存上加密等于把钥匙和锁放在一起。用 0600 权限和不回显代替。
- **默认 HTTP。** 自签名证书会让手机浏览器每次警告，证书又和 IP 绑定。默认 HTTP 加密码并限制同网段，需要的人再启用 HTTPS。
- **程序自己认地址。** 没有固定 IP 时监听所有接口，但只处理目标是私有地址、来源在同一 /24、`Host` 与该地址一致的连接。最后一条用来防 DNS 重绑定。
- **每项设置有自己的版本号。** 多个页面同时修改时，过期的写入返回 409，不会互相覆盖。
- **每个请求单独连接 Agent。** 不维持长连接，省内存，也不用处理断线重连。
- **系统日志只记事件，不记识别文本。**
