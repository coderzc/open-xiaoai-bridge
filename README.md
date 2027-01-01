<h1 align="center">
  <img src="docs/images/logo.svg" width="40" height="40" alt="" align="top" />
  Open-XiaoAI Bridge
</h1>

<p align="center">
  <a href="https://github.com/coderzc/open-xiaoai-bridge/stargazers"><img src="https://img.shields.io/github/stars/coderzc/open-xiaoai-bridge?style=flat&logo=github&label=stars" alt="GitHub Stars" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT License" /></a>
  <a href="https://ghcr.io/coderzc/open-xiaoai-bridge"><img src="https://img.shields.io/badge/ghcr.io-open--xiaoai--bridge-2496ed?logo=docker&logoColor=white" alt="Docker Image" /></a>
  <img src="https://img.shields.io/badge/Rust-%7C_Python-dea584?logo=rust&logoColor=white" alt="Rust 和 Python" />
  <img src="https://img.shields.io/badge/%E5%B0%8F%E7%88%B1%E9%9F%B3%E7%AE%B1%20%7C%20NAS%20%7C%20Docker-4593f8" alt="运行在小爱音箱、NAS 或 Docker" />
</p>

<p align="center">
  <a href="#内置版"><img src="https://img.shields.io/badge/🎉_新功能-内置版：装进音箱就能用_|_网页设置_|_自定义唤醒词_|_连续对话_|_插话打断-f97316" alt="新功能：内置版" /></a>
</p>

<h2 align="center">让小爱音箱接上你自己的 AI</h2>

<p align="center">
  打破小爱音箱的封闭生态，接入 T3 Code、OpenClaw、OpenAI 兼容服务等。<br />
  装进音箱或跑在 NAS 上，用唤醒词叫出不同的 Agent，也可以通过 HTTP API 远程控制。
</p>

<h3 align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="docs/README.md">阅读文档 →</a>
</h3>

<p align="center">
  <a href="https://www.bilibili.com/video/BV1DHcBz1Ex7">📺 演示 ①</a> ·
  <a href="https://www.bilibili.com/video/BV1UQQSBHEvg">📺 演示 ②</a>
</p>

<p align="center">
  <img src="docs/images/edge-ui.png" width="100%" alt="内置版的手机设置页面：左边是说的话，右边是交给谁处理" />
</p>

对音箱说「小白小白」，接电话的是你的 T3 Code；说「龙虾龙虾」，换成 OpenClaw；说「小黑小黑」，换成走 OpenAI 兼容接口的 Agent harness（例如 Hermes Agent）；说「我回来了」，运行一段你写的脚本。没有交代过的话，小爱照常回答。

## 选一个版本

两个版本互相独立，装一个就行。

| | 内置版 `edge` | 家庭服务器版 `home-server` |
|---|---|---|
| 程序装在哪 | 音箱里 | NAS、小主机或电脑，需要一直开着 |
| 怎么设置 | 手机或电脑打开网页 | 修改 `config.py` |
| 支持机型 | 目前只在 **LX06** 上验证过 | [open-xiaoai](docs/open-xiaoai/repo-readme.md) 支持的机型 |
| 可接入 | T3 Code、OpenClaw、OpenAI 兼容服务、自己写的脚本 | T3 Code、OpenClaw、OpenAI 兼容服务、QwenPaw、小智 AI |
| 开始使用 | [快速开始](#内置版) | [快速开始](#家庭服务器版) |

音箱是 LX06 就选内置版，其他机型先用家庭服务器版。两个版本都要求音箱已经[刷机并开启 SSH](docs/open-xiaoai/flash.md)。

## 能做什么

- **自定义唤醒词。** 给每个 Agent 起一个名字，喊谁谁答应。
- **连续对话。** 回答完接着听，不用每句都唤醒。
- **换声音。** 用小爱原声，也可以接豆包、OpenAI 兼容语音或 MLX-Audio。
- **控制家里的设备。** 内置版可以直接在网页里写几行脚本，调用 Home Assistant 等接口。
- **开放接口。** 其他程序可以通过 HTTP 让音箱说话、播放和停止。

## 快速开始

### 内置版

SSH 登录音箱，运行：

```sh
curl -fsSL https://raw.githubusercontent.com/coderzc/open-xiaoai-bridge/main/edge/install.sh | sh
```

在国内也可以用 `https://gitee.com/coderzc/open-xiaoai-bridge/raw/main/edge/install.sh`。结束后会显示网页地址、用户名和密码。打开网页，填好 Agent 的连接信息，给它起个唤醒词就能用了。打不开 GitHub、升级和卸载见[安装文档](docs/edge/install.md)。

也可以把下面这句话发给你的 AI Agent，让它来装：

> 阅读 https://github.com/coderzc/open-xiaoai-bridge/blob/main/docs/edge/install.md ，把内置版安装到我的小爱音箱，IP 是 ＿＿＿。

### 家庭服务器版

**1. 在音箱上安装 Client。** SSH 登录音箱，把 `服务器IP` 换成运行服务端的那台机器：

```sh
mkdir -p /data/open-xiaoai
echo 'ws://服务器IP:4399' > /data/open-xiaoai/server.txt
curl -L -o /data/init.sh https://gitee.com/coderzc/open-xiaoai/raw/main/packages/client-rust/boot.sh
reboot
```

**2. 在服务器上启动服务端。** 需要 Docker。模型包约 500 MB：

```sh
mkdir open-xiaoai-bridge && cd open-xiaoai-bridge
curl -LO https://github.com/coderzc/open-xiaoai-bridge/releases/download/vad-kws-asr-models/models.zip
unzip models.zip -x '__MACOSX/*'
curl -O https://raw.githubusercontent.com/coderzc/open-xiaoai-bridge/main/home-server/config.py
curl -O https://raw.githubusercontent.com/coderzc/open-xiaoai-bridge/main/home-server/docker-compose.yml
```

**3. 填写配置并启动。** 在 `config.py` 里填要接入的服务，在 `docker-compose.yml` 里打开对应的开关（默认只开 OpenClaw），然后：

```sh
docker compose up -d
```

不用 Docker、鉴权和环境变量见[安装文档](docs/home-server/install.md)。

## 文档

Home Server 使用[豆包语音合成 3.0](https://docs.volcengine.com/docs/doubao-voice/seed-tts-3-0-http-streaming?lang=zh)：
在 [config.py](home-server/config.py) 的 `tts.doubao` 中填写 `api_key`，将 OpenClaw 的 `tts_speaker` 设为已开通的音色 ID。
`version="auto"` 默认按音色选择，`*_v3_uranus_bigtts` 使用 3.0，原有 1.0、2.0 配置不变。
使用 3.0 复刻音色时请设 `version="3.0"`（对所有豆包播报生效），在 `v3_options.voice_settings` 中可选开启 `similarity_boost`。
`stream=True` 边合成边播放；升级时需重新构建原生扩展或镜像。

- 内置版：[安装](docs/edge/install.md) · [语音指令](docs/edge/voice-commands.md) · [接入 Agent](docs/edge/agents.md) · [换声音](docs/edge/tts.md) · [写脚本](docs/edge/scripts.md) · [排错](docs/edge/troubleshooting.md)
- 家庭服务器版：[安装](docs/home-server/install.md) · [T3 Code](docs/home-server/t3-code.md) · [OpenClaw](docs/home-server/openclaw.md) · [小智 AI](docs/home-server/xiaozhi.md) · [常见问题](docs/home-server/troubleshooting.md)

[全部文档](docs/README.md)里还有接口说明和设计文档。

## 参与

最需要的帮助是在 LX06 以外的机型上试用内置版，并在 [Issues](https://github.com/coderzc/open-xiaoai-bridge/issues) 里反馈结果。改代码之前先看 [AGENTS.md](AGENTS.md)。

## 致谢与许可

本项目受 [Open-XiaoAI](https://github.com/idootop/open-xiaoai) 启发，由它的 `examples/xiaozhi/` 示例演进而来。

代码使用 [MIT](LICENSE) 许可。这是非官方项目，与小米没有任何关系，使用前请阅读[免责声明](DISCLAIMER.md)。
