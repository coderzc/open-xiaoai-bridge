# 安装家庭服务器版

程序运行在电脑、NAS 或小主机上，通过音箱里的 Client 收发声音。

## 前置步骤

1. **🔧 刷机** — 更新小爱音箱固件，开启 SSH
   - [刷机教程](https://github.com/idootop/open-xiaoai/blob/main/docs/flash.md)
2. **🛠️ 音箱补丁程序安装 Client** — 在音箱上运行 Rust Client 端
   - [补丁程序安装教程](https://github.com/coderzc/open-xiaoai/blob/main/packages/client-rust/README.md)

## 模型文件

如果你启用小智 AI，或 OpenClaw / OpenAI 兼容服务 / QwenPaw 连续对话使用 `local_asr`，需要下载 `VAD + KWS + ASR` 模型文件。

如果 OpenClaw / OpenAI 兼容服务 / QwenPaw 连续对话使用 `xiaoai_asr`，只需要 `VAD + KWS`，不需要本地 ASR 模型。

1. 从 [releases](https://github.com/coderzc/open-xiaoai-bridge/releases/tag/vad-kws-asr-models) 下载模型压缩包
2. 解压模型文件（路径见下方具体部署方式）

## Docker Compose（推荐）

模型文件解压到 `./models` 目录，然后下载配置并启动：

```bash
# 下载配置文件
curl -O https://raw.githubusercontent.com/coderzc/open-xiaoai-bridge/main/home-server/config.py
curl -O https://raw.githubusercontent.com/coderzc/open-xiaoai-bridge/main/home-server/docker-compose.yml

# 按需修改 config.py 和 docker-compose.yml，然后启动
docker compose up -d
```

> **💡 国内镜像加速**：如果拉取镜像太慢，可将 `docker-compose.yml` 中的镜像改为：
> ```yaml
> image: ghcr.nju.edu.cn/coderzc/open-xiaoai-bridge:latest
> ```

> **💡 容器访问宿主机服务**：如果需要让容器访问宿主机上的 OpenClaw / QwenPaw，请查看 [Docker 常见问题](troubleshooting.md#docker)。

`docker-compose.yml` 已包含模型目录挂载：

```yaml
volumes:
  - ./models:/app/core/models
```

## 本地编译

模型文件解压到 `core/models/` 目录，然后克隆仓库并启动：

```bash
git clone https://github.com/coderzc/open-xiaoai-bridge.git
cd open-xiaoai-bridge/home-server

# 依赖: uv, Rust
# Linux 还需要: pkg-config, patchelf

# 启动（按需设置环境变量）
API_SERVER_ENABLE=1 XIAOZHI_ENABLE=1 OPENCLAW_ENABLE=1 OPENAI_ENABLE=1 QWENPAW_ENABLE=1 T3_ENABLE=1 ./scripts/start.sh

# 启用 Client 鉴权（需与音箱端 token 一致）
OPEN_XIAOAI_TOKEN=your-secret-token API_SERVER_ENABLE=1 ./scripts/start.sh
```

## 环境变量

| 变量                   | 说明            | 默认值           |
| -------------------- | ------------- | ------------- |
| `XIAOZHI_ENABLE`     | 启用小智 AI     | 禁用            |
| `OPENCLAW_ENABLE`    | 启用 OpenClaw | 禁用            |
| `OPENAI_ENABLE` | 启用 OpenAI 兼容服务 | 禁用        |
| `QWENPAW_ENABLE` | 启用 QwenPaw | 禁用        |
| `T3_ENABLE` | 启用 T3 Code 语音指令 | 禁用        |
| `API_SERVER_ENABLE`  | 启用 HTTP API | 禁用            |
| `AUDIO_INPUT_ENABLE` | 启用音频输入（关闭后小智/KWS/local\_asr不可用） | 启用            |
| `API_SERVER_HOST`    | API 监听地址    | `127.0.0.1`   |
| `API_SERVER_PORT`    | API 监听端口    | `9092`        |
| `OPEN_XIAOAI_TOKEN`  | Client 鉴权 token，设置后仅持有相同 token 的 Client 才能连接 | 不鉴权 |
| `CONFIG_PATH`        | 自定义配置文件路径   | `./config.py` |
| `LOGLEVEL`           | 日志级别        | `INFO`        |

## 从旧目录升级

2026 年底起，源码从仓库根目录移到了 `home-server/`。

- **使用 Docker**：不受影响，镜像名、端口和挂载目录都没有变。
- **从源码运行**：先停掉程序并备份 `config.py`，更新后把不在 git 里的文件移过去：

  ```bash
  cp config.py ~/config.py.bak
  git stash push config.py   # 没有改过 config.py 就跳过
  git pull
  mv core/models home-server/core/models
  cp ~/config.py.bak home-server/config.py
  cd home-server && ./scripts/start.sh
  ```

  如果 `openclaw.identity_path` 用了仓库里的相对路径，把那个文件也移过去，否则 OpenClaw 需要重新批准设备。
