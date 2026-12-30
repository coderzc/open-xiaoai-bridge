# 安全

## 谁能访问

- 网页只接受同一局域网（IP 前三段相同）的连接，需要用户名和密码。
- **默认使用 HTTP，密码和设置在局域网里不加密传输。** 只在可信的家庭网络使用，不要用和其他账号一样的密码，不要做端口映射。
- 音箱本机的 9093 端口也要登录。
- 语音不验证说话人身份。能对音箱说话的人，都能用你配置的指令。

## 数据存在哪

都在音箱的 `/data/xiaoai-bridge-edge/`，只有 root 能读：

| 文件 | 内容 |
|---|---|
| `edge-config.json` | 全部设置，**密钥是明文** |
| `lan.json` | 网页密码的摘要，启用 HTTPS 后还有证书和私钥 |
| `api-tokens.json` | 接口令牌的摘要 |
| `openai-history.json` | OpenAI 问答的对话历史，明文 |
| `openclaw-device.pk8` | OpenClaw 设备身份私钥 |
| `t3-threads.json` | T3 Code 线程记录 |

能用 SSH 登录音箱的人就能读到这些内容。刷机固件的默认密码是公开的，请改掉。备份这个目录时也要当作密码来保管。

## 什么会发到外面

- 你说的话由小爱原生识别，和平时使用一样会经过小米服务器。
- 自定义唤醒词在本地识别，录音不保存、不上传。
- 识别出的文字只发给对应的 Agent 或脚本，回答的文字会发给你选的语音服务。
- 系统日志里只记录事件，不记录你说的内容。

## 启用 HTTPS

需要一台装有 Python 3 和 OpenSSL 3 的电脑。

1. 给音箱设置固定 IP，因为证书和 IP 绑定。
2. 在电脑上新建一个空目录，进入后运行（`setup-lan.py` 在仓库的 `edge/` 目录）：

   ```sh
   python3 /path/to/edge/setup-lan.py 音箱IP
   ```

   会生成 `lan.json`、`access.txt`（新的用户名、密码和证书指纹）和 `speaker.pem`。
3. 把 `lan.json` 传到音箱并重启服务，网页密码会换成 `access.txt` 里的：

   ```sh
   scp -O -o HostKeyAlgorithms=+ssh-rsa lan.json root@音箱IP:/data/xiaoai-bridge-edge/
   ssh -o HostKeyAlgorithms=+ssh-rsa root@音箱IP 'chmod 600 /data/xiaoai-bridge-edge/lan.json; reboot'
   ```

4. 打开 `https://音箱IP:9443/`。证书是自签名的，首次访问时核对指纹。

启用后 HTTP 会关闭。想两个都保留，在音箱上执行 `touch /data/xiaoai-bridge-edge/lan-http.enabled` 再重启。证书有效期一年，到期后重做一遍。
