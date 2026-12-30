# 安装内置版

## 前提

- 音箱型号是 **LX06**（小爱音箱 Pro）。只在固件 1.88.206 上完整验证过，其他机型见[在其他机型上试用](#在其他机型上试用)。
- 音箱已经按 [open-xiaoai 的教程](../open-xiaoai/flash.md)刷机，能用 SSH 登录。
- 音箱和你的手机、电脑在同一个局域网（IP 前三段相同）。

不需要电脑一直开着，也不需要在音箱上安装其他东西。

> 如果音箱上装过 open-xiaoai 的 Client（家庭服务器版在用），安装后它会停止运行，开机脚本会先备份，卸载时恢复。

## 安装

1. 登录音箱。把 `音箱IP` 换成实际地址：

   ```sh
   ssh -o HostKeyAlgorithms=+ssh-rsa root@音箱IP
   ```

2. 在音箱上运行：

   ```sh
   curl -fsSL https://raw.githubusercontent.com/coderzc/open-xiaoai-bridge/main/edge/install.sh | sh
   ```

   连不上 GitHub 或下载脚本很慢时，换成 Gitee 上的地址：

   ```sh
   curl -fsSL https://gitee.com/coderzc/open-xiaoai-bridge/raw/main/edge/install.sh | sh
   ```

   从 GitHub 下载可能很慢，几分钟没有新输出也是正常的，请等它跑完。

3. 看到下面的内容就是装好了：

   ```text
   安装完成：main@1a2b3c4
     网页    http://192.168.1.20:9080/
     用户名  admin
     密码    ＊＊＊＊＊＊＊＊＊＊＊＊
   ```

   密码只显示这一次，请记下来。

4. 用手机或电脑打开网页并登录。先在「Agent 提供方」填写连接信息并保存，再到「语音指令」添加唤醒词、选好交给谁，点保存。下一步看[语音指令](voice-commands.md)。

### 音箱下载不了文件

在电脑上从 [Releases](https://github.com/coderzc/open-xiaoai-bridge/releases) 下载 `xiaoai-bridge-edge-armv7` 和 `install.sh`，传到音箱再安装：

```sh
scp -O -o HostKeyAlgorithms=+ssh-rsa xiaoai-bridge-edge-armv7 install.sh root@音箱IP:/tmp/
ssh -o HostKeyAlgorithms=+ssh-rsa root@音箱IP 'cd /tmp && sh install.sh ./xiaoai-bridge-edge-armv7; rm -f /tmp/xiaoai-bridge-edge-armv7 /tmp/install.sh'
```

也可以用 `DOWNLOAD_URL` 指定自己的镜像目录，该地址下要有 `xiaoai-bridge-edge-armv7` 和 `xiaoai-bridge-edge-armv7.sha256` 两个文件。

## 版本号

网页的「设备 → 状态 → 排查信息」里能看到版本号，格式是「分支@提交」，例如 `main@1a2b3c4`，正式版是 `v0.1.0@1a2b3c4`。本地编译且有未提交改动时，后面带 `-local` 和编译时间，例如 `main@1a2b3c4-local.1230-1805`（12 月 30 日 18:05）。反馈问题时请附上它。

## 升级

在网页打开「设备 → 状态 → 版本与升级」，选择下载源，点「检查更新」。发现新版本时，网页会弹窗询问是否升级，确认后才开始安装。也可以 SSH 登录音箱重新运行一遍安装命令。两种方式都保留设置、密码和对话历史，新版本起不来时自动换回旧版。

网页升级时会显示实时日志。升级结束后，展开「上次升级记录」可以查看日志。通过 SSH 安装不会更新这条记录。

如果提示端口 9093 被占用，先停止从其他目录运行的临时版，或重启音箱后再升级。安装在默认目录的本地编译版可以正常升级。

默认装的是 `main` 分支的最新版：代码每次更新后自动测试、编译，测试通过才会发布。

小爱桥的启动逻辑在 `/data/xiaoai-bridge-edge/start.sh`，升级时会自动更新。自己的开机命令请写在 `/data/init.sh` 里。升级不会重复执行这些命令。

**从旧版首次升级时**，网页用的是旧版自带的安装脚本。要立即切换到新入口，请先备份 `/data/init.sh`，再通过 SSH 运行上面的最新版安装命令。旧版默认脚本会自动迁移。如果你修改过脚本，安装程序会保留它，请把其中原来启动小爱桥的部分替换成下面这一行，其他命令照旧保留。

```sh
sh /data/xiaoai-bridge-edge/start.sh </dev/null >/dev/null 2>&1 &
```

想固定在某个正式版本，或者最新版有问题要退回去，指定版本号：

```sh
curl -fsSL https://raw.githubusercontent.com/coderzc/open-xiaoai-bridge/main/edge/install.sh | VERSION=0.1.0 sh
```

## 下载源

安装包在 GitHub 和 Gitee 上各有一份。默认「自动」：以 GitHub 上的校验值判断哪个是最新版，优先从 Gitee 下载；Gitee 还没跟上或下载失败时改从 GitHub 下载。GitHub 连不上时只用 Gitee。

升级只会往新版本走：下载到的版本比当前的旧时会取消。想退回旧版，指定版本号、安装本地文件，或加上 `ALLOW_DOWNGRADE=1`。

用 `SOURCE` 指定来源，可选 `auto`、`gitee`、`github`：

```sh
curl -fsSL https://gitee.com/coderzc/open-xiaoai-bridge/raw/main/edge/install.sh | SOURCE=gitee sh
```

Gitee 上的版本由定时任务同步，可能比 GitHub 晚一段时间。

## 忘记密码

登录音箱后运行，会生成新密码：

```sh
curl -fsSL https://raw.githubusercontent.com/coderzc/open-xiaoai-bridge/main/edge/install.sh | sh -s -- --new-login
```

记得密码、只想换一个的话，在网页的「设备 → 登录与令牌」里修改。

## 卸载

```sh
# 恢复安装前的开机脚本，保留设置
curl -fsSL https://raw.githubusercontent.com/coderzc/open-xiaoai-bridge/main/edge/install.sh | sh -s -- --uninstall

# 同时删除全部设置
curl -fsSL https://raw.githubusercontent.com/coderzc/open-xiaoai-bridge/main/edge/install.sh | sh -s -- --uninstall --purge
```

如果你改过开机脚本，卸载会保留它，请手动移除其中启动小爱桥的命令。

## 在其他机型上试用

安装脚本遇到 LX06 以外的机型会停下。愿意试用的话加上 `FORCE=1`：

```sh
curl -fsSL https://raw.githubusercontent.com/coderzc/open-xiaoai-bridge/main/edge/install.sh | FORCE=1 sh
```

已知的限制：

- 插话打断只支持 LX06，在其他机型上不会启动。
- 屏蔽小爱自己回答的功能依赖固件，可能出现小爱和 Agent 都说话的情况。

不管成功与否，都欢迎在 [Issues](https://github.com/coderzc/open-xiaoai-bridge/issues) 里告诉我们机型、固件版本和现象。安装脚本第一行会显示前两项。

## 安装脚本改了什么

| 位置 | 内容 |
|---|---|
| `/data/xiaoai-bridge-edge/` | 程序和全部设置，权限 0700 |
| `/data/xiaoai-bridge-edge/start.sh` | 小爱桥启动脚本，随版本更新，请勿手动修改 |
| `/data/init.sh` | 开机时调用 `start.sh`，可添加自己的命令。原文件备份为 `/data/xiaoai-bridge-edge/init.client` |

不修改系统分区。
