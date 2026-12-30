# 内置版

把小爱桥直接装进小爱音箱里运行，用网页设置。目前只在 LX06 上验证过。

<p align="center">
  <img src="../docs/images/edge-ui.png" width="100%" alt="内置版的手机页面：语音指令、Agent 提供方和设备状态" />
</p>

## 为什么要做它

原来的[家庭服务器版](../home-server/README.md)，音箱只负责收音和播放，识别唤醒词、分发指令都在另一台机器上完成：

```mermaid
flowchart LR
    subgraph before["家庭服务器版"]
        A["小爱音箱<br/>Client"] <-->|"麦克风和扬声器音频"| B["NAS 或电脑<br/>唤醒词、识别、分发"] <--> C["Agent"]
    end
    subgraph after["内置版"]
        D["小爱音箱<br/>唤醒词、分发"] <--> E["Agent"]
    end
```

这样用起来有几件麻烦事：

- **得有一台一直开着的机器。** 它关机或断网，音箱就只剩原来的小爱。
- **安装步骤多。** 音箱装 Client，服务器装服务、下载约 500 MB 的模型。
- **改设置要改代码。** 加一个唤醒词，要编辑 `config.py` 再重启。

内置版把这些都搬进了音箱：

- **不需要中间那台机器。** 插上电就能用。
- **一条命令安装**，升级也是这一条。
- **在手机上改设置。** 说什么、交给谁，改完下一句话就生效。
- **占用很小。** 一个约 5 MB 的程序。语音识别借用小爱自己的，本地只识别唤醒词。

## 两个版本的方向

- **内置版是真正意义上的小爱桥。** 只做一件事：把小爱音箱接到你的 AI 上，装进音箱就能用。
- **[家庭服务器版](../home-server/README.md)今后将往家庭 AI 中枢发展。** 它跑在一直开着的机器上，适合承担音箱之外的事情。

## 开始使用

SSH 登录音箱，运行：

```sh
curl -fsSL https://raw.githubusercontent.com/coderzc/open-xiaoai-bridge/main/edge/install.sh | sh
```

- [安装文档](../docs/edge/install.md)
- [全部用户文档](../docs/README.md)

## 参与开发

- [AGENTS.md](AGENTS.md)：构建、测试和发布
- [设计概览](../docs/design/edge.md)：模块和取舍
