# open-xiaoai 存档

[open-xiaoai](https://github.com/idootop/open-xiaoai) 是本项目的前身，上游仓库已归档（2026-04 停止维护）。本目录保存了本仓库文档引用到的上游资料副本，防止上游仓库不可访问后文档失效。

| 副本 | 原始位置 | 说明 |
|---|---|---|
| [刷机教程](flash.md) | idootop/open-xiaoai `docs/flash.md` | README 和两个安装文档引用 |
| [补丁固件](client-patch.md) | idootop/open-xiaoai `packages/client-patch/README.md` | 刷机教程引用，含固件下载和制作方法 |
| [macOS 刷机工具](flash-tool.md) | idootop/open-xiaoai `packages/flash-tool/README.md` | 刷机教程引用 |
| [Client 补丁说明](client-rust.md) | coderzc/open-xiaoai `packages/client-rust/README.md` | 带本仓库补丁的版本，家庭服务器安装文档引用 |
| [TTS 打断讨论](issue-36.md) | idootop/open-xiaoai issue #36 | 小爱 TTS 打断方案讨论 |
| [仓库 README](repo-readme.md) | idootop/open-xiaoai `README.md` | 支持机型和项目介绍 |
| [用户协议](agreement.md) | idootop/open-xiaoai `agreement.md` | 上游 README 引用 |

快照信息：

- idootop/open-xiaoai（已归档）`main` @ `bc3396c`，2026-12-30 复制
- coderzc/open-xiaoai（fork，未归档）`main` @ `14e1034`，2026-12-30 复制

每份副本顶部有来源标注。除把相对链接调整为指向本目录副本外，内容未改动。补丁固件二进制文件不在这里，下载见[仓库 README](repo-readme.md) 中的 Releases 链接。

`open-xiaoai` crate 的源码（家庭服务器版构建依赖）已 vendor 到 [home-server/vendor/open-xiaoai/](../../home-server/vendor/open-xiaoai/)，构建不再访问外部 git 仓库，来源和更新方法见该目录的 `VENDORED.md`。