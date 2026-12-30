# 内置版开发说明

先读[设计概览](../docs/design/edge.md)，里面有模块表和约束。

## 构建与测试

需要 Rust 1.88、uv、curl。命令都在 `edge/` 下执行。

```sh
./prepare-kws.sh                                   # 首次：下载唤醒模型并转换
cargo +1.88.0 test --locked --features bundled-kws
cargo +1.88.0 build --locked --features bundled-kws
for t in smoke test_api test_services test_password test_update; do
  uv run --no-project --with aiohttp --with cryptography python $t.py || break
done
```

- 五个 Python 测试启动真实程序，用模拟的日志、`ubus` 和服务。它们都占用 9093 端口，**不能并行**，运行前先停掉手动启动的实例。
- `smoke.py` 有严格的时间窗口，机器很忙时取消事件的断言可能偶尔失败，先单独重跑一次再判断。
- 本机预览网页：在一个空目录里运行 `/path/to/edge/target/debug/xiaoai-bridge-edge --local-admin`，打开 <http://127.0.0.1:9093/>。设置会写在当前目录。

编译音箱用的程序，另外需要 Zig 0.13 和 libclang：

```sh
rustup target add armv7-unknown-linux-musleabihf
./build-arm.sh
```

修改 `editor/editor.js` 后，在 `editor/` 下用 Node.js 24.15+ 运行 `npm ci && npm run build`，并提交生成的两个 `.gz` 文件。

## 规则

- 代码注释用英文，网页和文档用中文。
- 新增识别、录音或播放相关的逻辑前，先看[小爱原生识别](../docs/design/native-asr.md)里记录的固件行为。单元测试通过不代表真机可用，这类改动必须在音箱上验证，并在 PR 里写明机型和固件。
- 主程序崩溃后，音箱必须能恢复成正常的小爱音箱。
- 不在日志、事件、错误信息里写识别文本、密钥或令牌。
- 设置结构要能读取旧版本的 `edge-config.json`，新字段提供默认值。
- 用户能看到的变化，同步修改 `docs/edge/`；改变了设计取舍，同步修改 `docs/design/`。

## 升级与下载源

`install.sh` 会编译进程序，网页和接口的升级运行的就是它。改它等于同时改首次安装和远程升级，并且要考虑旧版本里带的仍是旧脚本。安装包另有一份在 Gitee，由私有仓库里的定时任务同步。

## 发布

用户默认安装的是滚动版本 `edge-main`：`main` 上 `edge/` 的每次更新，测试通过后自动覆盖它。**合并到 `main` 就等于发给了用户**，改动录音、播放、启动或安装脚本时，先在真机上验证。

打正式版本：

1. 修改 `Cargo.toml` 的版本，运行 `cargo build` 更新 `Cargo.lock`。
2. 合并后打标签 `edge-v版本号` 并推送，GitHub Actions 会测试、编译并发布。
3. 版本说明由 GitHub 按合并的 PR 生成，需要时在 Release 页面上补充。

内置版的标签以 `edge-v` 开头，`v` 开头的标签属于家庭服务器版。两边版本号各自递增。GitHub 首页的 “Latest” 只给内置版的正式版本，发布说明开头的支持机型写在 `.github/workflows/edge.yml` 里，支持范围变化时修改。
