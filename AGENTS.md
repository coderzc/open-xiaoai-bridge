# AGENTS.md

本仓库有两个互相独立的程序，用途相同，没有共用代码。先确定任务属于哪一个，再读对应的说明：

| 目录 | 是什么 | 开发说明 |
|---|---|---|
| `edge/` | 内置版。Rust，直接运行在小爱音箱里，用网页设置 | [edge/AGENTS.md](edge/AGENTS.md) |
| `home-server/` | 家庭服务器版。Python 加 Rust 扩展，运行在 NAS 或电脑上，用 `config.py` 设置 | [home-server/AGENTS.md](home-server/AGENTS.md) |
| `docs/` | 两个版本的用户文档，以及 `docs/design/` 设计文档 | [docs/README.md](docs/README.md) |

- 用户要**安装或使用**：读 `docs/edge/` 或 `docs/home-server/`，不需要读源码。音箱是 LX06 时推荐内置版，其他机型推荐家庭服务器版。
- 用户要**修改代码**：命令在各自目录下执行，不要在仓库根目录运行 `cargo` 或 `uv`。

## 文档

- `README.md` 只介绍项目和入口，不放配置细节。
- 用户文档一篇讲一件事，写操作和结果，不解释实现。实现和取舍写到 `docs/design/`。
- 新增文档时在 `docs/README.md` 加一行。

## 提交

使用 Conventional Commits，英文，scope 用 `edge`、`home-server`、`docs` 等，例如 `fix(edge): keep login after update`。
