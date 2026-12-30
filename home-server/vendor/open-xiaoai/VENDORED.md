# Vendored: open-xiaoai

本目录是 [coderzc/open-xiaoai](https://github.com/coderzc/open-xiaoai)（[idootop/open-xiaoai](https://github.com/idootop/open-xiaoai) 的 fork，上游已归档）中 `packages/client-rust/` 的 vendor 副本，供 `native/` 的 PyO3 扩展以 path 依赖使用，使构建不依赖外部 git 仓库。

- 来源提交：`14e1034ba75698be7d3f331b9822b7043deaf032`（fork main，2026-04-01）
- vendor 日期：2026-12-30
- 全部文件按 git blob SHA 逐一校验过，唯一的改动：`Cargo.toml` 删掉了 `[workspace.metadata.cross...]` 一节（保留该节会让 cargo 把本目录当成第二个 workspace root，与 `home-server` 的 workspace 冲突；它只影响用 `cross` 独立编译音箱 client 二进制时选择 Docker 镜像，对本仓库的构建无影响）
- 本目录的 `Cargo.lock` 随源码一起纳入版本管理（仓库根 .gitignore 对 `Cargo.lock` 的忽略规则为它加了例外）

更新方法：用新提交的 `packages/client-rust/` 整体替换本目录（保留本文件），重新校验文件内容，然后在 `home-server/` 下重新构建。