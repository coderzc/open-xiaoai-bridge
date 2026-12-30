# 让 AI 助手帮你管理音箱

仓库自带一个技能 [`xiaoai-bridge-edge`](../../edge/skills/xiaoai-bridge-edge/SKILL.md)，装给 Claude Code、Codex 等支持 Agent Skills 的助手后，可以直接让它改唤醒词和指令、配置 Agent、写脚本、查故障。

## 安装

在你的电脑上运行，按提示选择要装给哪个助手：

```sh
npx skills add coderzc/open-xiaoai-bridge --skill xiaoai-bridge-edge
```

电脑要和音箱在同一个局域网。

## 使用

1. 打开网页的「设备 → 登录与令牌」生成令牌。只想让它播报，用用户令牌；要改设置或排错，用管理员令牌。
2. 告诉助手音箱的 IP。它会给你一条命令，在终端里运行后粘贴令牌，令牌只保存在本机，不进对话。
3. 直接说要做什么，例如：
   - “加一个指令，说‘我回来了’就打开客厅灯”
   - “喊唤醒词总没反应，帮我查一下”
   - “让音箱说一句开饭了”

不用了就在网页里撤销令牌。
