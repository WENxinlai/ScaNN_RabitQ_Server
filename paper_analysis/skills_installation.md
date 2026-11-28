# 论文写作技能安装记录

安装日期：2026-11-28。安装位置：`/home/lwx/.codex/skills/`。使用 Codex 自带 `skill-installer` 的 `install-skill-from-github.py`，以固定 Git 提交下载指定技能目录。

| 用户指定仓库 | 固定提交 | 已安装技能 |
|---|---|---|
| [academic-research-skills](https://github.com/Imbad0202/academic-research-skills) | `ecb16f0d1cdb9e2659272a9bacee72cf2fab9bba` | `deep-research`、`academic-paper`、`academic-paper-reviewer`、`academic-pipeline`、`sr-screener` |
| [anti-defensive-writing-Skill](https://github.com/Adkid-Zephyr/anti-defensive-writing-Skill) | `e65bd9d8bf8ed8b9af809e5aff8237d76370876d` | `anti-defensive-writing`、`anti-defensive-writing-en` |

学术套件同时补齐相同提交的 `shared/`、`scripts/`、`docs/` 及模式、许可等元数据，供技能间引用。此次为 **Codex 本地 skill 安装**；未注册该仓库的 Claude 插件 hooks，未运行其跨模型验证服务或安装全部 Python 可选依赖。已检查七个 `SKILL.md` 的存在、非空和 frontmatter，以及共享协议与脚本引用路径。未宣称整个研究到投稿流水线均已运行验收。

新技能在下一轮可自动识别。本轮已直接读取 `deep-research/SKILL.md`，采用其 WHY/HOW/WHAT 紧凑阅读框架完成已有文献笔记；按用户要求保留 motivation、idea/contribution、experiment 与原文定位，没有启动系统综述或论文全文写作流程。

反防御性写作技能已安装并阅读。本轮产物是文献事实笔记，优先满足“严格基于原文”的要求；后续组织论文叙事时可使用其主张与证据聚焦原则，仍须保留影响结论解释的实验条件与适用范围。

本地安装文件位于项目版本管理范围外；Git 只保存本记录，不上传整个技能目录。固定来源与七个入口文件的 SHA-256 另记录在 `related_papers/SOURCES.json` 的 `skills` 字段。
