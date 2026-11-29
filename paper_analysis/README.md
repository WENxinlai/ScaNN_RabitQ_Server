# 论文工作区与版本管理

2026-11-29建立论文分支：`paper-writing`，从`main`的`fb78f6e`创建。

- 仓库：<https://github.com/WENxinlai/ScaNN_RabitQ_Server>
- 论文分支：<https://github.com/WENxinlai/ScaNN_RabitQ_Server/tree/paper-writing/paper_analysis>
- 本地工作区：`/home/lwx/paper_analysis`。

## 文件入口

| 文件/目录 | 用途 |
|---|---|
| [experiment_results.md](experiment_results.md) | 实测数据、图表来源、完成状态和待补实验 |
| [version_evolution.md](version_evolution.md) | 代码与实验迭代、接纳决定、Git提交 |
| [PROJECT_MEMORY.md](PROJECT_MEMORY.md) | 用户复制到本目录的项目记忆快照；创建分支时与根目录版本一致 |
| [../PROJECT_MEMORY.md](../PROJECT_MEMORY.md) | 持续维护的项目主记忆，后续项目变更优先更新这里 |
| [paper_plan.md](paper_plan.md) | 论文计划，目前为空，已纳入版本管理 |
| [related_papers/README.md](related_papers/README.md) | 文献笔记与来源索引 |
| [Official_VLDB_Template/main.tex](Official_VLDB_Template/main.tex) | 当前LaTeX模板/写作源文件快照 |

两份记忆文档独立保存，不会自动同步。论文目录中的副本保留建立分支时的上下文；如需更新，应说明同步日期，避免把旧快照当成最新实验状态。

## 日常提交

Git分支覆盖整个仓库。当前`/home/lwx`工作区已切换到`paper-writing`，在其中执行Git命令都属于该分支。已有实验代码的未提交修改仍保留在本地，不属于论文初始化提交；切换分支也不会自动隔离这些修改。

每轮写作先检查分支与差异，再按文件明确暂存。例如：

```bash
cd /home/lwx
git branch --show-current
git status --short
git diff -- paper_analysis
git add -- paper_analysis/paper_plan.md paper_analysis/Official_VLDB_Template/main.tex
git diff --cached --stat
git diff --cached --check
git commit -m "docs: revise paper outline and method description"
git push
```

仅在这些文件确实有修改时提交；有其他文件变更时逐项加入。保持显式暂存，避免将未完成的实验代码一起提交。完成的论文修改提交到`paper-writing`并推送其上游；合并回`main`另行决定。

忽略规则已允许论文记录、当前模板目录中的LaTeX/BibTeX/样式源文件及PNG/JPEG/SVG图；下载的论文PDF、第三方资料快照和编译中间文件继续忽略。新建其他稿件目录时需检查`git check-ignore -v <路径>`并按需放行。

## 初始化核验范围

本次保存现有文件、核对分支和暂存范围，不运行实验或修改论文正文。`main.tex`当前引用`gpu_scann_method.tex`，该文件在模板目录尚不存在；此次快照不宣称LaTeX可完整编译，后续写作时补齐该文件。
