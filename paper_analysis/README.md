# 论文工作区与版本管理

2026-11-29完成独立Git worktree配置，使用既有仓库，不新建GitHub仓库。

| 目录 | 分支 | 用途 |
|---|---|---|
| `/home/lwx` | `main` | 实现与实验；保留原有未提交修改 |
| `/home/lwx/.worktrees/paper-writing` | `paper-writing` | 论文写作、编译、提交与推送 |

仓库：[ScaNN_RabitQ_Server](https://github.com/WENxinlai/ScaNN_RabitQ_Server)；[远端论文目录](https://github.com/WENxinlai/ScaNN_RabitQ_Server/tree/paper-writing/paper_analysis)。用户已选择上述工作区路径，替代最初的`/home/lwx-paper`。后续论文修改只在新worktree进行，合并回`main`另行决定。

## 文件入口

| 文件/目录 | 用途 |
|---|---|
| [Official_VLDB_Template/main.tex](Official_VLDB_Template/main.tex) | 可编译的英文Method预览入口 |
| [Official_VLDB_Template/gpu_scann_method.tex](Official_VLDB_Template/gpu_scann_method.tex) | Method完整正文，所有小节集中在本文件 |
| [Official_VLDB_Template/METHOD_NOTES.md](Official_VLDB_Template/METHOD_NOTES.md) | 编辑取舍、参数、实现来源与复现说明 |
| [Official_VLDB_Template/template_example.tex](Official_VLDB_Template/template_example.tex) | 原始main.tex完整备份 |
| [experiment_results.md](experiment_results.md) | 实测数据、图表来源、完成状态和待补实验 |
| [version_evolution.md](version_evolution.md) | 代码、实验与论文迭代记录 |
| [PROJECT_MEMORY.md](PROJECT_MEMORY.md) | 创建论文分支时的项目记忆快照，附后续写作记录 |
| [../PROJECT_MEMORY.md](../PROJECT_MEMORY.md) | 本分支的项目记忆；两worktree的版本不会自动同步 |
| [paper_plan.md](paper_plan.md) | 全文计划，暂留为空；本轮范围仅为Method |
| [related_papers/README.md](related_papers/README.md) | 文献笔记与来源索引 |
| [skills_installation.md](skills_installation.md) | 用户指定技能的安装及来源记录 |

当前Method约950词，分为设计概览、各向异性分区、GPU融合与批量化、迭代复用。其实现依据是原工作区当前源码，包含尚未提交的版本；具体指纹在METHOD_NOTES中。论文分支的同名代码不自动代表全部实现。

## 编译与日常提交

```bash
cd /home/lwx/.worktrees/paper-writing/paper_analysis/Official_VLDB_Template
latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build main.tex
```

预览为`build/main.pdf`。保持VLDB原样式；当前匿名作者、临时题名及出版字段仅用于章节预览。

每轮先检查分支与差异，再按实际修改的文件显式暂存，例如：

```bash
cd /home/lwx/.worktrees/paper-writing
git branch --show-current
git status --short
git diff -- paper_analysis
git add -- paper_analysis/Official_VLDB_Template/gpu_scann_method.tex
git diff --cached --check
git diff --cached --stat
git commit -m "docs: refine Method rationale and verify LaTeX build"
git push origin paper-writing
```

上述示例仅暂存实际编辑的Method文件；有其他本任务文件时逐项加入。论文PDF原件、数据、索引缓存、编译产物不上传；下载的文献和资料仍可在本地阅读。Method不再拆分到`sections/`目录。

## 工作区分离核验

分离前原工作区位于`paper-writing`的`1b06bda`，论文目录没有新的已跟踪修改或未跟踪待写入文件。保存原始状态、未提交补丁和完整论文目录后，把论文分支放入独立worktree，原工作区回到`main`的`fb78f6e`。未使用强制切换、重置或丢弃修改。

原工作区146个已修改/未跟踪文件逐一核对SHA-256，保留全部内容；论文目录42个文件（含被忽略的参考资料）复制后核对。备份位于`/home/lwx/.cache/paper-worktree-migration/20261129/`，包含`state.json`、`unstaged.patch`与`paper_analysis.tar.gz`。该本地备份不上传。
