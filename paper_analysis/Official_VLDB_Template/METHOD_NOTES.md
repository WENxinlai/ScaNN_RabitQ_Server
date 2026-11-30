# ScaNN-GPU Method：编辑说明与实现核对

日期：2026-11-29。范围：用户指定的分区构建模块简版，英文正文约950词，非完整论文或投稿终稿。入口为 [main.tex](main.tex)，章节入口为 [gpu_scann_method.tex](gpu_scann_method.tex)。未新增实验结果。

## 文件结构与编译

| 文件 | 内容 |
|---|---|
| [gpu_scann_method.tex](gpu_scann_method.tex) | 完整Method：概览、各向异性分区、GPU执行与迭代复用；保留文件内小节标题 |
| [references.bib](references.bib) | 本节引用的两篇文献 |
| [template_example.tex](template_example.tex) | 修改前main.tex的完整副本，保留原模板示例 |

在本目录执行：

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build main.tex
```

产物为 `build/main.pdf`；编译产物及预览PNG均不入Git。沿用现有 `acmart.cls`、`pvldb.sty` 与 `ACM-Reference-Format.bst`，未修改样式、字号或页边距。示例中的虚构作者、Lorem ipsum、示例引用不进入当前稿；临时题名与匿名作者仅用于预览。实际作者、题名、投稿阶段及出版元数据留待整稿确定。

## 对原思路的取舍

1. **保留Method所需的短动机。** 以SemDeDup作为有文献依据的聚类路线示例，不概括所有语义去重方法都是IVF。更广泛的应用意义、现有工作不足及总体贡献留给后续Introduction。
2. **用AVQ指导粗分区是设计选择。** 说明高内积误差与高相似度候选相关，但不将其改写为已证明的路由召回提升或更少探测簇；后者需要分区消融。ScaNN-GPU在本稿专指AVQ启发的GPU分区构建，不声称复现完整官方ScaNN系统。
3. **GPU动机针对实际执行依赖。** 正文聚焦“损失立即用于最小值选择”和“不规则簇的批量统计/求解”，不使用“整批交给单CUDA线程”的假设移植作为CPU实现的反例。官方CPU已有线程池、分块和SIMD，并不能据此推断它只能串行移植。
4. **单位向量下简化公式。** 输入归一化后可将垂直权重缩放为1，以共同的eta表达各向异性；中心更新写为线性系统，避免显式逆矩阵。正文先推导未正则化目标，再说明计算中的正则项和求解回退。
5. **两个分配执行模式分别描述。** 流式融合路径不保存loss矩阵，但仍写出内积块；完整loss缓存路径保存N×K矩阵并执行独立行min，二者不是同时启用的节省。它们也不同于后续RaBitQ的融合量化。

## 符号与复现参数

正文定义N为样本数、d为原始嵌入维度、K为簇数、T为AVQ训练权重参数，eta为平行/垂直权重比。T与去重阈值不同；eta>1要求 `1/sqrt(d)<T<1`。中心不归一化。全中心分配的并列选择最小ID；空簇保留旧中心。

| 项目 | 已核对实现 | 说明 |
|---|---|---|
| 输入 | 调用者提供连续CUDA FP32、已归一化非零向量 | Builder不自行归一化；数学正文采用理想单位范数 |
| 初始化 | `torch.randperm(N)[:K]` | 均匀无放回；复现需记录seed或初始ID，不是k-means++ |
| K、T | K由调用者提供；API的T默认0.2，历史主入口也使用过0.1 | 具体实验配置必须引用对应日志，不能统一补写一个默认值 |
| 后端 | 公共API默认仍为`reference` | 正文描述优化设计；需显式选`cuda_batched`、`cuda_incremental`或`cuda_cached` |
| 分配tile | Builder默认样本1000、中心500 | 可调；`cuda_cached`当前要求中心tile≥K |
| 融合分配 | 一样本一block、256线程 | 前置`torch.mm`未融入此kernel |
| 批量更新 | 向上取2的幂分桶；`solve_batch`默认64 | 按工作区上限进一步减小组大小，不截断簇成员 |
| 求解 | `cholesky_ex`后`cholesky_solve` | 后者不执行分解；失败项回退`torch.linalg.solve` |
| 正则/停止 | 1e-8对角项；Frobenius位移<1e-5；默认最多100轮 | 不按loss下降或标签稳定停止 |
| 增量刷新 | 首轮、内部计数每20轮、或迁移数>N//8 | 限制连续累计更新次数，不构成数值误差上界 |
| 缓存变化检测 | 逐坐标数值不相等，非tolerance判断 | 对所有K列取min，未以近似路由省略中心 |
| 返回时序 | 返回更新后中心、本轮更新前分配产生的labels/losses | 无最终重分配；倒排表使用最后labels |

**浮点实现与理想单位公式：** `compute_eta`按实际FP32范数计算逐行eta；更新采用`eta[0]`并保留范数权重。令实际范数为s_i、共同更新比为eta，则更新中的二阶权重为`s_i^((eta-3)/2)`，向量与标量权重为`s_i^(eta-1)`。理想单位范数下两者均为1，得到正文的G、v和n。故正文公式表达归一化设定下的算法，不宣称程序逐位执行了简化表达式，也不推广至任意未归一化数据。改变分组或矩阵形状可能改变舍入。

## 证据定位

| 正文内容 | 原始依据 |
|---|---|
| SemDeDup聚类后簇内比较 | 本地`01_SemDeDup.pdf`，arXiv:2303.09540v3，§3 / PDF p.4；[作者预印本页](https://arxiv.org/abs/2303.09540v3) |
| 加权高内积误差、平行/垂直分解、中心更新 | 本地`08_ScaNN_Anisotropic_Vector_Quantization.pdf`，§3–4 / PDF pp.3–6；[ICML/PMLR正式页](https://proceedings.mlr.press/v119/guo20h.html) |
| 样本分配 | `/home/lwx/baseline/index_build_kernels/optimized.py`：`Builder.assign`；`ops.cu`：`loss_argmin` |
| 中心统计、批量求解 | 同目录`optimized.py`：`Builder.__init__`、`_system`、`update_batched` |
| 迭代及返回 | 同目录`optimized.py`：`kmeans`；`scann_indexing.py`：`compute_eta`、公共入口 |
| 增量与缓存 | 同目录`incremental.py`：`IncrementalBuilder`；`cached.py`：`CachedBuilder` |

实现核对针对原实验工作区 `/home/lwx` 的当前文件，其中部分仍未提交，不能将论文分支中的同名代码快照当成完整实现。此次不搬运或提交这些实验代码。以下SHA-256固定本次阅读依据：

```text
scann_indexing.py
9d2ec6cbb734506d1d2c81e4a7bd8404677301718371018f51ccaedef331dcec
baseline/index_build_kernels/optimized.py
8b4c24bdbb3ef63ffe5557ed292d3e7e2604d8236c32bd2499bedba4c72fdc26
baseline/index_build_kernels/ops.cu
217eb03ab6a78aeee9913169ae9f6f561f4f539463cb909e0b380ccf11510a49
baseline/index_build_kernels/incremental.py
29ea506212c4427dd88874b2d16aa97fd6b075c3e05c5c426fc01f1d59d2ace8
baseline/index_build_kernels/cached.py
cdb60c64a6fc129e2954d4fa7dba8b7762bb7a7efac95b9f7d4e1027dfa18985
```

本节由AI辅助起草，按用户提供的内容与本地实现进行静态核对。未声称已通过正式同行评审或完成所有投稿要求。


## 本轮检查

- `latexmk`完成LaTeX、BibTeX及交叉引用收敛，输出2页；最终日志没有未定义引用或溢出警告，已逐页检查预览。
- CPU float64代数检查覆盖损失展开、含对角正则项的中心梯度、单点迁移统计加减，最大误差依次为1.42e-14、6.96e-15、2.22e-16；这是公式核对，不是GPU实现测试或性能测量。
- 缩写脚本仅检查导出的正文，人工核对IVF、AVQ、GPU的首次定义；CUDA/ScaNN作为平台/系统名放行，IVF的`inverted file`展开由人工确认。未把局部检查宣称为整稿审计。
- 检查产物在被忽略的`build/`目录；文献信息由本地原文和上列官方来源核对。


## 2026-11-30：基于用户新版修订格式及4.1.1

本轮以用户当时未提交的新版`gpu_scann_method.tex`为基础，保留其新增目标、算法及成本分析结构；旧版约950词/2页说明属于前一轮记录。新版修订前副本位于本机`/tmp/gpu_scann_method_user_20261130.tex`。

- 参考本地`15_GPU_IVF_Rabitq_VLDB.pdf`第4页（§3.2）的段首粗体关键词格式，将Method内的paragraph命令替换为普通段首`noindent`与`textbf`。该论文仅作格式参考，不作为本方法贡献来源。
- 4.1.1改用query stage、ScaNN、Google官方CPU实现，并以CPU/GPU架构差异引出融合与批量化；移除TODO及仅含占位提示的图，不补造未确认的实验参数。
- IVF引用采用[The Faiss Library v1 §5.1](https://arxiv.org/html/2401.08281v1#S5.SS1)，ScaNN目标统一使用已有`guo2020avq`键；另增Google官方源码引用。`sample.bib`未改，活动文献库仍为`references.bib`。
- Google源码核查：`scann/scann/utils/gmm_utils.cc`的`IterateDataset`与`UnbalancedPartitionAssignment`展示批次任务和`DenseDistanceManyToManyTop1`调用；`scann/scann/distance_measures/many_to_many/many_to_many_impl.inc`展示分块与SIMD。原实现也可能在距离计算内部进一步并行，因此正文不把线程任务描述成唯一并行层次。
- 官方源码地址：https://github.com/google-research/google-research/tree/master/scann 。2026-11-30读取master；本地阅读指纹如下（不声称固定上游提交）：

  - `gmm_utils.cc`：`54295ba5f5eebcd46af46d3875479d6453813e43c006b277455e06e2137047f9`
  - `many_to_many_impl.inc`：`b54da0a57e475bac1d7e2ae440559fc28b2b4cdedf72c2355e02c6e295aee50c`
  - `many_to_many.h`：`d876a85e7d0e42822019bd1540b4d42482f0c594918de317f497be646b182dc2`

验证：补齐算法环境依赖后latexmk/BibTeX编译3页，最终日志无未定义引用或溢出警告；核对4.1.1段首粗体预览。主入口作为局部预览设置Method为第4节，子节编号为4.1.1；未增写前3节。此次未审计或重写用户新版的其他数学结论与实现主张。
