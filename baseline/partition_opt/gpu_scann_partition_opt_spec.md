# GPU-ScaNN 分区阶段优化方案与 Codex 验证规格文档

本文档面向 `ScaNN_RabitQ_Server` 仓库的索引分区阶段，系统整合 **工程与调度层优化（子采样 + 球面 KMeans 热启动 + 末期各向异性精修）** 与 **算法层核心降阶（Warm-Started Matrix-Free CG 替代显式矩阵构造与 Cholesky 求解）**，明确统一评测口径、验收指标与消融实验矩阵，方便直接交给 Codex 落地验证。

> **数据集对齐说明**：为与查询阶段（Decoupled-STPQ）及论文主线（同分布检索与同模态语义去重）保持完全一致，本轮评测**不再使用跨模态 OOD 的 T2I 数据集**，统一在 **SIFT 1M（128D）**、**LAION 1M 同模态（512D，image-to-image）** 与 **GIST 1M（960D）** 三个同分布数据集上验证。

## 1. 当前瓶颈与优化目标

### 1.1 已有基线数据（V100 实测锚点）
根据现有项目实验记录（$K=2000$）：
* **现有耗时短板**：原全量 GPU-ScaNN（跑满 100 轮、`tol=1e-5`）在 SIFT 1M 上耗时 `9.554s`，在 LAION 1M 上耗时 `24.18s`（历史对照中同样慢于受控 GPU 普通 KMeans 与 cuVS balanced/hierarchical）。
* **复杂度与显存根因**：分配阶段与普通 KMeans 同为 $O(NKD)$，但中心更新阶段显式构造 $K$ 个 $D \times D$ 二阶矩阵并做批量 Cholesky 求解，单轮复杂度高达 **$O(ND^2 + KD^3)$**。
  * 在 **LAION 1M（$D=512, K=2000$）** 上，仅缓存二阶统计矩阵就需约 **`1.96 GiB`** 显存；
  * 在 **GIST 1M（$D=960, K=2000$）** 上，仅 $K$ 个 $960 \times 960$ FP32 矩阵就高达 **`~6.87 GiB`**，且 $O(KD^3)$ 计算量比 128D 暴涨超过 **400 倍**。
* **各向异性质量优势（必须保住）**：在相同 `top_c` 下，各向异性分区的 Recall@10 稳定高于普通 KMeans 与 cuVS balanced，可减少下游查询需要扫描的簇数。

### 1.2 优化总目标
在不损失各向异性分区 Recall 优势的前提下：
1. **将分区总耗时压至低于普通 GPU KMeans 及 cuVS**（SIFT 1M `< 3.0s`，LAION 1M 同模态较原全量 GPU-ScaNN 提速 `>= 3.0×`，GIST 1M 提速 `>= 5.0×`）；
2. **从算法复杂度上彻底消除 $O(ND^2 + KD^3)$ 与 $K \times D \times D$ 显存开销**，使高维（512D / 960D / 1536D）场景呈线性扩展。

## 2. 两大优化支柱设计规格

### 2.1 支柱 A（工程与调度层）：子采样 + 球面 KMeans 热启动 + 末期各向异性精修（Two-Stage Warm-Start）
* **核心动机**：迭代前期簇归属剧烈变动，每轮求解精确二阶各向异性方程纯属浪费；此外，cuVS 默认采用 `kmeans_trainset_fraction = 0.5` 子采样训练中心（参见 [NVIDIA cuVS IVF-Flat 文档](https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/ivf-flat)），且迭代轮数远少于 100 轮。
* **执行流程**：
  1. **训练子采样**：按比例 `frac ∈ {0.25, 0.5, 1.0}` 随机抽取 $N_{\text{train}} = \lfloor \text{frac} \cdot N \rfloor$ 条样本用于中心训练（固定随机种子以保证可复现）。
  2. **Stage 1：球面 KMeans 热启动（`T_warm` 轮，建议 15–20 轮）**：
     * 分配：`labels = (X_train @ C.T).argmax(dim=1)`（按分块 GEMM + 在线 argmax，与归一化余弦相似度完全一致）。
     * 更新：用 `index_add_` 汇总簇内向量和并做 L2 归一化，单轮仅 **$O(N_{\text{train}} D + KD)$**。
  3. **Stage 2：末期各向异性精修（`T_refine` 轮，建议 3–5 轮）**：
     * 分配：切换为 `baseline/index_build_kernels/ops.cu` 的各向异性融合分配内核。
     * 更新：支持可切换后端——既可接原有批量 Cholesky，也可直接接 **支柱 B 的 Warm-Started Matrix-Free CG**。
     * 早停：当中心相对位移 $\Vert{}C^{(t)} - C^{(t-1)}\Vert{}_F / \Vert{}C^{(t-1)}\Vert{}_F < 10^{-3}$ 或本轮样本换簇率 `< 0.5%` 时提前终止。
  4. **最终全量分配**：收敛后，对全部 $N$ 条数据库向量执行 **1 次** 各向异性融合分配，得到最终倒排归属 `labels_full`。

### 2.2 支柱 B（算法层核心降阶）：Warm-Started Matrix-Free CG 替代显式矩阵构造与 Cholesky
* **核心方程（对应 [scann_indexing.py](https://github.com/WENxinlai/ScaNN_RabitQ_Server/blob/main/scann_indexing.py) 中心闭式解）**：
  对第 $j$ 个簇（成员集合 $X_j$），需解对称正定线性系统 $A_j c_j = b_j$：

  $$
  A_j = \alpha_j I + \sum_{x_i \in X_j} w_i x_i x_i^T, \qquad b_j = \sum_{x_i \in X_j} h_{i,\parallel} x_i
  $$

  其中 $\alpha_j = \sum_{x_i \in X_j} h_{i,\perp} + \lambda$（$\lambda = 10^{-8}$），$w_i = \frac{h_{i,\parallel} - h_{i,\perp}}{\Vert{}x_i\Vert{}^2}$（归一化向量下 $\Vert{}x_i\Vert{}^2 = 1$）。
* **无矩阵算子（Matrix-Free Operator）**：
  完全不构造 $K$ 个 $D \times D$ 矩阵，也不做 Cholesky 分解，而是按矩阵乘法结合律隐式计算 $A_j v_j$：

  $$
  \mathcal{A}_j(v_j) = \alpha_j v_j + \sum_{x_i \in X_j} w_i \langle x_i, v_j \rangle x_i
  $$

* **GPU 全簇单次并行实现（额外消除按簇分桶与补零开销）**：
  全 $K$ 个簇的矩阵-向量乘只需一次无分支向量化聚合，**无需按簇大小分组或补零**：
  1. `dot = (X * V[labels]).sum(dim=1)`（计算每条样本与所属簇搜索方向 $v_j$ 的标量内积，复杂度 $O(ND)$）
  2. `AV = alpha.unsqueeze(1) * V`
  3. `AV.index_add_(0, labels, X * (w * dot).unsqueeze(1))`（按簇归约写回，复杂度 $O(ND)$）
* **跨轮热启动（Warm-Start）**：第 $t$ 轮迭代直接以第 $t-1$ 轮的簇心 $C^{(t-1)}$ 作为 CG 初始解 $C_0$，由于中心变化平滑，通常只需 **$r = 2\text{–}3$ 步 CG** 即可逼近精确 Cholesky 解。单轮总复杂度从 $O(ND^2 + KD^3)$ 降至 **$O(r \cdot ND)$**，额外显存从 $O(KD^2)$ 降至 **$O(KD)$**。

#### Batched Warm-Started Matrix-Free CG 参考实现（PyTorch）
```python
@torch.no_grad()
def update_centers_matrix_free_cg(
    X: torch.Tensor,            # [N_train, D] float32
    labels: torch.Tensor,       # [N_train] int64 in [0, K-1]
    h_par: torch.Tensor,        # [N_train] float32 (parallel weights)
    h_perp: torch.Tensor,       # [N_train] float32 (perpendicular weights)
    prev_centers: torch.Tensor, # [K, D] float32 (warm-start)
    num_cg_steps: int = 3,
    reg: float = 1e-8,
    eps: float = 1e-12,
) -> torch.Tensor:
    N, D = X.shape
    K = prev_centers.shape[0]
    inv_norm_sq = 1.0 / (X * X).sum(dim=1).clamp_min(eps)
    w = (h_par - h_perp) * inv_norm_sq  # [N]

    # 1. 计算每个簇的标量 alpha_j 与右端项 b_j，O(ND)
    alpha = torch.full((K,), reg, device=X.device, dtype=torch.float32)
    alpha.index_add_(0, labels, h_perp)
    counts = torch.bincount(labels, minlength=K)
    non_empty = counts > 0

    B = torch.zeros((K, D), device=X.device, dtype=torch.float32)
    B.index_add_(0, labels, X * h_par.unsqueeze(1))

    def apply_A(V: torch.Tensor) -> torch.Tensor:
        # 全 K 簇并行矩阵-向量乘，完全不构造 D x D 矩阵，O(ND)
        dots = (X * V[labels]).sum(dim=1)  # [N]
        out = alpha.unsqueeze(1) * V
        out.index_add_(0, labels, X * (w * dots).unsqueeze(1))
        return out

    # 2. Warm-start CG（空簇保持原中心）
    C = prev_centers.clone()
    R = B - apply_A(C)
    R = torch.where(non_empty.unsqueeze(1), R, torch.zeros_like(R))
    P = R.clone()
    rz_old = (R * R).sum(dim=1)  # [K]

    for _ in range(num_cg_steps):
        AP = apply_A(P)
        pAp = (P * AP).sum(dim=1).clamp_min(eps)
        active = non_empty & (rz_old > eps)
        step = torch.where(active, rz_old / pAp, torch.zeros_like(rz_old))
        C = C + step.unsqueeze(1) * P
        R = R - step.unsqueeze(1) * AP
        rz_new = (R * R).sum(dim=1)
        beta = torch.where(active, rz_new / rz_old.clamp_min(eps), torch.zeros_like(rz_old))
        P = R + beta.unsqueeze(1) * P
        rz_old = rz_new

    return C
```

> **可选底层加速**：若发现 `index_add_` 在大 $N$ / 高维下原子冲突成为瓶颈，可用按簇排序后的连续区间（CSR offset）写一个轻量的 segmented reduction / warp-level `apply_A` CUDA kernel，消除原子冲突。

### 2.3 可选对照基线：Sherman-Morrison 秩-1 闭式近似
为验证 CG 迭代是否必要，可在消融中加入 **秩-1 近似**（纯 $O(ND + KD)$，0 迭代）：将簇内协方差项近似为沿簇加权均值方向 $\mu_j = b_j / \Vert{}b_j\Vert{}_2$ 的秩-1 矩阵 $A_j \approx \alpha_j I + \beta_j \mu_j \mu_j^T$（其中 $\beta_j = \sum_{x_i \in X_j} w_i \langle x_i, \mu_j \rangle^2$），由 Sherman-Morrison 公式一步求解：

$$
c_j^* \approx \frac{1}{\alpha_j}\left(b_j - \frac{\beta_j (\mu_j^T b_j)}{\alpha_j + \beta_j} \mu_j\right)
$$

## 3. 统一评测口径与验收指标

### 3.1 评测口径规范（与 Decoupled-STPQ 严格对齐）
* **数据集与基础参数（全同分布 ID，不测 OOD T2I）**：
  * **SIFT 1M**（128D，独立 10,000 query）
  * **LAION 1M 同模态**（512D，image base + 严格不与底库重叠的独立图像 query，支持 1,000 / 10,000 条）
  * **GIST 1M**（960D，独立 1,000 query）
  * 统一归一化 FP32，统一簇数 $K = 2000$，统一固定随机种子，精确 cosine GT（`k=10`）。
* **耗时统计口径**：每次测量前预热 1 轮，正式运行 3 次取均值，起止均调用 `torch.cuda.synchronize()`；分别拆解记录 `train_assign_time`、`train_update_time`、`final_assign_time` 与 `total_partition_time`。
* **分区质量评测口径（排除量化干扰）**：所有分区方法产出的 `(centers, labels)` **统一送入同一套无量化精确 FP16 扫描器**（统一用内积 `q @ centers.T` 选出 `top_c` 个簇），评测：
  1. 相同 `top_c ∈ {32, 48, 64, 96}` 下的 **`Recall@10`**（即 Candidate Coverage@10）；
  2. 达到 `Recall@10 = 0.95`（GIST 同步测 `0.90 / 0.95`）所需的 **平均每查询扫描向量数（`mean_scanned_vectors`）**，同步监控簇大小均衡度（`cluster_size_cv`、最大簇大小 `max_cluster_size`、空簇数 `empty_clusters`）；
  3. **数学收敛指标**：最终总各向异性损失值 `anisotropic_loss`，以及 Matrix-Free CG 与精确 Cholesky 解的相对中心误差 `rel_center_err = ||C_cg - C_chol||_F / ||C_chol||_F`。
* **显存口径**：记录每次独立构建过程的 `torch.cuda.max_memory_allocated()`（活跃峰值显存，MiB）。

### 3.2 验收标准表

| 验收维度 | 核心指标 | 验收通过标准 |
| :--- | :--- | :--- |
| **分区质量无损** | `Recall@10`（`top_c=32/48/64/96`）、`mean_scanned_vectors@0.95` | 相对原 100 轮全量 GPU-ScaNN，`Recall@10` 差距 **`<= 0.15` 个百分点**，且仍高于普通 KMeans 与 cuVS balanced；簇均衡度不恶化。 |
| **端到端建库加速** | `total_partition_time`（3 次均值） | SIFT 1M **`< 3.0s`**；LAION 1M 同模态相对原全量 GPU-ScaNN 实现 **`>= 3.0×` 加速**；GIST 1M（960D）相对原 Batch Cholesky 实现 **`>= 5.0×` 加速**，整体快于普通 GPU KMeans 与 cuVS。 |
| **算法降阶与显存** | 单轮中心更新时间、`max_memory_allocated` | LAION 1M（512D）中心更新峰值显存下降 **`>= 1.8 GiB`**；GIST 1M（960D）下降 **`>= 6.5 GiB`**（彻底消除 $K \times D \times D$ 矩阵显存）。 |
| **高维可扩展性** | $D \in \{128, 256, 512, 960, 1536\}$ 扩展曲线 | Matrix-Free CG 耗时与显存随维度 $D$ 近似线性增长，而 Cholesky 呈立方级暴涨。 |

## 4. 消融实验矩阵（直接对应 VLDB 论文图表）

| 消融组 | 对比配置 | 验证目的 |
| :--- | :--- | :--- |
| **A1. 端到端分区总对照** | `Plain KMeans` / `Spherical KMeans` / `cuVS balanced` / `E-means` / `Full GPU-ScaNN (Cholesky)` / `Ours (Warm-Start + CG)` | 展示在 SIFT / LAION 同模态 / GIST 上同时实现“各向异性高 Recall”与“低于普通 KMeans / cuVS 的建库耗时”。 |
| **A2. 求解器独立消融（同轮数、全量样本）** | `Batch Cholesky` vs `Matrix-Free CG (r=1, 2, 3, 5)` vs `Sherman-Morrison Rank-1` | 严格隔离支柱 B 的贡献：对比单轮更新耗时、显存峰值、`rel_center_err`、最终损失与 `Recall@10`，确定最优 CG 步数 $r$。 |
| **A3. 热启动与精修轮数消融** | `(T_warm, T_refine) ∈ {(0, 100), (20, 0), (15, 3), (15, 5), (20, 5), (20, 10)}` | 隔离支柱 A 的贡献：找到“质量无损且最快”的最小精修轮数，证明前 80% 轮次无需二阶求解。 |
| **A4. 训练子采样比例消融** | `frac ∈ {0.1, 0.25, 0.5, 1.0}` | 量化子采样带来的速度收益与 Recall / 簇均衡度权衡，对齐 cuVS `0.5` 默认设置。 |
| **A5. 高维扩展性压力测试** | 固定 $N=200\text{K}, K=2000$，扫描 $D \in \{128, 256, 512, 960, 1536\}$，对比 `Cholesky` vs `Matrix-Free CG (r=3)` | 直观验证复杂度从 $O(ND^2 + KD^3)$ 降至 $O(r \cdot ND)$ 的高维可扩展性（覆盖 GIST 960D 及 1536D 现代嵌入）。 |

## 5. 仓库目录规划与 Codex 执行 Prompt

### 5.1 建议新增文件（不破坏现有生产入口）
* `baseline/partition_opt/README.md`：实验说明与命令记录。
* `baseline/partition_opt/solvers.py`：实现 `update_centers_matrix_free_cg`、`update_centers_sherman_morrison`，以及调用现有 Cholesky 更新的统一接口。
* `baseline/partition_opt/trainer.py`：实现 Two-Stage Warm-Start（子采样 + 球面 KMeans 热启动 + 末期各向异性精修 + 最终全量分配）与早停控制。
* `baseline/partition_opt/bench_partition.py`：运行 A1–A5 消融，统一用精确 FP16 扫描评测 Recall@10 与扫描向量数，输出结果到 `V100/partition_opt/`（CSV + Markdown 报告 + PNG 图）。

