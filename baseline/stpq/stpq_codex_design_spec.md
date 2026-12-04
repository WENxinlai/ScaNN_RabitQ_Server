# STPQ（Spectral-Tiered Progressive Quantization）技术规格与 Codex 落地实现文档

本文档面向 `ScaNN_RabitQ_Server` 仓库，给出 **方案一：STPQ（谱分层渐进量化）** 的完整算法定义、V100 硬件适配设计、分阶段 TODO 计划、Phase 0 离线剪枝率评估脚本规格，以及 `stpq_v1.cu` 的共享内存布局与两阶段同步伪代码，可直接交给 Codex 按阶段实现与消融验证。

## 1. 设计目标与硬件前提

### 1.1 当前瓶颈回顾

在现有 V100（Volta, SM 7.0）实验平台上：

* **硬件约束**：V100 的 FP16 Tensor Core 峰值算力为 112–125 TFLOPS，FP32 CUDA Core 仅 14–15.7 TFLOPS，HBM2 带宽 900 GB/s；**SM 7.0 不支持 INT8 / INT4 / 1-bit Tensor Core**，且 INT8 DP4A 峰值（约 56–60 TOPS）不到 FP16 Tensor Core 的一半（参见 [NVIDIA Tesla V100 Datasheet](https://images.nvidia.com/content/technologies/volta/pdf/tesla-volta-v100-datasheet-letter-fnl-web.pdf) 与 [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/pdf/ptx_isa_8.8.pdf)）。

* **现有量化反加速根因**：生产与优化内核（如 [twowarp_v9.cu](https://www.google.com/search?q=https://github.com/WENxinlai/ScaNN_RabitQ_Server/blob/main/baseline/query_kernels/twowarp_v9.cu)）已通过 `QT=32` 多查询共享候选将 HBM 访存摊薄 32 倍。此时单阶段量化（8-bit RaBitQ 或 4-bit AVQ）对 100% 候选执行片上解包转 FP16 再送入全维 WMMA，解码 ALU 开销与额外扫描簇数（`top_c`）彻底抵消了带宽收益，导致 QPS-Recall 落后于直接读取 FP16（[SIFT 实验报告](https://github.com/WENxinlai/ScaNN_RabitQ_Server/blob/main/V100/emeans_avq/20261204_sift_v1/INTERPRETATION.md) 已证实预解码 FP16 比片上解码 AVQ 快 2.41×–2.67×）。

### 1.2 STPQ 核心思路与目标

STPQ 将“PCA 能量集中 + 分层不同精度”（类似 [SAQ (SIGMOD 2026)](https://arxiv.org/abs/2509.12086) 的主成分能量直觉）重构为 **GPU Tensor Core 对齐的两级混合精度表示 + Cluster-Centric 批量渐进剪枝内核**：

1. **零解码 Head 满血跑 Tensor Core**：将能量最集中的前 $D_1$ 维（16 的倍数）直接存为无损 `FP16`，Stage 1 全速跑 `16×16×16` WMMA，无需任何位解包。

2. **高压缩 Tail 按需稀疏精算**：将长尾 $D_2 = D - D_1$ 维压缩为 4-bit（或 2-bit）标量码并存储尾维范数 $\Vert{}r_{\text{tail}}\Vert{}_2$；仅对通过 Stage 1 上界剪枝的极少数幸存 `(q, x)` 对才加载和计算 Tail，**同时大幅削减总显存占用（-50% \~ -65%）与 WMMA 计算量（-60% \~ -75%）**。

3. **分区解耦**：算法完全独立于粗分区方式，可直接复用现有缓存的 ScaNN 或 E-means 分区进行快速验证。

## 2. 算法与数据表示规格

### 2.1 旋转与两级切分（Index Build）

给定固定 IVF 分区后的归一化数据库向量 $x \in \mathbb{R}^D$ 及其所属簇中心 $c \in \mathbb{R}^D$（$D$ 向上对齐至 16 的倍数，不足补零）：

1. **计算簇内残差**：$r = x - c \in \mathbb{R}^D$。

2. **残差 PCA 正交旋转**：对采样残差矩阵（如随机抽样 100K–200K 条残差）做 SVD / 协方差特征分解，得到按特征值降序排列的正交旋转矩阵 $P \in \mathbb{R}^{D \times D}$（$P^T P = I$）。

   * 正交变换严格保持内积不变：
     

     $$
     \langle q, x \rangle = \langle q, c \rangle + \langle q P, r P \rangle = c\_score + \langle \tilde{q}_{\text{head}}, \tilde{r}_{\text{head}} \rangle + \langle \tilde{q}_{\text{tail}}, \tilde{r}_{\text{tail}} \rangle
     $$

   * 记旋转后残差 $\tilde{r} = r P = [\tilde{r}_{\text{head}} \in \mathbb{R}^{D_1},\; \tilde{r}_{\text{tail}} \in \mathbb{R}^{D_2}]$，其中 $D_1, D_2$ 均为 16 的倍数。

3. **两级混合精度编码**：

   * **Head 层（无损 `FP16`）**：直接将 $\tilde{r}_{\text{head}}$ 转为 `half`，按簇连续存储，shape 为 `[N, D1]`（每向量 `2 * D1` 字节）。

   * **Tail 层（对称 4-bit 标量量化，支持 2-bit 消融）**：

     * 计算每条向量的尾维范数 $\rho_x = \Vert{}\tilde{r}_{\text{tail}}\Vert{}_2$（存为 `half`）。

     * 4-bit 对称量化（范围 $[-7, +7]$，偏移 $+8$ 存为 `[1, 15]`，或范围 $[-7.5, +7.5]$ 映射至 `[0, 15]`）：
       

       $$
       s_x = \frac{\max_j \vert{}\tilde{r}_{\text{tail}, j}\vert{}}{7.5}, \qquad u_j = \text{clamp}\!\left(\left\lfloor \frac{\tilde{r}_{\text{tail}, j}}{s_x} + 8.0 \right\rfloor,\; 0,\; 15\right)
       $$

       
       还原近似值为 $\hat{r}_{\text{tail}, j} = s_x \cdot (u_j - 7.5)$。每两个相邻 4-bit 码打包为 1 个 `uint8`（低 4 位放偶数维，高 4 位放奇数维），每向量占 `D2 / 2` 字节，外加 `tail_scale`（`half`, 2B）与 `tail_norm`（`half`, 2B）。

     * **可选优化（合并 bias）**：查询预处理时预计算 $b_{q,\text{tail}} = 7.5 \sum_{j=0}^{D_2-1} \tilde{q}_{\text{tail}, j}$，则 Tail 内积可写成 $s_x \cdot \left(\sum_j \tilde{q}_{\text{tail}, j} u_j - b_{q,\text{tail}}\right)$，省去循环内减 7.5 的减法。

### 2.2 存储开销对比（每向量字节数，不含 ID 与粗排元数据）

| 数据集 | 原始对齐维度 $D$ | 推荐切分 $(D_1, D_2)$ | 纯 FP16 (B) | RaBitQ 8-bit (B) | STPQ Tail-4bit (B) | 相对 FP16 显存降幅 | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| SIFT 1M | 128 | (32, 96) | 256 | 132 | 64 + 48 + 4 = **116** | **-54.7%** | 
| T2I 1M | 208 (pad 16) | (48, 160) | 416 | 212 | 96 + 80 + 4 = **180** | **-56.7%** | 
| LAION 1M | 512 | (64, 448) | 1024 | 516 | 128 + 224 + 4 = **356** | **-65.2%** | 
| LAION 1M (高压缩) | 512 | (64, 448) + 2-bit | 1024 | 516 | 128 + 112 + 4 = **244** | **-76.2%** | 

*(注：原 RaBitQ 因 pad 到 64 倍数，T2I 200D 实际按 256D 存储占 260B；STPQ 仅需 pad 到 16 倍数，T2I 仅 208D，额外省去约 19% 冗余填充。)*

### 2.3 查询预处理与剪枝上界公式

给定查询批次 $Q \in \mathbb{R}^{B \times D}$：

1. 一次 GEMM 完成查询旋转：$\tilde{Q} = Q P$，切分为 $\tilde{Q}_{\text{head}} \in \mathbb{R}^{B \times D_1}$（FP16）和 $\tilde{Q}_{\text{tail}} \in \mathbb{R}^{B \times D_2}$（FP16）。

2. 预计算每条查询的尾维范数 $\rho_q = \Vert{}\tilde{q}_{\text{tail}}\Vert{}_2$（FP32/FP16）及尾维偏置 $b_{q,\text{tail}} = 7.5 \sum_j \tilde{q}_{\text{tail}, j}$。

3. **Stage 1 剪枝上界**：算出 Head 前缀内积 $s_1(q, x) = \langle \tilde{q}_{\text{head}}, \tilde{r}_{\text{head}} \rangle$ 后，计算：
   

   $$
   \text{UB}(q, x) = c\_score + s_1(q, x) + \alpha \cdot \rho_q \cdot \rho_x
   $$

   * **Top-K 模式**：若 $\text{UB}(q, x) \le \text{top\_scores}[K - 1]$，直接剪枝（跳过 Tail 计算）。

   * **语义去重模式（固定阈值** $\tau$**）**：若 $\text{UB}(q, x) < \tau$，直接剪枝（无需等待 Top-K 堆填满，首轮即可高比例剪枝）。

   * **松弛系数** $\alpha$：$\alpha = 1.0$ 为严格的柯西-施瓦茨确定性上界（零漏检）；高维下尾维方向近似正交，实际 $\vert{}\langle \tilde{q}_{\text{tail}}, \tilde{r}_{\text{tail}} \rangle\vert{} / (\rho_q \rho_x) \sim O(1/\sqrt{D_2})$，在验证集上标定 $\alpha \in [0.35, 0.85]$ 可在不掉目标 Recall@10 的前提下极大提升剪枝率。

## 3. 分阶段 TODO 计划与 Go/No-Go 门控

| 阶段 | 目标与交付物 | 预计耗时 | 验收 / Go-No-Go 门控标准 | 
| ----- | ----- | ----- | ----- | 
| **Phase 0** | 编写纯 PyTorch 离线可行性脚本 `baseline/stpq/offline_feasibility.py`，在 SIFT / T2I / LAION 上扫描 $(D_1, \alpha)$，测能量谱、单查询剪枝率、32-query 并集剪枝率、Tail-4bit 精度损失与理论加速上限。 | 0.5 天（脚本运行 <10 分钟） | **Go 门控**：在 Recall@10 损失 $\le 0.3\%$ 条件下，至少在 T2I 与 LAION 上满足 `per-pair 幸存率 < 15%` 且 `理论 FLOPs 缩减 >= 2.2×`。若 SIFT 128D 剪枝率不足，记录原因并评估是否增加查询方向聚批或转向方案二。 | 
| **Phase 1** | 实现 `baseline/stpq/quantize.py`（PCA 训练、Head-FP16 + Tail-4bit 打包、按簇连续布局）与 PyTorch 参考查询，校验与精确 FP16 的数值误差和 Recall@10。 | 1 天 | 精确上界（$\alpha=1.0$）+ 无损 Tail 时，Top-10 ID 与 FP16 基线 **100% 一致**；开启 Tail-4bit 后，Recall@10 与 FP16 差距 $< 0.2\%$。 | 
| **Phase 2** | 基于 `twowarp_v9.cu` 实现 `baseline/stpq/stpq_v1.cu` 与调度封装 `baseline/stpq/query.py`，接入现有 GPU histogram routing，跑端到端 QPS-Recall 消融。 | 2–3 天 | 在固定同分区下，STPQ 的 QPS-Recall@10 曲线在 Recall ≥ 0.95 处**稳定超越 `ScaNN + FP16`**，且显存下降 >50%。 | 
| **Phase 3** | 优化与论文消融扩展：（1）查询聚批排序缓解并集膨胀；（2）语义去重固定阈值模式；（3）10M 规模显存压力对照；（4）与 `cuVS IVF-RaBitQ`、`ScaNN+FP16` 完整对比绘图。 | 2–3 天 | 产出符合 `AGENTS.md` 规范的 PNG 曲线图与消融汇总表。 | 

## 4. Phase 0：离线剪枝率与理论加速上限脚本设计

请 Codex 在仓库中新建 `baseline/stpq/offline_feasibility.py`，**直接复用现有已构建的 IVF 分区缓存（ScaNN 或 E-means 的 `centers`、`labels`）**，避免重复聚类。

### 4.1 CLI 接口规范

```
python baseline/stpq/offline_feasibility.py \
  --dataset sift|t2i|laion \
  --index-cache <path_to_cached_partition.pt> \
  --batch-sizes 1000 10000 \
  --d1-list 16 32 48 64 96 \
  --alphas 1.0 0.8 0.65 0.5 0.4 \
  --tail-bits 4 2 \
  --top-c 32 48 64 \
  --dedup-tau 0.85 0.95 \
  --query-sort none|top1_cluster|pc1 \
  --out-dir V100/stpq/phase0_feasibility/

```

### 4.2 核心统计指标定义（必须全部输出到 CSV 与 Markdown 摘要）

1. **残差能量占比**：`energy_ratio(D1) = sum(eigvals[:D1]) / sum(eigvals)`。

2. **模拟真实执行顺序的在线剪枝统计**（按 `QT=32` 对访问同一簇的查询分组，按 `16` 条候选为一块顺序扫描；每个查询维护跨已扫簇递减/递增更新的真实 `top_scores[K-1]`，同时单独测语义去重固定阈值 $\tau$）：

   * **`p_pair`（幸存点积对比例）**：所有评估的 `(q, x)` 对中满足 $\text{UB}(q, x) > \text{thresh}_q$ 的比例。直接决定 Stage 2 的计算量。

   * **`p_cand_union`（32-query 并集候选幸存率）**：在 `QT=32` 共享同一批候选时，至少被 32 条查询中 1 条保留的候选占比。直接决定 Stage 2 的 Tail HBM 加载量。

   * **`p_tile_skip`（整块 16 候选全跳过率）**：某 16-candidate tile 对全部 32 条查询均无任何幸存对的比例（完全跳过 Stage 2 与第二次同步）。

   * **查询聚批对照**：对比 `--query-sort none`（原始到达顺序）与 `--query-sort pc1`（同一簇内按查询在第一主成分或次近簇上的排序再切 `QT=32`）对 `p_cand_union` 的改善幅度。

3. **理论加速上限模型**（相对全维 FP16 扫描）：

   * **理论计算缩减比**：$\text{Compute\_Speedup}_{\text{upper}} = \frac{D}{D_1 + p_{\text{pair}} \cdot D_2 \cdot \gamma_{\text{decode}}}$（同时报告理想值 $\gamma_{\text{decode}} = 1.0$ 和考虑 CUDA Core 4-bit 解包相对 Tensor Core 惩罚的保守值 $\gamma_{\text{decode}} = 4.0$）。

   * **理论访存缩减比**：$\text{HBM\_Speedup}_{\text{upper}} = \frac{2 D}{2 D_1 + p_{\text{cand\_union}} \cdot (b_{\text{tail}}/8) D_2 + 4}$。

4. **端到端 Recall@10 与去重召回率**：输出在各 $(D_1, \alpha, b_{\text{tail}})$ 下，真实计算近似分数并取全局 Top-10 后的 `Recall@10`（与精确 FP16 基线对比差值 `delta_recall`）。

### 4.3 Phase 0 PyTorch 核心逻辑参考

```
@torch.no_grad()
def fit_residual_pca(db: torch.Tensor, centers: torch.Tensor, labels: torch.Tensor, sample_n: int = 200_000):
    N, D = db.shape
    D_pad = ((D + 15) // 16) * 16
    if D_pad > D:
        db = F.pad(db, (0, D_pad - D))
        centers = F.pad(centers, (0, D_pad - D))
    idx = torch.randperm(N, device=db.device)[:min(N, sample_n)]
    res_sample = (db[idx] - centers[labels[idx]]).float()
    # 中心化可选；为严格保持内积分解，直接对残差二阶矩做特征分解（无均值偏移项）
    cov = (res_sample.T @ res_sample) / res_sample.shape[0]
    eigvals, eigvecs = torch.linalg.eigh(cov)
    order = torch.argsort(eigvals, descending=True)
    eigvals = eigvals[order]
    P = eigvecs[:, order].contiguous()  # [D_pad, D_pad], P^T P = I
    return P, eigvals

@torch.no_grad()
def quantize_tail_symmetric(r_tail: torch.Tensor, bits: int = 4):
    # r_tail: [N, D2] float32
    qmax = (1 << (bits - 1)) - 0.5  # 4-bit -> 7.5; 2-bit -> 1.5
    offset = 1 << (bits - 1)        # 4-bit -> 8;   2-bit -> 2
    max_level = (1 << bits) - 1     # 4-bit -> 15;  2-bit -> 3
    scale = r_tail.abs().amax(dim=1).clamp_min(1e-8) / qmax
    codes = torch.clamp(torch.floor(r_tail / scale.unsqueeze(1) + offset), 0, max_level).to(torch.uint8)
    r_tail_hat = (codes.float() - qmax) * scale.unsqueeze(1)
    tail_norm = torch.linalg.norm(r_tail, dim=1)
    return codes, scale.half(), tail_norm.half(), r_tail_hat

```

> **实现注意**：离线模拟 Top-K 剪枝时，务必模拟“先按粗排分数降序访问簇”**的真实执行流——因为如果先扫最相近的簇，每个查询的 `top_scores[K-1]` 会迅速抬升，后续簇的剪枝率会远高于随机顺序。在 GPU 实际 kernel 中，虽然同一条查询的不同簇可能在不同 block 并行执行（仅维护单簇内局部 Top-K），但只要单个大簇内扫完前 16–32 条候选，局部 `top_scores[K-1]` 就会快速收敛；Phase 0 脚本应**同时统计“单簇独立局部 Top-K 剪枝率（严格对应无跨 block 同步的 `stpq_v1.cu`）”与“全局阈值/语义去重剪枝率”，避免高估收益。

## 5. Phase 2：`stpq_v1.cu` Shared Memory 布局与两阶段同步伪代码

`stpq_v1.cu` 直接以 [baseline/query_kernels/twowarp_v9.cu](https://www.google.com/search?q=https://github.com/WENxinlai/ScaNN_RabitQ_Server/blob/main/baseline/query_kernels/twowarp_v9.cu) 为蓝本改造，沿用其经过验证的并发骨架：

* **Block 配置**：`THREADS_PER_BLOCK = 64`（2 warps），固定 `QT = 32`（每 warp 负责 16 条查询），每次扫描 `CT = 16` 条候选。

* **模板参数**：`template <int D1, int D2, int K, int TAIL_BITS = 4>`（编译期展开 `D1/16` 与 `D2/16` 循环，消除动态分支）。

### 5.1 全局内存布局（按簇连续，16 字节对齐）

* `head_fp16`: `const half*`，shape `[N, D1]`，按簇连续。为极致读取带宽，构建索引时即可按每 16 条候选的 `D1`-major `16×16` tile 预重排，使 kernel 直接用 `int4`（128-bit）向量化搬入 shared memory，**零转置、零类型转换**。

* `tail_codes`: `const uint8_t*`，shape `[N, D2 / 2]`（4-bit 打包），按簇连续，每条候选长度为 `D2 / 2` 字节（16 的倍数时天然对齐 `uint32_t` / `uint4`）。

* `tail_meta`: `const half2*`，shape `[N]`，每个 `half2` 打包存放 `{tail_norm, tail_scale}`（4 字节一次读完）。

* `q_head_fp16`: `[B, D1]`、`q_tail_fp16`: `[B, D2]`、`q_tail_meta`: `half2[B]`（打包 `{alpha * q_tail_norm, q_tail_bias}`）。

### 5.2 Shared Memory 布局（以 SIFT `D1=32, D2=96, QT=32, CT=16` 为例）

| 共享内存区域 | 数据类型与维度 | 占用字节（SIFT 示例） | 生命周期与复用策略 | 
| ----- | ----- | ----- | ----- | 
| `smem_q_head` | `half[32 * D1]` | `2,048 B` (2 KiB) | Block 入口加载一次，全程常驻；WMMA `matrix_a` | 
| `smem_q_tail` | `half[32 * D2]` | `6,144 B` (6 KiB) | Block 入口加载一次，供 Stage 2 稀疏查询按需读取 | 
| `smem_c_head` / `smem_scores`（`ALIAS` 复用） | `max(half[16 * D1], float[32 * 16])` | `2,048 B` (2 KiB) | 阶段 1a 存 16 条候选 Head（WMMA `matrix_b`）；同步后复用为 32×16 `float` 前缀分数矩阵 | 
| `smem_c_meta` | `half2[16]` | `64 B` | 存当前 16 条候选的 `{tail_norm, tail_scale}` | 
| `smem_survive_mask` | `uint32_t[16]` | `64 B` | 第 `c` 项的 bit `q` 表示查询 `q` 是否未剪掉候选 `c` | 
| `smem_c_tail_buf` | `uint8_t[16 * (D2/2)]` | `768 B` | 仅在有幸存候选时，按需将幸存候选的压缩 Tail 码加载到此缓冲 | 
| **合计** | — | **\~11.1 KiB** | **小于原 `twowarp_v9.cu` 的 12 KiB，不降低 SM Occupancy** | 

*(注：对于 LAION 512D，`D1=64, D2=448` 时 `smem_q_tail` 占 `28 KiB`，总计约 `36 KiB`，仍远低于 V100 单 SM 的 96 KiB 可配置共享内存上限；若希望进一步提高 Occupancy，LAION 模式下可将 `smem_q_tail` 改为从 L1 Cache 直接读取全局内存 `q_tail_fp16`，将 shared memory 压回 `~8 KiB`。)*

### 5.3 两阶段同步伪代码（`stpq_v1.cu` 核心循环）

```
// Block: 64 threads (2 warps), warp_id in {0, 1}, lane in [0, 31]
// QT = 32 queries (warp 0 -> q 0..15, warp 1 -> q 16..31), CT = 16 candidates per tile

// 0. 入口初始化：协作加载 32 条查询的 Head/Tail 到 smem，初始化寄存器 Top-K
load_queries_head_tail_to_smem(smem_q_head, smem_q_tail, q_ids, valid_q_count);
float top_scores[K];   // lane < 16 各自独占 1 条查询
int   top_indices[K];
float my_c_score, my_alpha_qnorm, my_q_bias;
if (lane < 16) {
    init_topk_and_load_query_scalars(warp_id * 16 + lane, top_scores, top_indices,
                                     my_c_score, my_alpha_qnorm, my_q_bias);
}
__syncthreads();  // [Sync 0] 查询就绪

for (int c_base = c_start; c_base < c_end; c_base += 16) {
    const int valid_c = min(16, c_end - c_base);

    // =========================================================================
    // STAGE 1: 零解码 Head-FP16 全速 WMMA 滤波（仅跑 D1/16 次 mma_sync）
    // =========================================================================
    // 1a. 64 线程向量化加载 16 条候选的 Head-FP16 到 smem_c_head（无需 uint8 解包）
    load_candidates_head_fp16_vec128(smem_c_head, head_fp16, c_base, valid_c);
    if (tid < valid_c) {
        smem_c_meta[tid] = tail_meta[c_base + tid];  // {tail_norm, tail_scale}
    }
    if (tid < 16) {
        smem_survive_mask[tid] = 0u;                 // 清空幸存位图
    }
    __syncthreads();  // [Sync 1] smem_c_head & smem_c_meta 就绪

    // 1b. 双 warp 并行计算 [16, D1] x [D1, 16] -> [16, 16]
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_frag;
    wmma::fill_fragment(acc_frag, 0.0f);
    #pragma unroll
    for (int d = 0; d < D1; d += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
        wmma::load_matrix_sync(a_frag, smem_q_head + (warp_id * 16) * D1 + d, D1);
        wmma::load_matrix_sync(b_frag, smem_c_head + (d / 16) * 256, 16);
        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
    }
    __syncthreads();  // [Sync 2] 所有 warp 读完 smem_c_head，允许 ALIAS 覆写为 smem_scores

    wmma::store_matrix_sync(smem_scores + warp_id * 256, acc_frag, 16, wmma::mem_row_major);
    __syncwarp();     // 仅 warp 内同步，本 warp 即可读取自己的 16x16 分数

    // 1c. 上界剪枝并生成每候选的 32-bit 查询幸存掩码
    uint16_t my_cand_mask = 0u;  // 当前查询（lane < 16）保留了哪几个候选（16 bit）
    if (lane < 16 && (warp_id * 16 + lane) < valid_q_count) {
        const float thresh = USE_FIXED_TAU ? FIXED_TAU : top_scores[K - 1];
        const float* row_s1 = smem_scores + (warp_id * 16 + lane) * 16;
        #pragma unroll
        for (int c = 0; c < valid_c; ++c) {
            float r_norm = __half2float(smem_c_meta[c].x);
            float ub = my_c_score + row_s1[c] + my_alpha_qnorm * r_norm;
            if (ub > thresh) {
                my_cand_mask |= (1u << c);
            }
        }
    }

    // 利用 __ballot_sync 将每个候选在当前 warp 的 16 条查询幸存状态聚合，写入 smem_survive_mask
    // 无需逐对 atomicOr，每个 warp 对每个候选仅 1 次标量写入
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        unsigned warp_q_mask = __ballot_sync(0xFFFFFFFFu, (lane < 16) && ((my_cand_mask >> c) & 1u));
        if (lane == 0 && warp_q_mask != 0u) {
            atomicOr(&smem_survive_mask[c], warp_q_mask << (warp_id * 16));
        }
    }
    __syncthreads();  // [Sync 3] 汇总两个 warp 的完整 32-bit 幸存位图

    // =========================================================================
    // STAGE 2: 稀疏 Tail-4bit 按需加载与精算（整块无幸存时直接零开销跳过！）
    // =========================================================================
    // 2a. 统计本 tile 是否有任意幸存候选；仅加载 smem_survive_mask[c] != 0 的候选 Tail 码
    uint32_t any_survive = 0u;
    if (tid < 16) any_survive = (smem_survive_mask[tid] != 0u) ? (1u << tid) : 0u;
    // 用 __ballot_sync 快速判断整块是否全空（全空则直接 continue 到下一 16 候选）
    unsigned tile_active_cands = __ballot_sync(0xFFFFFFFFu, (lane < valid_c) && (smem_survive_mask[lane] != 0u));
    if (tile_active_cands == 0u) {
        continue;  // 整块跳过：0 次 Tail HBM 读取，0 次解包计算！
    }

    // 2b. 仅对 tile_active_cands 中置位的候选，64 线程协作加载其 4-bit 压缩码到 smem_c_tail_buf
    // （当幸存候选数很少，如 1~3 个时，总 HBM 读取量极小）
    int active_mask = tile_active_cands;
    while (active_mask) {
        int c = __ffs(active_mask) - 1;
        active_mask &= (active_mask - 1);
        // 64 线程协作拷贝第 c 个候选的 D2/2 字节（uint32 向量化）
        const uint32_t* src = reinterpret_cast<const uint32_t*>(tail_codes + (c_base + c) * (D2 / 2));
        uint32_t* dst = reinterpret_cast<uint32_t*>(smem_c_tail_buf + c * (D2 / 2));
        for (int w = tid; w < (D2 / 8); w += 64) {
            dst[w] = src[w];
        }
    }
    __syncthreads();  // [Sync 4] 幸存候选 Tail 码就绪

    // 2c. 每查询独占线程（lane < 16）只对自己保留的 my_cand_mask 执行 4-bit 标量点积并更新 Top-K
    if (lane < 16 && my_cand_mask != 0u) {
        const int local_q = warp_id * 16 + lane;
        const half2* q_tail_h2 = reinterpret_cast<const half2*>(smem_q_tail + local_q * D2);
        const float* row_s1 = smem_scores + local_q * 16;

        uint16_t m = my_cand_mask;
        while (m) {
            int c = __ffs(m) - 1;
            m &= (m - 1);

            const uint8_t* c_bytes = smem_c_tail_buf + c * (D2 / 2);
            float dot_tail_raw = 0.0f;
            #pragma unroll 4
            for (int j = 0; j < D2 / 2; ++j) {
                uint8_t b = c_bytes[j];
                float2 q2 = __half22float2(q_tail_h2[j]);
                dot_tail_raw = fmaf(q2.x, float(b & 0x0Fu), dot_tail_raw);
                dot_tail_raw = fmaf(q2.y, float(b >> 4),    dot_tail_raw);
            }
            float r_scale = __half2float(smem_c_meta[c].y);
            float final_score = my_c_score + row_s1[c] + r_scale * (dot_tail_raw - my_q_bias);

            // 与 twowarp_v9.cu 一致的稳定插入排序更新寄存器 Top-K
            if (final_score > top_scores[K - 1]) {
                insert_topk_register<K>(top_scores, top_indices, final_score, c_base + c);
            }
        }
    }
    __syncthreads();  // [Sync 5] 保护 smem_scores / smem_c_tail_buf，准备进入下一轮 tile
}

// 写出每簇局部 Top-K 到全局 output_scores / output_indices
if (lane < 16 && (warp_id * 16 + lane) < valid_q_count) {
    write_local_topk<K>(output_scores, output_indices, q_task_start + warp_id * 16 + lane,
                        top_scores, top_indices);
}

```

### 5.4 针对 Stage 2 Warp 分化的进阶优化选项（Phase 2b）

在上面基础版 `stpq_v1.cu` 中，步骤 `2c` 由 `lane < 16` 各自循环自己的 `my_cand_mask`。若同一 warp 内 16 条查询幸存候选数不均（例如某 1 条查询幸存 4 个，其余 15 条幸存 0 个），会出现轻微的 warp 负载不均。若 Nsight Compute 剖析发现步骤 `2c` 占比超过 25%，可立刻启用 **Warp-Cooperative Sparse Tail（`stpq_v2.cu`）**：

* 遍历 `warp_active_cands`（本 warp 16 条查询的幸存候选并集）；对每个幸存候选 `c`，由**全部 32 个线程协作**分摊该候选的 `D2` 维（每线程仅算 `D2/32` 维，寄存器广播给有需求的查询，再用 `__shfl_down_sync` 归约）。这样即使只有 1 条查询幸存，32 个线程也 100% 满载，彻底消除分化。

## 6. 仓库目录规划与 VLDB 消融实验矩阵

### 6.1 建议新增文件（保持与现有生产代码隔离）

* `baseline/stpq/README.md`：记录实验命令、配置与阶段结论。

* `baseline/stpq/offline_feasibility.py`：Phase 0 离线剪枝率与理论加速评估脚本。

* `baseline/stpq/quantize.py`：PCA 训练、Head-FP16 + Tail-4bit/2bit 编码与按簇重排。

* `baseline/stpq/stpq_v1.cu`：两阶段渐进剪枝 CUDA kernel（支持 Top-K 与固定阈值 $\tau$ 两种编译宏）。

* `baseline/stpq/query.py`：PyTorch 扩展编译、查询旋转、复用 `baseline/query_kernels/routing.py` 调度与全局 Top-K 归并。

* `baseline/stpq/bench.py`：同分区统一评测脚本，结果输出至 `V100/stpq/`（图表遵循 `AGENTS.md` 规范：仅 PNG，标注 `recall@10` 与 `QPS`）。

### 6.2 面向 VLDB 论文的消融实验矩阵

| 消融维度 | 对比配置 | 验证目标 | 
| ----- | ----- | ----- | 
| **1. 核心有效性（固定同分区）** | `ScaNN+FP16` vs `ScaNN+RaBitQ(8b)` vs `ScaNN+STPQ` vs `cuVS IVF-RaBitQ` | 证明 STPQ 是唯一在 V100 上**同时减显存（>50%）且 QPS-Recall@10 反超 FP16** 的量化方案。 | 
| **2. 分区正交性（2×2 消融）** | `{KMeans / E-means / ScaNN}` × `{FP16, STPQ}` | 证明 STPQ 与粗分区解耦，且叠加各向异性分区收益可累加。 | 
| **3. 谱分层与比特消融** | `D1 ∈ {16, 32, 48, 64}`；`Tail ∈ {4-bit, 2-bit, FP16-no-prune}`；`α ∈ {1.0, 0.7, 0.5}` | 量化 Head 零解码比例、Tail 压缩率与松弛因子对 QPS-Recall 帕累托前沿的影响。 | 
| **4. 旋转方式对照** | `随机正交旋转（RaBitQ 风格）` vs `残差 PCA 旋转（STPQ）` | 证明能量集中到 Head 是高剪枝率的必要条件（随机旋转会摧毁 Stage 1 剪枝率）。 | 
| **5. 多查询聚批与任务场景** | `query-sort: none vs pc1`；`ANNS (batch=1k/10k)` vs `语义去重 (τ=0.85/0.95)` | 展示固定阈值去重下的超高剪枝率，以及查询聚批对缓解 32-query 并集膨胀的效果。 | 
