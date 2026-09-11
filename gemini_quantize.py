import gc
import torch
from threading import Thread
import numpy as np
# import h5py
import json
import os
import torch
import time
import logging

# from viztracer import VizTracer
from torch.utils import benchmark
from torch.cuda import nvtx
# from torch.utils.tensorboard import SummaryWriter
from torch.cuda import profiler as cuda_prof
from torch.profiler import profile, record_function, ProfilerActivity, tensorboard_trace_handler
from torch.cuda.amp import autocast, GradScaler
from collections import defaultdict
import pdb
import threading
import torch._dynamo

torch._dynamo.config.suppress_errors = True
torch._dynamo.config.capture_scalar_outputs = True
import torch.nn.functional as F

class ExtendedRaBitQQuantizer:
    def __init__(self, dim, ex_bits=8, device='cuda', rounding_mode='floor'):
        self.original_dim = dim
        self.D = ((dim + 63) // 64) * 64  # 向上取整到 64 的倍数
        self.B = ex_bits
        self.device = device
        if rounding_mode not in {"floor", "round"}:
            raise ValueError("rounding_mode must be 'floor' or 'round'")
        self.rounding_mode = rounding_mode

        # 生成随机正交旋转矩阵 P
        torch.manual_seed(100)
        H = torch.randn(self.D, self.D, device=device)
        Q, _ = torch.linalg.qr(H)
        self.P = Q.T

        self.max_int = (1 << self.B) - 1
        print(f"RaBitQ Initialized: {dim}->{self.D} dim, {ex_bits}-bit, rounding={rounding_mode}")

    def preprocess_data(self, data, centroids, assignments):
        """全局预处理：Padding -> 旋转 -> 残差计算 -> 归一化"""
        # 1. 维度填充
        if self.original_dim < self.D:
            pad = self.D - self.original_dim
            data = F.pad(data, (0, pad))
            centroids = F.pad(centroids, (0, pad))

        # 2. 获取对应的中心点
        assigned_centroids = centroids[assignments]

        # 3. 旋转 (注意：先旋转数据和中心，再相减，等价于先减再旋转，但工程上这样写方便复用 P)
        data_rotated = torch.matmul(data, self.P)
        centroids_rotated = torch.matmul(assigned_centroids, self.P)

        # 4. 计算残差 (Residuals in Rotated Space)
        residuals_rotated = data_rotated - centroids_rotated
        norms = torch.norm(residuals_rotated, p=2, dim=1) # (N,)
        # 记录符号位 (用于后续恢复)
        bin_XP = (residuals_rotated > 0)

        # 5. 归一化 (Normalize)
        # o' = residuals_rotated / norm
        o_prime = F.normalize(residuals_rotated, p=2, dim=1, eps=1e-8)

        return o_prime, bin_XP, norms

    def find_optimal_t_grid_search(self, o_prime_batch, num_candidates=128):
        # Batch, D = o_prime_batch.shape
        max_vals, _ = o_prime_batch.max(dim=1, keepdim=True)
        max_vals = torch.clamp(max_vals, min=1e-6)

        # 【关键修复】Limit 减半，留出一半给负数空间
        limit = (self.max_int - 1) / 2.0  # approx 127
        #因为每个数据点的max_val不一样，所以t_start t_end是数组
        t_start = (limit / 3.0) / max_vals
        t_end = (limit + 10.0) / max_vals

        steps = torch.linspace(0, 1, num_candidates, device=self.device).unsqueeze(0)
        # 把 [0,1] 区间进行 N−1 等分，生成 N 个均匀分布的离散采样点。
        t_candidates = t_start.unsqueeze(1) + steps.unsqueeze(2) * (t_end - t_start).unsqueeze(1)
        # 并行为 Batch 中具有不同取值范围（t start,t end不同）的每一个样本，分别生成了等比例位置的候选 t 值序列
        scaled = o_prime_batch.unsqueeze(1) * t_candidates
        # ycur = t * o'
        # Clamp 到单侧幅度限制内
        k = torch.floor(scaled + 1e-5)
        k = torch.clamp(k, 0, limit)

        k_plus_half = k + 0.5 # 实际采用ycur+0.5
        numerator = (k_plus_half * o_prime_batch.unsqueeze(1)).sum(dim=2) # ⟨y𝑐𝑢𝑟, o′⟩
        sqr_denominator = (k_plus_half ** 2).sum(dim=2) # ||ycur||^2
        scores = numerator / torch.sqrt(sqr_denominator + 1e-10) # score = ⟨y𝑐𝑢𝑟, o′⟩/||ycur||

        best_indices = torch.argmax(scores, dim=1)
        best_t = torch.gather(t_candidates, 1, best_indices.view(-1, 1, 1)).squeeze(1)

        return best_t

    def quantize_batch(
        self,
        data,
        centroids,
        assignments,
        chunk_size=5000,
        num_candidates=128,
        return_elapsed=False,
        verbose=True,
        synchronize=True,
        rounding_mode=None,
    ):
        N, _ = data.shape
        all_codes = []
        all_scales = []
        all_norms = [] # --- 新增容器 ---
        active_rounding_mode = rounding_mode or self.rounding_mode
        if active_rounding_mode not in {"floor", "round"}:
            raise ValueError("rounding_mode must be 'floor' or 'round'")

        def sync_if_needed():
            if synchronize and isinstance(data, torch.Tensor) and data.is_cuda:
                torch.cuda.synchronize(data.device)

        if verbose:
            print(f"Start quantization for {N} vectors...")
        sync_if_needed()
        start_t = time.perf_counter()

        o_prime_global, bin_XP_global, norms_global = self.preprocess_data(data, centroids, assignments)

        for i in range(0, N, chunk_size):
            end = min(i + chunk_size, N)
            o_chunk = o_prime_global[i:end]
            bin_chunk = bin_XP_global[i:end]
            # --- 保存 Norms ---
            chunk_norms = norms_global[i:end]
            all_norms.append(chunk_norms)

            abs_o_chunk = o_chunk.abs()
            best_t = self.find_optimal_t_grid_search(abs_o_chunk,num_candidates)

            limit = (self.max_int - 1) // 2
            scaled_abs_o = abs_o_chunk * best_t
            if active_rounding_mode == "floor":
                k_best = torch.floor(scaled_abs_o + 1e-5)
            else:
                k_best = torch.round(scaled_abs_o)
            k_best = torch.clamp(k_best, 0, limit)
            k_int = k_best.to(torch.int32)

            # 【关键修复】Offset Binary 映射
            # 正数映射到 [128, 255]
            pos_codes = 128 + k_int
            # 负数映射到 [0, 127] (注意 127 - k 是倒序的，幅度越大值越小)
            neg_codes = 127 - k_int

            final_codes = torch.where(bin_chunk, pos_codes, neg_codes) # shape(N,D) same with bin_chunk
            # torch.where(condition, x, y) 的作用是：对于 Tensor 中的每个元素，
            # 如果 condition 为 True，取 x 的值；否则取 y 的值。
            final_codes = torch.clamp(final_codes, 0, 255)  # Double safe

            all_codes.append(final_codes.to(torch.uint8))

            # 计算 Scale (ip_norm)
            # scale = 1 / sum((k+0.5) * |o|)
            k_plus_half = k_best + 0.5
            numerator = (k_plus_half * abs_o_chunk).sum(dim=1) #⟨y_bar, o′⟩ ybar就是y_best
            ip_norm = 1.0 / numerator
            all_scales.append(ip_norm)

        codes = torch.cat(all_codes)
        scales = torch.cat(all_scales)
        norms = torch.cat(all_norms)

        sync_if_needed()
        elapsed_s = time.perf_counter() - start_t
        self.last_quantize_elapsed_s = elapsed_s

        if verbose:
            print(f"Quantization finished in {elapsed_s:.2f}s")
        if return_elapsed:
            return codes, scales, norms, elapsed_s
        return codes, scales, norms

def read_fbin(filename, start_idx=0, chunk_size=None):
    """ Read *.fbin file that contains float32 vectors """
    with open(filename, "rb") as f:
        nvecs, dim = np.fromfile(f, count=2, dtype=np.int32)
        nvecs = (nvecs - start_idx) if chunk_size is None else min(chunk_size, nvecs - start_idx)
        arr = np.fromfile(f, count=nvecs * dim, dtype=np.float32,
                          offset=start_idx * 4 * dim)
    return arr.reshape(nvecs, dim)


def read_ibin(filename, start_idx=0, chunk_size=None):
    """ Read *.ibin file that contains int32 vectors """
    with open(filename, "rb") as f:
        nvecs, dim = np.fromfile(f, count=2, dtype=np.int32)
        nvecs = (nvecs - start_idx) if chunk_size is None else min(chunk_size, nvecs - start_idx)
        arr = np.fromfile(f, count=nvecs * dim, dtype=np.int32,
                          offset=start_idx * 4 * dim)
    return arr.reshape(nvecs, dim)


# ==========================================
# 4. Main Function (Debug & Verify)
# ==========================================
# if __name__ == "__main__":
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     print(f"Using device: {device}")
#
#     # --- 路径配置 ---
#     base_path = "Text2Image/base.1M.fbin"
#     query_path = "Text2Image/query.public.100K.fbin"
#     groundtruth_path = "Text2Image/my_groundtruth.ibin"
#
#     # --- 加载数据 ---
#     print("Loading datasets...")
#     # 限制数据量以加速调试 (1M base, 1k query)
#     dataset = read_fbin(base_path, chunk_size=1000000)
#     dataset = torch.tensor(dataset).to(device)
#
#     # 归一化 (IVF-RaBitQ 要求数据归一化)
#     dataset_norms = torch.norm(dataset, p=2, dim=1, keepdim=True)
#     dataset_normalized = dataset / dataset_norms
#     print(f"Dataset loaded: {dataset_normalized.shape}")
#
#     # --- 聚类 (加载缓存或重新训练) ---
#     CACHE = 'kmeans_cache.pt'
#     if os.path.exists(CACHE):
#         print(f"Loading KMeans centers from {CACHE}...")
#         ckpt = torch.load(CACHE, weights_only=False)
#         cluster_centers = ckpt['centers']
#         primary_assignments = ckpt['assignments']
#     else:
#         print("Training KMeans (Anisotropic)...")
#         start = time.time()
#         cluster_centers, primary_assignments, _, _ = kmeans_anisotropic_memory_efficient(
#             dataset_normalized, num_clusters=2000, max_iters=20, T=0.1  # 减少迭代次数以加速 Debug
#         )
#         torch.save(
#             {'centers': cluster_centers, 'assignments': primary_assignments, 'inverted_index': None, 'losses': None},
#             CACHE)
#         print(f"KMeans finished in {time.time() - start:.2f}s")
#
#     # --- 执行量化 (Quantization) ---
#     print("\nRunning ExtendedRaBitQ Quantization...")
#     quantizer = ExtendedRaBitQQuantizer(dim=dataset_normalized.shape[1], ex_bits=8, device=device)
#
#     rabitq_codes, rabitq_scales = quantizer.quantize_batch(
#         dataset_normalized,
#         cluster_centers,
#         primary_assignments
#     )
#
#     print(f"Codes shape: {rabitq_codes.shape}, Scales shape: {rabitq_scales.shape}")
#     print(f"code0:{rabitq_codes[0]}")
#     # ==========================================
#     # 5. Debug: 验证量化质量 (Reconstruction)
#     # ==========================================
#     print("\n" + "=" * 40)
#     print("[Debug] Verifying Quantization Quality")
#     print("=" * 40)
#
#     # 随机取 10 个样本进行验证
#     num_samples = 10000
#     check_ids = torch.randint(0, dataset_normalized.size(0), (num_samples,))
#
#     # 取出相关数据
#     chk_codes = rabitq_codes[check_ids].float().to(device)
#     chk_scales = rabitq_scales[check_ids].unsqueeze(1).to(device)
#     chk_assignments = primary_assignments[check_ids]
#     chk_centers = cluster_centers[chk_assignments].to(device)
#     chk_orig = dataset_normalized[check_ids].to(device)
#
#     P_chk = quantizer.P.to(device)
#
#     # --- 核心恢复逻辑 ---
#     # 1. 恢复 y (Offset Binary 逆映射)
#     # 之前: pos = 128 + k, neg = 127 - k
#     # 统一公式近似为: k_approx = code - 127.5
#     # 更精确的恢复：
#     # 如果 code >= 128: 正数, k = code - 128, y_val = k + 0.5
#     # 如果 code <= 127: 负数, k = 127 - code, y_val = -(k + 0.5)
#     # 让我们用简单的线性近似验证 (ExRaBitQ 论文公式 12 的逆过程)
#     # 公式 12: <o, q> = scale * (<y_u, q'> - bias)
#     # 这意味着 y_u 实际上就代表了去中心化的 y
#
#     # 简单恢复：Code - 127.5
#     y_recovered = chk_codes - 127.5
#
#     # 2. 恢复 o' (o_prime = y_recovered * scale)
#     o_prime_recon = y_recovered * chk_scales
#
#     # 3. 逆旋转 (o_res = o' @ P.T)
#     o_res_recon = torch.matmul(o_prime_recon, P_chk.T)
#
#     # 4. 处理 Padding (切片回原始维度)
#     orig_dim = dataset_normalized.shape[1]
#     if o_res_recon.shape[1] > orig_dim:
#         o_res_recon = o_res_recon[:, :orig_dim]
#
#     # 5. 加上中心点
#     o_recon = o_res_recon + chk_centers
#
#     # --- 计算相似度 ---
#     cos_sim = F.cosine_similarity(o_recon, chk_orig)
#     #print(f"Sample IDs: {check_ids.cpu().tolist()}")
#     #print(f"Reconstruction Cosine Similarity:\n{cos_sim.cpu().numpy()}")
#
#     avg_sim = cos_sim.mean().item()
#     print(f"\n>> Average Cosine Similarity: {avg_sim:.4f}")
#
#     if avg_sim > 0.90:
#         print("✅ SUCCESS: Quantization logic is correct!")
#     else:
#         print("❌ FAILURE: Quantization quality is poor. Check mapping logic again.")
