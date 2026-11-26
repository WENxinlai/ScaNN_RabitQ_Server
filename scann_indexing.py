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
from gemini_quantize import ExtendedRaBitQQuantizer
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
seed = 100  # 你可以换成任何固定的整数

# 设置 PyTorch 随机种子
torch.manual_seed(seed)

# 如果使用 CUDA，还需要加上这个（确保 CUDA 上的随机性也被固定）
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# tracer = VizTracer()


class Timer:
    def __init__(self):
        self.start_time = 0
        self.end_time = 0

    def start(self):
        self.start_time = time.time()

    def end(self):
        self.end_time = time.time()
        return self.end_time - self.start_time


def compute_eta(data, T):
    """
    Compute eta based on the anisotropic cost formula.

    Args:
        data (torch.Tensor): Shape (n, d), dataset of n points with dimension d.
        T (float): Threshold parameter.

    Returns:
        torch.Tensor: Shape (n,), computed eta for each data point.
    """
    # Step 1: Compute squared L2 norms (|x|^2) for each data point
    squared_l2_norms = torch.norm(data, p=2, dim=1) ** 2  # Shape: (n,)

    # Step 2: Calculate parallel cost
    parallel_cost = (T ** 2) / squared_l2_norms  # Shape: (n,)

    # Step 3: Calculate perpendicular cost
    dims = data.size(1)  # Number of dimensions (d)
    perpendicular_cost = (1.0 - (T ** 2) / squared_l2_norms) / (dims - 1)  # Shape: (n,)

    # Step 4: Compute eta (ratio of parallel_cost to perpendicular_cost)
    eta = parallel_cost / perpendicular_cost  # Shape: (n,)

    eta = eta.unsqueeze(1)  # Shape: (n, 1)
    return eta


"""key insight of batch loss optimization:
delete useless 3-d intermediate parameters: batch_residuals、r_orthogonal
most important: batch_residuals_norm、 parallel_loss
torch.mm计算内积
"""



def update_cluster_centers(data, assignments, num_clusters, cluster_centers, T, eta_weight=None):
    """
    Update cluster centers using the closed-form solution (Theorem 4.2).

    Args:
        data (torch.Tensor): Shape (n, d), dataset of n points with dimension d.
        assignments (torch.Tensor): Shape (n,), cluster assignments for each datapoint.
        num_clusters (int): Number of clusters.
        T (float): Threshold parameter for computing h_parallel and h_perpendicular.

    Returns:
        torch.Tensor: Updated cluster centers of shape (k, d).
    """
    n, d = data.size()  # Number of data points, dimension

    if assignments.device != data.device:
        assignments = assignments.to(data.device)

    # Sort assignments and compute boundaries for clusters
    sorted_assignments, indices = torch.sort(assignments)
    boundaries = torch.searchsorted(sorted_assignments, torch.arange(num_clusters + 1, device=assignments.device))

    # # Compute eta for each data point
    # eta_tensor = compute_eta(data, T)  # Shape: (n, 1)
    if eta_weight is None:
        eta_tensor = compute_eta(data, T)  # Shape: (n, 1)
    else:
        if eta_weight.device != data.device:
            eta_weight = eta_weight.to(data.device)
        eta_tensor = eta_weight  # Shape: (n, 1)
    eta = eta_tensor[0]  # Now eta is a scalar value

    # Precompute norms and related variables

    norms = torch.norm(data, p=2, dim=1)  # Norms of all data points
    norms_pow = norms ** (0.5 * (eta - 3))
    fill_zero = torch.tensor(1.0 if eta == 1 else 0.0, device=data.device, dtype=norms.dtype)
    norms_pow = torch.where(norms < 1e-20, fill_zero, norms_pow)
    norms_eta1 = norms ** (eta - 1)
    norms_eta1 = torch.where(norms < 1e-20, fill_zero, norms_eta1)

    # Loop through each cluster
    lambda_reg = 1e-8  # larger: 1e-6  # Regularization term for numerical stability
    for k in range(num_clusters):
        # Get the indices of the points assigned to cluster k
        cluster_indices = indices[boundaries[k]:boundaries[k + 1]]
        if cluster_indices.numel() == 0:
            # 如果是空簇，保持原来的中心不变，或者显式置零
            # cluster_centers[k] = torch.zeros(d, device=data.device)
            continue
        # Extract the data points assigned to cluster k
        cluster_data = data[cluster_indices]  # Shape: (num_points_in_cluster, d)
        norms_pow_k = norms_pow[cluster_indices]  # Shape: (num_points_in_cluster,)
        norms_eta1_k = norms_eta1[cluster_indices]  # Shape: (num_points_in_cluster,)

        # Compute cluster-specific dp_norm_sum = sum ||x||^{eta-1} over cluster
        dp_norm_sum = norms_eta1_k.sum()  # scalar, per-cluster

        X = cluster_data * norms_pow_k.view(-1, 1)  # Shape: (num_points_in_cluster, d)
        # Compute the matrix to invert
        xtx = torch.mm(X.T, X)  # X^T X (shape: d, d)

        norm_weighted_dp_sum = (cluster_data * norms_eta1_k.view(-1, 1)).sum(dim=0)  # Shape: (d,)

        to_invert = dp_norm_sum * torch.eye(d, device=data.device) + (eta - 1) * xtx  # Shape: (d,d)
        to_invert += lambda_reg * torch.eye(d, device=data.device)

        # Solve for the new center (cj*) using the closed-form solution
        # inv_matrix = torch.linalg.inv(to_invert)  # Inverse of the matrix to invert
        # cluster_center = eta * torch.matmul(inv_matrix, norm_weighted_dp_sum)  # Shape: (d,)
        try:
            # 尝试 Cholesky 分解
            L = torch.linalg.cholesky(to_invert)
            # 使用 cholesky_solve 求解 cj*
            cluster_center = eta * torch.cholesky_solve(norm_weighted_dp_sum.unsqueeze(1), L).squeeze(1)
        except RuntimeError as e:
            cluster_center = eta * torch.linalg.solve(to_invert, norm_weighted_dp_sum)
        # cluster_center = eta * torch.linalg.solve(to_invert, norm_weighted_dp_sum)
        # Store the updated center for cluster k
        cluster_centers[k] = cluster_center

    return cluster_centers



def compute_anisotropic_loss_batch_optim_chunked(data, centers, T, eta_weight=None, batch_size=1000,
                                                 cluster_chunk_size=500):
    """
    分块处理cluster维度，避免一次性分配巨大的losses矩阵
    """
    num_data_points = data.size(0)
    num_clusters = centers.size(0)
    device = data.device

    # 最终的分配结果
    assignments = torch.full((num_data_points,), -1, dtype=torch.long, device=device)
    min_losses = torch.full((num_data_points,), float('inf'), device=device)

    # Precompute eta if needed
    if eta_weight is None:
        eta = compute_eta(data, T)
    else:
        if eta_weight.device != data.device:
            eta_weight = eta_weight.to(data.device)
        eta = eta_weight

    # 分块处理clusters
    for cluster_start in range(0, num_clusters, cluster_chunk_size):
        cluster_end = min(cluster_start + cluster_chunk_size, num_clusters)
        centers_chunk = centers[cluster_start:cluster_end]  # (chunk_size, d)

        # 为当前cluster chunk计算losses
        chunk_losses = torch.zeros(num_data_points, centers_chunk.size(0), device=device)
        centers_norm_sq = torch.norm(centers_chunk, p=2, dim=1, keepdim=True) ** 2

        # 分batch处理数据点
        for batch_start in range(0, num_data_points, batch_size):
            batch_end = min(batch_start + batch_size, num_data_points)
            batch_data = data[batch_start:batch_end]
            batch_eta = eta[batch_start:batch_end]

            x_norm_sq = torch.norm(batch_data, p=2, dim=1, keepdim=True) ** 2
            x_dot_centers = torch.mm(batch_data, centers_chunk.T)

            residual_norm_sq = x_norm_sq + centers_norm_sq.T - 2 * x_dot_centers
            parallel_loss = (x_norm_sq - x_dot_centers).pow(2) / x_norm_sq.clamp(min=1e-8)
            batch_loss = batch_eta * parallel_loss + (residual_norm_sq - parallel_loss)

            chunk_losses[batch_start:batch_end] = batch_loss

        # 更新全局最小损失和分配
        chunk_min_losses, chunk_min_indices = chunk_losses.min(dim=1)

        # 调整索引到全局cluster ID
        chunk_min_indices += cluster_start

        # 更新全局最优
        update_mask = chunk_min_losses < min_losses
        min_losses[update_mask] = chunk_min_losses[update_mask]
        assignments[update_mask] = chunk_min_indices[update_mask]

        # 清理内存
        del chunk_losses
        torch.cuda.empty_cache()

    return assignments, min_losses


def kmeans_anisotropic_memory_efficient(data, num_clusters, max_iters=100, T=0.2, tol=1e-5,
                                      *, backend="reference", diagnostics=None, **backend_options):
    if backend != "reference":
        if backend not in ("cuda_compatible", "cuda_batched", "cuda_incremental", "cuda_winner"):
            raise ValueError(f"Unknown index build backend: {backend}")
        from baseline.index_build_kernels.optimized import kmeans
        return kmeans(data, num_clusters, max_iters, T, tol,
                      update_mode=backend.removeprefix("cuda_"),
                      diagnostics=diagnostics, **backend_options)
    if diagnostics is not None or backend_options:
        raise ValueError("Reference backend does not accept optimized options")
    n, d = data.size()
    random_indices = torch.randperm(n)[:num_clusters]
    cluster_centers = data[random_indices]
    eta_weight = compute_eta(data, T)

    for i in range(max_iters):
        # 使用内存高效的损失计算
        new_assignments, min_losses_per_point = compute_anisotropic_loss_batch_optim_chunked(
            data, cluster_centers, T, eta_weight,
            batch_size=1000, cluster_chunk_size=500
        )

        # 更新cluster centers
        old_centers = cluster_centers.clone()
        cluster_centers = update_cluster_centers(data, new_assignments, num_clusters, cluster_centers, T, eta_weight)
        center_shift = torch.norm(cluster_centers - old_centers, p='fro')

        # print(f"Iter {i + 1}, Loss: {total_loss:.4f}, Shift: {center_shift:.6f}")

        if center_shift < tol:
            print(f"Converged in {i + 1} iterations")
            break

    # Post-processing
    sorted_assignments, indices = torch.sort(new_assignments)
    boundaries = torch.searchsorted(sorted_assignments, torch.arange(num_clusters + 1, device=data.device))
    inverted_index = {k: indices[boundaries[k]:boundaries[k + 1]] for k in range(num_clusters)}

    return cluster_centers, new_assignments, inverted_index, min_losses_per_point


def compute_normalized_residual(data_points, centroids):
    """
    Compute normalized residuals for data points and their corresponding centroids.

    Parameters:
        data_points (torch.Tensor): Tensor of shape (n, d) or (d,), representing data points.
        centroids (torch.Tensor): Tensor of shape (n, d) or (d,), representing corresponding centroids.

    Returns:
        torch.Tensor: Normalized residuals of shape (n, d) or (d,).
    """
    # Ensure data_points and centroids have the same shape
    assert data_points.shape == centroids.shape, "Shapes of data points and centroids must match"
    # print(f"Dataset device: {data_points.device}")
    # print(f"Cluster centers device: {centroids.device}")
    # If inputs are 1D (d,), reshape them to (1, d) for consistent handling
    if data_points.dim() == 1:
        data_points = data_points.unsqueeze(0)
        centroids = centroids.unsqueeze(0)

    # Calculate the residuals
    residuals = data_points - centroids  # Shape (n, d)

    # Compute the squared norm along dimension d for each data point
    sqnorm = torch.sum(residuals ** 2, dim=1, keepdim=True)  # Shape (n, 1)

    # Avoid division by zero by setting very small norms to 1 (we'll set their residuals to 0 later)
    sqnorm = torch.where(sqnorm < 1e-7, torch.tensor(1.0, device=sqnorm.device), sqnorm)

    # Normalize the residuals by their norms
    normalized_residuals = residuals / torch.sqrt(sqnorm)  # Shape (n, d)

    # Create a mask for very small norms and expand it to (n, d)
    small_norm_mask = (sqnorm < 1e-7).expand_as(normalized_residuals)

    # Set residuals to zero where sqnorm was too small
    normalized_residuals[small_norm_mask] = 0.0

    # If the input was originally 1D, return a 1D result
    if normalized_residuals.shape[0] == 1:
        return normalized_residuals.squeeze(0)

    return normalized_residuals




def compute_recall_torch(neighbors, true_neighbors):
    # Ensure input tensors have the correct dimensions
    if neighbors.ndim == 1:
        neighbors = neighbors.unsqueeze(0)
    if true_neighbors.ndim == 1:
        true_neighbors = true_neighbors.unsqueeze(0)

    # Initialize a list to store recall values for each row
    recalls = []

    # Calculate recall for each row
    for gt_row, row in zip(true_neighbors, neighbors):
        # Use broadcasting to find intersections
        intersection = (gt_row.unsqueeze(1) == row.unsqueeze(0)).any(dim=1)
        recall = intersection.sum().item() / gt_row.size(0)  # Recall for this row
        recalls.append(recall)
    average_recall = sum(recalls) / len(recalls)
    # Convert the list of recalls to a tensor
    return average_recall, torch.tensor(recalls)


def compute_recall_tensor(neighbors, true_neighbors):
    """
    Computes recall as the fraction of true neighbors found in the nearest neighbors.
    Arguments:
        neighbors (torch.Tensor): Tensor of nearest neighbor indices, shape (k,)
        true_neighbors (torch.Tensor): Tensor of true neighbor indices, shape (m,)
    Returns:
        float: Recall value
    """
    # Step 1: Remove duplicates from neighbors
    unique_neighbors = torch.unique(neighbors)  # Ensure no duplicate neighbors

    # Step 2: Find common elements between neighbors and true_neighbors
    common_elements = torch.isin(unique_neighbors, true_neighbors)  # Boolean mask
    num_common_elements = common_elements.sum().item()  # Count of common elements

    # Step 2: Compute recall
    return num_common_elements / true_neighbors.size(0)

DEVICE = torch.device("cuda")




def multi_arange_chunk_fast(starts, ends):
    """
    假定所有 ends > starts，无空簇。
    向量化生成连接的 arange 张量。
    """

    device = starts.device
    # 每个区间的长度
    sz = ends - starts  # (N,)

    # 计算 prefix sum，插入一个 0，得到 N+1 长度
    ptr = torch.cat([
        torch.zeros(1, device=device, dtype=starts.dtype),
        sz.cumsum(0)
    ])  # (N+1,)

    # 扁平后总大小
    # total_size = ptr[-1].item()
    total_size = ptr[-1]
    # 生成 [0, total_size) 的连续索引
    vals = torch.arange(total_size, device=device)  # (total_size,)

    # 对每个 val，找到它属于哪个区间
    range_indices = torch.searchsorted(ptr, vals, right=True) - 1  # (total_size,)

    # 将扁平索引映射回原始值：start + (偏移)
    result = starts[range_indices] + (vals - ptr[range_indices])

    return result


def search_batch_topk_mean_cap_reordered_fast(
        queries: torch.Tensor,
        cluster_centers: torch.Tensor,
        # NOTE: Using the new, reordered data assets
        data_reordered: torch.Tensor,
        original_indices_reordered: torch.Tensor,
        offset_reordered: torch.Tensor,
        topc: int = 80,
        topk: int = 10,
        internal_chunk_size: int = 256,
        candidate_chunk_size: int = 1024,
) :
    """
    Fully optimized version using:
    1. Vectorized index generation (`multi_arange_chunk_optimized`).
    2. Pre-reordered data for coalesced memory access during scoring.
    original_indices_reordered: 是为了还原出原始data张量里的 ID；
    最终 indices 要拿去和 true_neighbors 比较，因此 必须是原始 data 上的索引。
    """
    device = queries.device
    Nq, d = queries.shape
    index_dtype = torch.long

    out_indices = []
    out_scores = []

    for q_start in range(0, Nq, internal_chunk_size):
        q_end = min(Nq, q_start + internal_chunk_size)
        B = q_end - q_start
        if B == 0:
            continue
        q_chunk = queries[q_start:q_end]

        # 1) TopC Clustering
        _, topc_ids = torch.topk(q_chunk @ cluster_centers.T, topc, dim=1)

        # 2) Get candidate indices from the reordered offsets
        flat_ids = topc_ids.reshape(-1)
        # 把上一步找到的所有簇ID展平
        # offset_reordered是data_reordered里每个簇的起止位置
        starts = offset_reordered[flat_ids]
        ends = offset_reordered[flat_ids + 1]
        # offset_reordered ：类csr的偏移量格式，记录每个簇在data_reordered数据集中的起始和结束位置
        # 根据topc_ids查offset_reordered表得到所有候选簇的starts和ends起止位置。

        candidate_indices = multi_arange_chunk_fast(starts, ends)
        # multi_arange_chunk_fast，任务是同时取出多个连续的区间
        # 采用向量化操作把所有候选数据点索引取出拼接成一个一维长向量

        # 3) Calculate candidate counts and cap (Unchanged)
        sizes = (ends - starts).view(B, topc)
        query_num_cands = sizes.sum(dim=1)
        mean_cap = max(1, int(query_num_cands.float().mean().item()))

        # 4) Pad/truncate candidate indices
        col_indices = torch.arange(mean_cap, device=device)
        # 创建一个简单的行向量 [0, 1, 2, ..., mean_cap-1]
        mask = col_indices.unsqueeze(0) < query_num_cands.unsqueeze(1)
        # 生成一个形状为 (B, mean_cap) 的布尔矩阵 mask。
        # mask 的第 i 行，前 query_num_cands[i] 个元素为 True，其余为 False。
        # 标记了最终二维矩阵中哪些位置是有效的候选点，哪些是需要填充的无效位置。
        query_starts = torch.cat([
            torch.zeros(1, device=device, dtype=torch.long),
            query_num_cands.cumsum(0)
        ])[:-1]
        indices_abs = query_starts.unsqueeze(1) + col_indices.unsqueeze(0)
        # (B, mean_cap)
        # indices_abs的第 i 行第 j 列的值，就是 query_starts[i] + j。
        # 第i个查询的第j个候选点对应在一维向量candidate_indices 中的绝对索引。
        padded_reordered_indices = torch.zeros((B, mean_cap), dtype=index_dtype, device=device)
        # (B, mean_cap) 的目标矩阵
        valid_abs = indices_abs[mask] #valid_abs是一个一维向量 长度等于mask里True的个数
        padded_reordered_indices.masked_scatter_(mask, candidate_indices[valid_abs])
        # 这个函数会根据 mask，将第二个参数（我们取出的真实索引值）按顺序填充到第一个参数
        # （padded_reordered_indices）中 mask 为 True 的位置。

        # if valid_abs.numel() > 0:
        #     padded_reordered_indices[mask] = candidate_indices[valid_abs]

        # 5) Candidate Scoring (This is the highly optimized part)
        topk_scores = torch.full((B, topk), -float('inf'), device=device)
        topk_indices = torch.full((B, topk), -1, dtype=index_dtype, device=device)

        for c_start in range(0, mean_cap, candidate_chunk_size):
            c_end = min(mean_cap, c_start + candidate_chunk_size)
            sub_mask = mask[:, c_start:c_end]
            sub_reordered_idx = padded_reordered_indices[:, c_start:c_end]

            # !!! KEY OPTIMIZATION !!!
            # This indexing is now fast. Because `sub_reordered_idx` contains
            # mostly sequential indices, the GPU performs fast, coalesced memory reads.
            # vecs = data_reordered[sub_reordered_idx]
            flat_idx = sub_reordered_idx.reshape(-1) #展平成一维进行索引
            flat_vecs = data_reordered[flat_idx]  #(B*chunk, d)
            vecs = flat_vecs.view(B, -1, d)

            sub_scores = torch.bmm(q_chunk.unsqueeze(1), vecs.transpose(1, 2)).squeeze(1)
            sub_scores.masked_fill_(~sub_mask, -float('inf'))

            # NOTE: Before merging, we must convert the reordered indices back
            # to their original IDs for the final output.
            sub_original_indices = original_indices_reordered[sub_reordered_idx]

            # Merge TopK results
            cat_s = torch.cat([topk_scores, sub_scores], dim=1)
            cat_i = torch.cat([topk_indices, sub_original_indices], dim=1)
            sk, arg = torch.topk(cat_s, topk, dim=1)
            topk_scores = sk
            topk_indices = torch.gather(cat_i, 1, arg)

        out_indices.append(topk_indices)
        out_scores.append(topk_scores)

    return torch.cat(out_indices, dim=0), torch.cat(out_scores, dim=0)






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

def read_fvecs(fp):
    a = np.fromfile(fp, dtype='int32')
    d = a[0]
    return a.reshape(-1, d + 1)[:, 1:].copy().view('float32')

def read_ivecs(fp):
    # 从文件中读取整数数组，数据类型为int32
    a = np.fromfile(fp, dtype='int32')

    # 获取向量的维度（d）
    d = a[0]

    # 通过重塑和切片操作，将数据转换成整数向量的形式
    return a.reshape(-1, d + 1)[:, 1:].copy().view('int32')

if __name__ == "__main__":
    # text_emb_path = "LAION/text_emb_0.npy"  # 你的文本嵌入文件
    # img_emb_path = "LAION/img_emb_0.npy"  # 你的图像嵌入文件
    # ground_truth_path = "LAION/knn_ground_truth0.npy"
    # dataset = np.load(img_emb_path)[:1000000].astype(np.float32)  # 形状: [num_dataset, 512]
    # queries = np.load(text_emb_path)[:10000].astype(np.float32)  # 形状: [num_queries,512]
    # true_neighbors = np.load(ground_truth_path)

    base_path = "Text2Image/base.1M.fbin"
    query_path = "Text2Image/query.public.100K.fbin"
    groundtruth_path = "Text2Image/my_groundtruth.ibin"
    # 读取数据集
    dataset = read_fbin(base_path)
    queries = read_fbin(query_path)
    true_neighbors = read_ibin(groundtruth_path)

    # base_path = "webvid/base.2.5M.fbin"
    # query_path = "webvid/query.10k.fbin"
    # groundtruth_path = "webvid/gt.10k.ibin"
    # # 读取数据集
    # dataset = read_fbin(base_path)
    # queries = read_fbin(query_path)
    # true_neighbors = read_ibin(groundtruth_path)

    # dataset = read_fvecs('SIFT/sift_base.fvecs')
    # queries = read_fvecs('SIFT/sift_query.fvecs')
    # true_neighbors = read_ivecs('SIFT/sift_groundtruth.ivecs')
    # dataset = torch.tensor(dataset[:]).to(device)
    # queries = torch.tensor(queries[:1000]).to(device)
    # true_neighbors = torch.tensor(true_neighbors[:1000, :100]).to(device)

    # download_path = "glove-100-angular.hdf5"
    # # Open the downloaded file with h5py
    # glove_h5py = h5py.File(download_path, "r")
    #
    # dataset = glove_h5py['train']
    # queries = glove_h5py['test']
    # true_neighbors = glove_h5py['neighbors']

    dataset = torch.tensor(dataset[:1000000]).to(device)
    queries = torch.tensor(queries[:1000]).to(device)
    true_neighbors = torch.tensor(true_neighbors[:1000, :100]).to(device)

    print(f"queries.shape:{queries.shape}")
    print(f"true_neighbors.shape:{true_neighbors.shape}")

    # print(f"dataset.shape:{dataset.shape}")
    dataset_norms = torch.norm(dataset, p=2, dim=1, keepdim=True)  # Compute L2 norm of each data point
    dataset_normalized = dataset / dataset_norms  # Normalize each data point
    print(f"dataset_normalized.shape:{dataset_normalized.shape}")
    dataset_sampled = dataset_normalized

    # CACHE = 'kmeans_cache_LAION.pt' # T=0.05
    # CACHE = 'kmeans_cache_sift.pt'
    #CACHE = 'kmeans_cache_webvid.pt' #T=0.1 _T_0.1
    #CACHE = 'kmeans_cache_glove.pt' # T=0.2
    # CACHE = 'kmeans_cache.pt' # T=0.1
    # if os.path.exists(CACHE):
    #     ckpt = torch.load(CACHE,weights_only=False)
    #     cluster_centers, primary_assignments, primary_inverted_index, losses = (
    #         ckpt['centers'], ckpt['assignments'],
    #         ckpt['inverted_index'], ckpt['losses']
    #     )
    # else:
    #     start = time.time()
    #     cluster_centers, primary_assignments, primary_inverted_index,losses = (
    #         kmeans_anisotropic_memory_efficient(dataset_normalized, num_clusters=2000, max_iters=300,T=0.1))
    #     end = time.time()
    #     torch.save({
    #         'centers': cluster_centers,
    #         'assignments': primary_assignments,
    #         'inverted_index': primary_inverted_index,
    #         'losses': losses
    #     }, CACHE)
    #     logging.info(f"Kmeans anisotropic time: {end - start}s")
    start = time.time()
    cluster_centers, primary_assignments, primary_inverted_index, losses = (
        kmeans_anisotropic_memory_efficient(dataset_normalized, num_clusters=2000, max_iters=100, T=0.1))
    end = time.time()
    logging.info(f"Kmeans anisotropic time: {end - start}s")

    # print("\n" + "="*40)
    # print("Testing ExtendedRaBitQQuantizer...")
    # print("="*40)

    # 1. 实例化量化器
    # 确保维度 dim 与数据集一致，ex_bits=8 (或者你想要的位数)
    # quantizer = ExtendedRaBitQQuantizer(
    #     dim=dataset_normalized.shape[1],
    #     ex_bits=8,
    #     device=device
    # )

    # # 2. 运行批量量化
    # # 注意：这里使用 dataset_normalized，因为聚类是在归一化数据上进行的
    # # 如果你的聚类是在原始数据上做的，请改用 dataset
    # rabitq_codes, rabitq_scales = quantizer.quantize_batch(
    #     dataset_normalized,
    #     cluster_centers,
    #     primary_assignments
    # )

    # # 3. 打印结果验证
    # print(f"\nQuantization Results:")
    # print(f"Codes Shape: {rabitq_codes.shape}")   # 预期: (N, D)
    # print(f"Codes Dtype: {rabitq_codes.dtype}")   # 预期: torch.uint8
    # print(f"Scales Shape: {rabitq_scales.shape}") # 预期: (N,)

    # # 简单检查一下生成的 Code 是否有全 0 或全 255 的情况（作为一种基本的健康检查）
    # print(f"Code Min: {rabitq_codes.min()}, Max: {rabitq_codes.max()}")
    # print(f"Scale Mean: {rabitq_scales.mean():.6f}")

    # #(可选) 保存量化结果以便后续搜索测试
    # torch.save({
    #     'codes': rabitq_codes,
    #     'scales': rabitq_scales,
    #     'P': quantizer.P  # 保存旋转矩阵，搜索时需要用到
    # }, 'quantized_result_test1.pt')

    # print("="*40 + "\n")
    # permutation_indices = torch.argsort(primary_assignments)
    # data_reordered = dataset_normalized[permutation_indices]
    # original_indices_reordered = permutation_indices.to(device)  # The original index is the position in the permutation
    # primary_assignments = primary_assignments.to(device)
    # cluster_centers = cluster_centers.to(device)
    #
    # # 3. Efficiently compute the new offset tensor.
    # sorted_assignments = primary_assignments[permutation_indices]
    # cluster_ids, counts = torch.unique_consecutive(sorted_assignments, return_counts=True)
    #
    # offset_reordered = torch.cat([
    #     torch.zeros(1, device=device, dtype=torch.long),
    #     counts.cumsum(0)
    # ])
    #
    # cluster_centers = cluster_centers.half()
    # dataset_normalized = dataset_normalized.half()
    # data_reordered = data_reordered.half()
    # queries = queries.half()
    #
    # sorted_keys = sorted(primary_inverted_index.keys())
    # data_points_list = []
    # offset_list = [0]
    #
    # for cluster_id in sorted_keys:
    #     points = primary_inverted_index[cluster_id]
    #     data_points_list.append(points)
    #     offset_list.append(offset_list[-1] + len(points))
    #
    # data_points = torch.cat(data_points_list).to(device)
    # offset = torch.tensor(offset_list, dtype=torch.int64, device=device)
