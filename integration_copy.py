import gc
import torch
import numpy as np
import os
import time
import logging
import inspect
from gemini_quantize import ExtendedRaBitQQuantizer
import torch.utils.cpp_extension
import torch.nn.functional as F
import json
seed = 100
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
QUANTIZE_ROUNDING_MODE = os.environ.get("RABITQ_ROUNDING_MODE", "floor")
QUANTIZE_NUM_CANDIDATES = int(os.environ.get("RABITQ_NUM_CANDIDATES", "128"))

# Select the GPU before starting Python, e.g. CUDA_VISIBLE_DEVICES=0.
# Do not override the caller's device selection after CUDA initialization.
# ==================================================================================
# 1. CUDA Kernel Source (包含 Fused 极速引擎 和 Dense 重装引擎)
# ==================================================================================
cuda_source = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <mma.h>
#include <cuda_fp16.h>
#include <vector>
#include <stdexcept>

using namespace nvcuda;

#define WARP_SIZE 32
#define BLOCK_WARPS 4
#define THREADS_PER_BLOCK (BLOCK_WARPS * WARP_SIZE)

// =========================================================================
// 引擎 1：Fused Top-K (专为 K <= 32 设计，全寄存器极速执行)
// =========================================================================
template <int K>
__global__ void kernel_fused_topk(
    const uint8_t* __restrict__ cluster_codes,   
    const int* __restrict__ cluster_offsets,     
    const half* __restrict__ queries,            
    const int* __restrict__ task_query_indices,  
    const int* __restrict__ task_rank_indices,   
    const int* __restrict__ task_ptrs,           
    const int* __restrict__ task_cluster_ids,    
    const half* __restrict__ scales,             
    const half* __restrict__ norms,              
    const half* __restrict__ query_bias,         
    const float* __restrict__ coarse_scores,      
    const int* __restrict__ original_indices,    
    float* __restrict__ output_scores,           
    int* __restrict__ output_indices,            
    int dim, int top_c
) {
    int task_idx = blockIdx.x;
    int cluster_id = task_cluster_ids[task_idx];
    int c_start = cluster_offsets[cluster_id];
    int c_end = cluster_offsets[cluster_id + 1];
    int c_size = c_end - c_start;
    int q_task_start = task_ptrs[task_idx];
    int q_task_end = task_ptrs[task_idx + 1];
    int num_queries = q_task_end - q_task_start;

    if (c_size == 0 || num_queries == 0) return;

    extern __shared__ half smem[];
    half* smem_vectors = smem;                                      
    half* smem_queries = smem + 16 * dim;                           
    float* smem_results = (float*)(smem_queries + 64 * dim);        
    int warp_id = threadIdx.x / WARP_SIZE;

    for (int q_base = 0; q_base < num_queries; q_base += 64) {
        int current_q_batch = min(64, num_queries - q_base);
        float top_scores[K];
        int top_indices[K];

        #pragma unroll
        for(int i = 0; i < K; ++i) { top_scores[i] = -1e9f; top_indices[i] = -1; }

        for (int i = threadIdx.x; i < 64 * dim; i += THREADS_PER_BLOCK) {
            int row = i / dim; int col = i % dim;
            if (row < current_q_batch) {
                smem_queries[row * dim + col] = queries[task_query_indices[q_task_start + q_base + row] * dim + col];
            } else {
                smem_queries[row * dim + col] = __float2half(0.0f);
            }
        }
        __syncthreads();

        for (int c_base = 0; c_base < c_size; c_base += 16) {
            int current_c_batch = min(16, c_size - c_base);
            for (int i = threadIdx.x; i < 16 * dim; i += THREADS_PER_BLOCK) {
                int row = i / dim; int col = i % dim;
                if (row < current_c_batch) {
                    smem_vectors[row * dim + col] = __float2half((float)cluster_codes[(c_start + c_base + row) * dim + col]);
                } else {
                    smem_vectors[row * dim + col] = __float2half(0.0f);
                }
            }
            __syncthreads();

            if (warp_id * 16 < current_q_batch) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag; 
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_frag;
                wmma::fill_fragment(acc_frag, 0.0f);
                for (int d = 0; d < dim; d += 16) {
                    wmma::load_matrix_sync(a_frag, smem_queries + warp_id * 16 * dim + d, dim);
                    wmma::load_matrix_sync(b_frag, smem_vectors + d, dim); 
                    wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                }
                wmma::store_matrix_sync(smem_results + warp_id * 16 * 16, acc_frag, 16, wmma::mem_row_major);
            }
            __syncthreads();

            if (threadIdx.x < current_q_batch) {
                int local_q_idx = threadIdx.x; 
                int global_q_id = task_query_indices[q_task_start + q_base + local_q_idx];
                float c_score = coarse_scores[q_task_start + q_base + local_q_idx];
                half b_q = query_bias[global_q_id];

                for (int c_idx = 0; c_idx < current_c_batch; ++c_idx) {
                    float dot = smem_results[local_q_idx * 16 + c_idx];
                    int global_c_offset = c_start + c_base + c_idx;
                    float final_score = c_score + __half2float(scales[global_c_offset]) * (dot - __half2float(b_q)) * __half2float(norms[global_c_offset]);

                    if (final_score > top_scores[K - 1]) {
                        int pos = K - 1;
                        while (pos > 0 && final_score > top_scores[pos - 1]) {
                            top_scores[pos] = top_scores[pos - 1];
                            top_indices[pos] = top_indices[pos - 1];
                            pos--;
                        }
                        top_scores[pos] = final_score;
                        top_indices[pos] = original_indices[global_c_offset];
                    }
                }
            }
            __syncthreads();
        }

        if (threadIdx.x < current_q_batch) {
            int task_offset_idx = q_task_start + q_base + threadIdx.x;
            long long base_idx = (long long)task_query_indices[task_offset_idx] * (top_c * K) + task_rank_indices[task_offset_idx] * K;
            #pragma unroll
            for(int i = 0; i < K; ++i) {
                output_scores[base_idx + i] = top_scores[i];
                output_indices[base_idx + i] = top_indices[i];
            }
        }
    }
}

// =========================================================================
// 引擎 2：Dense Offset (专为 K > 32 设计，拒绝溢出，紧凑落盘)
// =========================================================================
__global__ void kernel_dense_offset(
    const uint8_t* __restrict__ cluster_codes,   
    const int* __restrict__ cluster_offsets,     
    const half* __restrict__ queries,            
    const int* __restrict__ task_query_indices,  
    const int* __restrict__ task_local_offsets,  // 差异点：使用紧凑偏移量
    const int* __restrict__ task_ptrs,           
    const int* __restrict__ task_cluster_ids,    
    const half* __restrict__ scales,             
    const half* __restrict__ norms,              
    const half* __restrict__ query_bias,         
    const float* __restrict__ coarse_scores,      
    const int* __restrict__ original_indices,    
    float* __restrict__ output_scores,           
    int* __restrict__ output_indices,            
    int dim, int max_hits_per_query
) {
    int task_idx = blockIdx.x;
    int cluster_id = task_cluster_ids[task_idx];
    int c_start = cluster_offsets[cluster_id];
    int c_end = cluster_offsets[cluster_id + 1];
    int c_size = c_end - c_start;
    int q_task_start = task_ptrs[task_idx];
    int q_task_end = task_ptrs[task_idx + 1];
    int num_queries = q_task_end - q_task_start;

    if (c_size == 0 || num_queries == 0) return;

    extern __shared__ half smem[];
    half* smem_vectors = smem;                                      
    half* smem_queries = smem + 16 * dim;                           
    float* smem_results = (float*)(smem_queries + 64 * dim);        
    int warp_id = threadIdx.x / WARP_SIZE;

    for (int q_base = 0; q_base < num_queries; q_base += 64) {
        int current_q_batch = min(64, num_queries - q_base);

        for (int i = threadIdx.x; i < 64 * dim; i += THREADS_PER_BLOCK) {
            int row = i / dim; int col = i % dim;
            if (row < current_q_batch) {
                smem_queries[row * dim + col] = queries[task_query_indices[q_task_start + q_base + row] * dim + col];
            } else { smem_queries[row * dim + col] = __float2half(0.0f); }
        }
        __syncthreads();

        for (int c_base = 0; c_base < c_size; c_base += 16) {
            int current_c_batch = min(16, c_size - c_base);
            for (int i = threadIdx.x; i < 16 * dim; i += THREADS_PER_BLOCK) {
                int row = i / dim; int col = i % dim;
                if (row < current_c_batch) {
                    smem_vectors[row * dim + col] = __float2half((float)cluster_codes[(c_start + c_base + row) * dim + col]);
                } else { smem_vectors[row * dim + col] = __float2half(0.0f); }
            }
            __syncthreads();

            if (warp_id * 16 < current_q_batch) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag; 
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_frag;
                wmma::fill_fragment(acc_frag, 0.0f);
                for (int d = 0; d < dim; d += 16) {
                    wmma::load_matrix_sync(a_frag, smem_queries + warp_id * 16 * dim + d, dim);
                    wmma::load_matrix_sync(b_frag, smem_vectors + d, dim); 
                    wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                }
                wmma::store_matrix_sync(smem_results + warp_id * 16 * 16, acc_frag, 16, wmma::mem_row_major);
            }
            __syncthreads();

            if (threadIdx.x < current_q_batch) {
                int local_q_idx = threadIdx.x; 
                int task_offset_idx = q_task_start + q_base + local_q_idx;
                int global_q_id = task_query_indices[task_offset_idx];
                int intra_query_offset = task_local_offsets[task_offset_idx];
                float c_score = coarse_scores[task_offset_idx];
                half b_q = query_bias[global_q_id];

                for (int c_idx = 0; c_idx < current_c_batch; ++c_idx) {
                    float dot = smem_results[local_q_idx * 16 + c_idx];
                    int global_c_offset = c_start + c_base + c_idx;
                    float final_score = c_score + __half2float(scales[global_c_offset]) * (dot - __half2float(b_q)) * __half2float(norms[global_c_offset]);

                    // 无排序，直接精准落盘
                    long long out_idx = (long long)global_q_id * max_hits_per_query + intra_query_offset + (c_base + c_idx);
                    output_scores[out_idx] = final_score;
                    output_indices[out_idx] = original_indices[global_c_offset];
                }
            }
            __syncthreads();
        }
    }
}

// =========================================================================
// C++ 分发入口：根据不同的参数启动不同的 Kernel
// =========================================================================
std::vector<torch::Tensor> launch_fused(
    torch::Tensor codes, torch::Tensor cluster_offsets, torch::Tensor queries,
    torch::Tensor task_query_indices, torch::Tensor task_rank_indices, torch::Tensor task_ptrs, torch::Tensor task_cluster_ids,
    torch::Tensor scales, torch::Tensor norms, torch::Tensor query_bias, torch::Tensor coarse_scores, torch::Tensor original_indices,
    int top_c, int num_queries, int k
) {
    int num_tasks = task_cluster_ids.size(0); int dim = codes.size(1);
    auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(codes.device());
    auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(codes.device());
    int out_dim = top_c * k;
    torch::Tensor out_scores = torch::full({num_queries, out_dim}, -1e9, opts_f);
    torch::Tensor out_indices = torch::full({num_queries, out_dim}, -1, opts_i);
    int smem_size = (16 * dim + 64 * dim) * sizeof(half) + (64 * 16) * sizeof(float);

    // Volta requires explicit opt-in for dynamic shared memory above 48 KiB.
    #define DISPATCH_FUSED(K_VAL) \
        if (smem_size > 48 * 1024) { C10_CUDA_CHECK(cudaFuncSetAttribute(kernel_fused_topk<K_VAL>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size)); } \
        kernel_fused_topk<K_VAL><<<num_tasks, 128, smem_size>>>((uint8_t*)codes.data_ptr(), cluster_offsets.data_ptr<int>(), (half*)queries.data_ptr(), task_query_indices.data_ptr<int>(), task_rank_indices.data_ptr<int>(), task_ptrs.data_ptr<int>(), task_cluster_ids.data_ptr<int>(), (half*)scales.data_ptr(), (half*)norms.data_ptr(), (half*)query_bias.data_ptr(), (float*)coarse_scores.data_ptr(), original_indices.data_ptr<int>(), out_scores.data_ptr<float>(), out_indices.data_ptr<int>(), dim, top_c); break;

    switch(k) {
        case 10: DISPATCH_FUSED(10);
        case 11: DISPATCH_FUSED(11); // k=10 self-join requests one extra neighbor
        case 20: DISPATCH_FUSED(20);
        case 30: DISPATCH_FUSED(30);
        default: throw std::runtime_error("Fused kernel only supports K=10, 11, 20, 30.");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_scores, out_indices};
}

std::vector<torch::Tensor> launch_dense(
    torch::Tensor codes, torch::Tensor cluster_offsets, torch::Tensor queries,
    torch::Tensor task_query_indices, torch::Tensor task_local_offsets, torch::Tensor task_ptrs, torch::Tensor task_cluster_ids,
    torch::Tensor scales, torch::Tensor norms, torch::Tensor query_bias, torch::Tensor coarse_scores, torch::Tensor original_indices,
    int max_hits, int num_queries
) {
    int num_tasks = task_cluster_ids.size(0); int dim = codes.size(1);
    auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(codes.device());
    auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(codes.device());
    torch::Tensor out_scores = torch::full({num_queries, max_hits}, -1e9, opts_f);
    torch::Tensor out_indices = torch::full({num_queries, max_hits}, -1, opts_i);
    int smem_size = (16 * dim + 64 * dim) * sizeof(half) + (64 * 16) * sizeof(float);

    if (smem_size > 48 * 1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel_dense_offset, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    }
    kernel_dense_offset<<<num_tasks, 128, smem_size>>>((uint8_t*)codes.data_ptr(), cluster_offsets.data_ptr<int>(), (half*)queries.data_ptr(), task_query_indices.data_ptr<int>(), task_local_offsets.data_ptr<int>(), task_ptrs.data_ptr<int>(), task_cluster_ids.data_ptr<int>(), (half*)scales.data_ptr(), (half*)norms.data_ptr(), (half*)query_bias.data_ptr(), (float*)coarse_scores.data_ptr(), original_indices.data_ptr<int>(), out_scores.data_ptr<float>(), out_indices.data_ptr<int>(), dim, max_hits);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_scores, out_indices};
}
"""

cpp_source = """
#include <vector>
std::vector<torch::Tensor> launch_fused(torch::Tensor codes, torch::Tensor cluster_offsets, torch::Tensor queries, torch::Tensor task_query_indices, torch::Tensor task_rank_indices, torch::Tensor task_ptrs, torch::Tensor task_cluster_ids, torch::Tensor scales, torch::Tensor norms, torch::Tensor query_bias, torch::Tensor coarse_scores, torch::Tensor original_indices, int top_c, int num_queries, int k);
std::vector<torch::Tensor> launch_dense(torch::Tensor codes, torch::Tensor cluster_offsets, torch::Tensor queries, torch::Tensor task_query_indices, torch::Tensor task_local_offsets, torch::Tensor task_ptrs, torch::Tensor task_cluster_ids, torch::Tensor scales, torch::Tensor norms, torch::Tensor query_bias, torch::Tensor coarse_scores, torch::Tensor original_indices, int max_hits, int num_queries);
"""

print("Compiling CUDA kernel (Adaptive Dual-Engine)...")
module = torch.utils.cpp_extension.load_inline(
    name="custom_rabitq_kernel_adaptive",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["launch_fused", "launch_dense"],
    # PyTorch selects the visible GPU architecture (or TORCH_CUDA_ARCH_LIST).
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False
)
print("Compilation successful.")


# ==================================================================================
# 2. Python 调度器 (智能感知 K 值并分发任务)
# ==================================================================================
def optimized_search(queries, codes, topc_ids, topc_scores, scales, norms, bias, original_indices_reordered,
                     primary_assignments, num_clusters=2000, k=10, query_context=None):
    Nq, TopC = topc_ids.shape
    device = queries.device
    if query_context is None:
        counts = torch.bincount(primary_assignments, minlength=num_clusters)
        dense_offsets = torch.cat([torch.zeros(1, device=device, dtype=torch.long), counts.cumsum(0)]).int()
    else:
        query_context.validate(primary_assignments, original_indices_reordered, num_clusters)
        counts, dense_offsets = query_context.counts, query_context.offsets

    # Explicit routing experiment; the reference branch below is preserved.
    query_routing = os.environ.get("RABITQ_QUERY_ROUTING", "reference")
    if query_routing != "reference":
        if query_routing != "histogram" or k != 10:
            raise ValueError("Histogram routing requires k=10 and a supported routing name")
        from baseline.query_kernels.routing import search as routed_search
        return routed_search(codes, dense_offsets, queries, topc_ids, topc_scores,
                             scales, norms, bias,
                             original_indices_reordered.int() if query_context is None else query_context.ids_i32,
                             num_clusters, module.launch_fused)

    flat_cluster_ids = topc_ids.view(-1)
    flat_query_ids = torch.arange(Nq, device=device).unsqueeze(1).repeat(1, TopC).view(-1)
    flat_coarse_scores = topc_scores.view(-1)

    # =============== 核心：自适应双引擎调度 ===============
    if k <= 32:
        # 极速引擎：准备 Rank IDs
        flat_rank_ids = torch.arange(TopC, device=device).unsqueeze(0).repeat(Nq, 1).view(-1)
        sorted_cluster_ids, perm = torch.sort(flat_cluster_ids)
        sorted_query_ids = flat_query_ids[perm]
        sorted_rank_ids = flat_rank_ids[perm]
        sorted_coarse_scores = flat_coarse_scores[perm].contiguous()

        unique_cluster_ids, task_counts = torch.unique_consecutive(sorted_cluster_ids, return_counts=True)
        task_ptrs = torch.zeros(unique_cluster_ids.size(0) + 1, dtype=torch.int32, device=device)
        task_ptrs[1:] = torch.cumsum(task_counts, dim=0)

        # Opt-in scan variants preserve reference routing and final top-k.
        query_backend = os.environ.get("RABITQ_QUERY_BACKEND", "reference")
        if query_backend == "reference":
            launch_fused = module.launch_fused
        else:
            from baseline.query_kernels.optimized import launch
            from functools import partial
            launch_fused = partial(launch, query_backend)
        scores, indices = launch_fused(
            codes, dense_offsets, queries, sorted_query_ids.int(), sorted_rank_ids.int(),
            task_ptrs.int(), unique_cluster_ids.int(), scales, norms, bias, sorted_coarse_scores,
            original_indices_reordered.int() if query_context is None else query_context.ids_i32, TopC, Nq, k
        )
    else:
        # 重装引擎：准备极其紧凑的局部 Offsets
        cluster_sizes = counts[topc_ids]
        max_hits_per_query = int(cluster_sizes.sum(dim=1).max().item())
        local_task_offsets = (cluster_sizes.cumsum(dim=1) - cluster_sizes).view(-1)

        sorted_cluster_ids, perm = torch.sort(flat_cluster_ids)
        sorted_query_ids = flat_query_ids[perm]
        sorted_local_offsets = local_task_offsets[perm]
        sorted_coarse_scores = flat_coarse_scores[perm].contiguous()

        unique_cluster_ids, task_counts = torch.unique_consecutive(sorted_cluster_ids, return_counts=True)
        task_ptrs = torch.zeros(unique_cluster_ids.size(0) + 1, dtype=torch.int32, device=device)
        task_ptrs[1:] = torch.cumsum(task_counts, dim=0)

        scores, indices = module.launch_dense(
            codes, dense_offsets, queries, sorted_query_ids.int(), sorted_local_offsets.int(),
            task_ptrs.int(), unique_cluster_ids.int(), scales, norms, bias, sorted_coarse_scores,
            original_indices_reordered.int() if query_context is None else query_context.ids_i32, max_hits_per_query, Nq
        )

    return scores, indices


def read_fbin(filename, start_idx=0, chunk_size=None):
    with open(filename, "rb") as f:
        nvecs, dim = np.fromfile(f, count=2, dtype=np.int32)
        nvecs = (nvecs - start_idx) if chunk_size is None else min(chunk_size, nvecs - start_idx)
        arr = np.fromfile(f, count=nvecs * dim, dtype=np.float32, offset=start_idx * 4 * dim)
    return arr.reshape(nvecs, dim)


def read_ibin(filename, start_idx=0, chunk_size=None):
    with open(filename, "rb") as f:
        nvecs, dim = np.fromfile(f, count=2, dtype=np.int32)
        nvecs = (nvecs - start_idx) if chunk_size is None else min(chunk_size, nvecs - start_idx)
        arr = np.fromfile(f, count=nvecs * dim, dtype=np.int32, offset=start_idx * 4 * dim)
    return arr.reshape(nvecs, dim)


def read_fvecs(fp):
    a = np.fromfile(fp, dtype='int32')
    d = a[0]
    return a.reshape(-1, d + 1)[:, 1:].copy().view('float32')


def read_ivecs(fp):
    a = np.fromfile(fp, dtype='int32')
    d = a[0]
    return a.reshape(-1, d + 1)[:, 1:].copy().view('int32')


def compute_recall_torch(neighbors, true_neighbors):
    if neighbors.ndim == 1: neighbors = neighbors.unsqueeze(0)
    if true_neighbors.ndim == 1: true_neighbors = true_neighbors.unsqueeze(0)
    recalls = []
    for gt_row, row in zip(true_neighbors, neighbors):
        intersection = (gt_row.unsqueeze(1) == row.unsqueeze(0)).any(dim=1)
        recalls.append(intersection.sum().item() / gt_row.size(0))
    return sum(recalls) / len(recalls), torch.tensor(recalls)


def rotate_queries(queries_half_padded, rotation_matrix_half):
    return torch.matmul(queries_half_padded, rotation_matrix_half)


def prepare_queries_half_padded(queries, target_dim):
    queries_half_padded = queries.half()
    if queries_half_padded.shape[1] < target_dim:
        queries_half_padded = F.pad(queries_half_padded, (0, target_dim - queries_half_padded.shape[1]))
    return queries_half_padded


def normalize_rows(x, eps=1e-12):
    return F.normalize(x.float(), p=2, dim=1, eps=eps)


def compute_exact_normalized_ip_recall_upper_bound(
        queries_normalized,
        dataset_normalized,
        true_neighbors,
        target_k=10,
        database_chunk_size=100000,
):
    num_queries = queries_normalized.shape[0]
    num_database = dataset_normalized.shape[0]
    device = queries_normalized.device
    top_scores = torch.full((num_queries, target_k), -float("inf"), device=device, dtype=torch.float32)
    top_indices = torch.full((num_queries, target_k), -1, device=device, dtype=torch.long)

    print(
        f"Computing exact normalized-IP/cos upper bound: "
        f"{num_queries} queries x {num_database} vectors, chunk={database_chunk_size}"
    )
    start_t = time.perf_counter()
    with torch.no_grad():
        queries_float = queries_normalized.float()
        for start in range(0, num_database, database_chunk_size):
            end = min(start + database_chunk_size, num_database)
            scores = torch.mm(queries_float, dataset_normalized[start:end].float().T)
            chunk_k = min(target_k, end - start)
            chunk_scores, chunk_local_indices = scores.topk(chunk_k, dim=1)
            chunk_indices = chunk_local_indices.long() + start

            merged_scores = torch.cat([top_scores, chunk_scores], dim=1)
            merged_indices = torch.cat([top_indices, chunk_indices], dim=1)
            top_scores, merge_order = merged_scores.topk(target_k, dim=1)
            top_indices = torch.gather(merged_indices, 1, merge_order)

            del scores, chunk_scores, chunk_local_indices, chunk_indices, merged_scores, merged_indices

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - start_t
    avg_recall, _ = compute_recall_torch(top_indices, true_neighbors.long())
    recall_val = avg_recall.item() if isinstance(avg_recall, torch.Tensor) else avg_recall
    print(
        f"Exact normalized-IP/cos Recall@{target_k} vs provided groundtruth: "
        f"{recall_val:.4f} ({elapsed_s:.4f}s)"
    )

    return {
        "metric": "exact_normalized_ip_cosine",
        "num_queries": int(num_queries),
        "num_database": int(num_database),
        "target_k": int(target_k),
        "database_chunk_size": int(database_chunk_size),
        f"recall@{target_k}": float(recall_val),
        "elapsed_s": float(elapsed_s),
    }


def print_query_bias_diagnostics(label, queries, target_dim, rotation_matrix_half):
    with torch.no_grad():
        queries_half_padded = prepare_queries_half_padded(queries, target_dim)
        queries_rotated = rotate_queries(queries_half_padded, rotation_matrix_half)
        query_bias_float = queries_rotated.float().sum(dim=1) * 127.5
        query_norms = torch.norm(queries.float(), p=2, dim=1)
        print(
            f"[{label}] query_norm min/mean/max: "
            f"{query_norms.min().item():.6f}/"
            f"{query_norms.mean().item():.6f}/"
            f"{query_norms.max().item():.6f}"
        )
        print(
            f"[{label}] query_bias_abs max: {query_bias_float.abs().max().item():.6f}, "
            f"half_inf_count: {torch.isinf(query_bias_float.half()).sum().item()}, "
            f"over_half_max_count: {(query_bias_float.abs() > 65504).sum().item()}"
        )


# ==================================================================================
# 3. 完整查询流水线封装 (前处理 -> 调度 -> 后处理)
# ==================================================================================
def full_pipeline_search(queries_rotated, cluster_centers_rotated, codes_reordered, scales_reordered,
                         norms_reordered, original_indices_reordered, primary_assignments,
                         top_c, target_k, num_clusters=2000, query_context=None):
    # Step 1: Coarse Search
    all_coarse_scores = torch.mm(queries_rotated, cluster_centers_rotated.T)
    top_coarse_scores, topc_ids = torch.topk(all_coarse_scores, top_c, dim=1)

    # Step 2: Bias Calculation
    max_val_half = 255.0 / 2.0
    query_bias = (queries_rotated.sum(dim=1, keepdim=True) * max_val_half).half()

    # End-to-end path: full_pipeline_search includes coarse search + bias prep + later search/reduce.
    return search_with_precomputed_inputs(
        queries_rotated=queries_rotated,
        codes_reordered=codes_reordered,
        topc_ids=topc_ids.int(),
        top_coarse_scores=top_coarse_scores.float(),
        scales_reordered=scales_reordered,
        norms_reordered=norms_reordered,
        query_bias=query_bias,
        original_indices_reordered=original_indices_reordered,
        primary_assignments=primary_assignments,
        target_k=target_k,
        num_clusters=num_clusters,
        query_context=query_context,
    )

    # Step 3: CUDA Kernel Search
    raw_scores, raw_indices = optimized_search(
        queries=queries_rotated, codes=codes_reordered, topc_ids=topc_ids.int(), topc_scores=top_coarse_scores.float(),
        scales=scales_reordered, norms=norms_reordered, bias=query_bias,
        original_indices_reordered=original_indices_reordered,
        primary_assignments=primary_assignments, num_clusters=num_clusters, k=target_k, query_context=query_context
    )

    # Step 4: Reduce
    final_scores, final_args = raw_scores.topk(target_k, dim=1)
    final_output_indices = torch.gather(raw_indices, 1, final_args)

    # 统一接口：返回 最近邻索引 和 对应的分数
    return final_output_indices, final_scores


def search_with_precomputed_inputs(queries_rotated, codes_reordered, topc_ids, top_coarse_scores,
                                   scales_reordered, norms_reordered, query_bias,
                                   original_indices_reordered, primary_assignments,
                                   target_k, num_clusters=2000, query_context=None):
    # Search-only path: this is a subset of full_pipeline_search, not an extra stage to add on top.
    # It assumes coarse results and query bias are already prepared, then measures only search + final reduce.
    raw_scores, raw_indices = optimized_search(
        queries=queries_rotated, codes=codes_reordered, topc_ids=topc_ids, topc_scores=top_coarse_scores,
        scales=scales_reordered, norms=norms_reordered, bias=query_bias,
        original_indices_reordered=original_indices_reordered,
        primary_assignments=primary_assignments, num_clusters=num_clusters, k=target_k, query_context=query_context
    )

    final_scores, final_args = raw_scores.topk(target_k, dim=1)
    final_output_indices = torch.gather(raw_indices, 1, final_args)
    return final_output_indices, final_scores


def full_pipeline_search_with_rotation(queries_half_padded, rotation_matrix_half,
                                       cluster_centers_rotated, codes_reordered, scales_reordered,
                                       norms_reordered, original_indices_reordered, primary_assignments,
                                       top_c, target_k, num_clusters=2000, query_context=None):
    # True end-to-end path: includes query rotation before coarse search.
    queries_rotated = rotate_queries(queries_half_padded, rotation_matrix_half)
    return full_pipeline_search(
        queries_rotated=queries_rotated,
        cluster_centers_rotated=cluster_centers_rotated,
        codes_reordered=codes_reordered,
        scales_reordered=scales_reordered,
        norms_reordered=norms_reordered,
        original_indices_reordered=original_indices_reordered,
        primary_assignments=primary_assignments,
        top_c=top_c,
        target_k=target_k,
        num_clusters=num_clusters,
        query_context=query_context,
    )


def full_pipeline_search_from_raw_queries(queries, target_dim, rotation_matrix_half,
                                          cluster_centers_rotated, codes_reordered, scales_reordered,
                                          norms_reordered, original_indices_reordered, primary_assignments,
                                          top_c, target_k, num_clusters=2000, query_context=None):
    # True end-to-end path from raw queries: includes half conversion + optional padding + rotation.
    queries_half_padded = prepare_queries_half_padded(queries, target_dim)
    return full_pipeline_search_with_rotation(
        queries_half_padded=queries_half_padded,
        rotation_matrix_half=rotation_matrix_half,
        cluster_centers_rotated=cluster_centers_rotated,
        codes_reordered=codes_reordered,
        scales_reordered=scales_reordered,
        norms_reordered=norms_reordered,
        original_indices_reordered=original_indices_reordered,
        primary_assignments=primary_assignments,
        top_c=top_c,
        target_k=target_k,
        num_clusters=num_clusters,
        query_context=query_context,
    )


# ==================================================================================
# 4. 自动化 QPS-Recall 评测与记录
# ==================================================================================
def benchmark_qps_recall_cuda(
        queries_rotated: torch.Tensor,
        cluster_centers_rotated: torch.Tensor,
        codes_reordered: torch.Tensor,
        scales_reordered: torch.Tensor,
        norms_reordered: torch.Tensor,
        original_indices_reordered: torch.Tensor,
        primary_assignments: torch.Tensor,
        true_neighbors: torch.Tensor,
        target_k: int = 10,
        num_clusters: int = 2000,
        bench_topc: list = None,
        M: int = 3,
        N: int = 3,
        output_dir: str = "224/QPS_recall_T2I_recall10_batch100_log",
):
    """
    对 full_pipeline_search 按不同 top_c 测量 avg runtime (用 torch.utils.benchmark)
    并计算 QPS、Recall@10，结果保存为 JSON。
    """
    if bench_topc is None:
        # 针对 Recall@10 的合理候选 TopC 列表，从快到慢扫描
        bench_topc = [20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512,768,1024]

    os.makedirs(output_dir, exist_ok=True)
    results = {"topc": [], "avg_time_s": [], "qps": [], f"recall@{target_k}": []}
    num_queries = queries_rotated.shape[0]

    out_path = os.path.join(output_dir, "Ours.json")

    # 如果已有结果，先读取以支持断点续测
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            results = json.load(f)

    # 构造传递给 benchmark 的环境变量字典
    env_globals = {
        "full_pipeline_search": full_pipeline_search,
        "queries_rotated": queries_rotated,
        "cluster_centers_rotated": cluster_centers_rotated,
        "codes_reordered": codes_reordered,
        "scales_reordered": scales_reordered,
        "norms_reordered": norms_reordered,
        "original_indices_reordered": original_indices_reordered,
        "primary_assignments": primary_assignments,
        "target_k": target_k,
        "num_clusters": num_clusters
    }

    for topc in bench_topc:
        # 跳过已经测试过的 topc
        # if topc in results["topc"]:
        #     continue

        print(f"Warming up for topc={topc}...")
        # 1) 预热 3 次
        for _ in range(2):
            _ = full_pipeline_search(
                queries_rotated, cluster_centers_rotated, codes_reordered, scales_reordered,
                norms_reordered, original_indices_reordered, primary_assignments,
                top_c=topc, target_k=target_k, num_clusters=num_clusters
            )
        torch.cuda.synchronize()

        # 2) 构造 Benchmark Timer
        stmt = (
            f"full_pipeline_search("
            f"queries_rotated, cluster_centers_rotated, codes_reordered, scales_reordered, "
            f"norms_reordered, original_indices_reordered, primary_assignments, "
            f"top_c={topc}, target_k=target_k, num_clusters=num_clusters)"
        )
        timer = benchmark.Timer(stmt=stmt, globals=env_globals)

        # 3) 多轮精准测量 (禁用 GC 防止耗时毛刺)
        measurements = []
        try:
            gc.disable()
            for _ in range(M):
                # timeit 会在内部连续执行 stmt N 次
                measurements.append(timer.timeit(number=N))
        finally:
            gc.enable()

        times = [m.mean for m in measurements]
        avg_time = sum(times) / len(times)
        qps = num_queries / avg_time

        # 4) 计算 Recall
        indices, _ = full_pipeline_search(
            queries_rotated, cluster_centers_rotated, codes_reordered, scales_reordered,
            norms_reordered, original_indices_reordered, primary_assignments,
            top_c=topc, target_k=target_k, num_clusters=num_clusters
        )
        torch.cuda.synchronize()

        avg_recall, _ = compute_recall_torch(indices, true_neighbors)
        del indices
        torch.cuda.empty_cache()

        # 5) 打印 & 记录
        recall_val = avg_recall.item() if isinstance(avg_recall, torch.Tensor) else avg_recall
        print(f"topc={topc:4d} | avg_time={avg_time:.4f}s | QPS={qps:8.2f} | Recall@{target_k}={recall_val:.4f}")

        results["topc"].append(topc)
        results["avg_time_s"].append(avg_time)
        results["qps"].append(qps)
        results[f"recall@{target_k}"].append(recall_val)

        # 每次迭代后立即写入 JSON，防崩溃丢失数据
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nBenchmark 完美收官！所有结果已安全着陆至：{out_path}")

def benchmark_qps_recall_cuda_manual(
        queries: torch.Tensor,
        target_dim: int,
        rotation_matrix_half: torch.Tensor,
        cluster_centers_rotated: torch.Tensor,
        codes_reordered: torch.Tensor,
        scales_reordered: torch.Tensor,
        norms_reordered: torch.Tensor,
        original_indices_reordered: torch.Tensor,
        primary_assignments: torch.Tensor,
        true_neighbors: torch.Tensor,
        target_k: int = 10,
        num_clusters: int = 2000,
        bench_topc: list = None,
        M: int = 3,
        N: int = 3,
        output_dir: str = "224/QPS_recall_T2I_recall10_batch100_log",
        exact_baseline: dict = None,
        result_callback=None,
):
    """
    手动计时两种口径:
    1. GPU search: coarse search 和 query bias 已准备好之后的搜索阶段
    2. End-to-end: 从 query rotation 到最终 top-k 输出的完整流程
    最终 results["qps"] 使用 end-to-end QPS, 便于后续直接画 QPS-recall 图。
    """
    if bench_topc is None:
        bench_topc = [20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 768, 1024]

    os.makedirs(output_dir, exist_ok=True)
    results = {
        "exact_baseline": exact_baseline,
        "quantize_rounding_mode": QUANTIZE_ROUNDING_MODE,
        "quantize_num_candidates": QUANTIZE_NUM_CANDIDATES,
        "topc": [],
        "avg_time_s": [],
        "avg_time_gpu_s": [],
        "avg_time_query_preprocess_s": [],
        "avg_time_search_pipeline_s": [],
        "avg_time_e2e_s": [],
        "qps": [],
        "qps_gpu": [],
        "qps_e2e": [],
        "query_preprocess_group_times_s": [],
        "search_pipeline_group_times_s": [],
        "gpu_group_times_s": [],
        "output_validation": [],
        f"recall@{target_k}": [],
    }
    num_queries = queries.shape[0]
    out_path = os.path.join(output_dir, "Ours.json")

    for _ in range(2):
        queries_half_padded_static = prepare_queries_half_padded(queries, target_dim)
        queries_rotated_static = rotate_queries(queries_half_padded_static, rotation_matrix_half)
    torch.cuda.synchronize()

    query_preprocess_times = []
    try:
        gc.disable()
        for _ in range(M):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(N):
                queries_half_padded_static = prepare_queries_half_padded(queries, target_dim)
                queries_rotated_static = rotate_queries(queries_half_padded_static, rotation_matrix_half)
            torch.cuda.synchronize()
            query_preprocess_times.append((time.perf_counter() - t0) / N)
    finally:
        gc.enable()

    avg_query_preprocess_time = sum(query_preprocess_times) / len(query_preprocess_times)

    if os.path.exists(out_path):
        print(f"Overwriting existing benchmark results with manual timing: {out_path}")

    for topc in bench_topc:
        print(f"Warming up for topc={topc}...")
        for _ in range(2):
            _ = full_pipeline_search(
                queries_rotated_static, cluster_centers_rotated, codes_reordered, scales_reordered,
                norms_reordered, original_indices_reordered, primary_assignments,
                top_c=topc, target_k=target_k, num_clusters=num_clusters
            )
        torch.cuda.synchronize()

        all_coarse_scores = torch.mm(queries_rotated_static, cluster_centers_rotated.T)
        top_coarse_scores, topc_ids = torch.topk(all_coarse_scores, topc, dim=1)
        query_bias = (queries_rotated_static.sum(dim=1, keepdim=True) * (255.0 / 2.0)).half()
        topc_ids = topc_ids.int()
        top_coarse_scores = top_coarse_scores.float()

        # We record two different timing scopes:
        # 1) gpu_times: only the search/reduce subset after coarse results are ready.
        # 2) pipeline_times: coarse search + bias prep + search/reduce after queries are rotated.
        # avg_e2e_time below adds one measured query preprocessing cost to pipeline time.
        gpu_times = []
        pipeline_times = []
        final_indices = None

        try:
            gc.disable()
            for _ in range(M):
                # Repeat N times inside one measurement window to smooth single-run noise,
                # then repeat the whole measurement M times and average again.
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(N):
                    final_indices, _ = search_with_precomputed_inputs(
                        queries_rotated=queries_rotated_static,
                        codes_reordered=codes_reordered,
                        topc_ids=topc_ids,
                        top_coarse_scores=top_coarse_scores,
                        scales_reordered=scales_reordered,
                        norms_reordered=norms_reordered,
                        query_bias=query_bias,
                        original_indices_reordered=original_indices_reordered,
                        primary_assignments=primary_assignments,
                        target_k=target_k,
                        num_clusters=num_clusters,
                    )
                torch.cuda.synchronize()
                gpu_times.append((time.perf_counter() - t0) / N)

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(N):
                    final_indices, _ = full_pipeline_search(
                        queries_rotated_static, cluster_centers_rotated, codes_reordered, scales_reordered,
                        norms_reordered, original_indices_reordered, primary_assignments,
                        top_c=topc, target_k=target_k, num_clusters=num_clusters
                    )
                torch.cuda.synchronize()
                pipeline_times.append((time.perf_counter() - t0) / N)
        finally:
            gc.enable()

        avg_gpu_time = sum(gpu_times) / len(gpu_times)
        avg_pipeline_time = sum(pipeline_times) / len(pipeline_times)
        avg_e2e_time = avg_query_preprocess_time + avg_pipeline_time
        qps_gpu = num_queries / avg_gpu_time
        qps_e2e = num_queries / avg_e2e_time
        # For QPS-recall plots we use end-to-end QPS, because it reflects the full query cost.

        if final_indices is None:
            final_indices, _ = full_pipeline_search(
                queries_rotated_static, cluster_centers_rotated, codes_reordered, scales_reordered,
                norms_reordered, original_indices_reordered, primary_assignments,
                top_c=topc, target_k=target_k, num_clusters=num_clusters
            )
            torch.cuda.synchronize()

        avg_recall, _ = compute_recall_torch(final_indices, true_neighbors)
        # Validation is outside every timing window; keep the query protocol unchanged.
        invalid_ids = int(((final_indices < 0) | (final_indices >= original_indices_reordered.numel())).sum().item())
        sorted_ids = final_indices.sort(dim=1).values
        duplicate_ids = int((sorted_ids[:, 1:] == sorted_ids[:, :-1]).sum().item())
        output_validation = {"invalid_ids": invalid_ids, "duplicate_ids": duplicate_ids,
                             "valid": invalid_ids == 0 and duplicate_ids == 0}
        del final_indices
        torch.cuda.empty_cache()

        recall_val = avg_recall.item() if isinstance(avg_recall, torch.Tensor) else avg_recall
        print(
            f"topc={topc:4d} | gpu_time={avg_gpu_time:.4f}s | GPU_QPS={qps_gpu:8.2f} "
            f"| prep_time={avg_query_preprocess_time:.4f}s | pipeline_time={avg_pipeline_time:.4f}s "
            f"| e2e_time={avg_e2e_time:.4f}s | E2E_QPS={qps_e2e:8.2f} "
            f"| Recall@{target_k}={recall_val:.4f}"
        )

        results["topc"].append(topc)
        results["avg_time_s"].append(avg_e2e_time)
        results["avg_time_gpu_s"].append(avg_gpu_time)
        results["avg_time_query_preprocess_s"].append(avg_query_preprocess_time)
        results["avg_time_search_pipeline_s"].append(avg_pipeline_time)
        results["avg_time_e2e_s"].append(avg_e2e_time)
        results["qps"].append(qps_e2e)
        results["qps_gpu"].append(qps_gpu)
        results["qps_e2e"].append(qps_e2e)
        results["query_preprocess_group_times_s"].append(query_preprocess_times.copy())
        results["search_pipeline_group_times_s"].append(pipeline_times.copy())
        results["gpu_group_times_s"].append(gpu_times.copy())
        results["output_validation"].append(output_validation)
        results[f"recall@{target_k}"].append(recall_val)

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        if result_callback is not None:
            result_callback(results)

    print(f"\nBenchmark completed. Results saved to: {out_path}")


# ==================================================================================
# 3. Main Execution
# ==================================================================================

if __name__ == "__main__":
    # ==========================================================
    # 核心测试参数配置
    # ==========================================================
    TOP_C = 60  # 粗排候选簇数量
    TARGET_K = 10  # 目标召回数量 (支持任意值，如 10, 50, 100, 200)
    # ==========================================================

    #print(f"Initializing Adaptive Test with TOP_C={TOP_C}, TARGET_K={TARGET_K}")

    # T2I (keep for future switch)
    # base_path = "Text2Image/base.1M.fbin"
    # query_path = "Text2Image/query.public.100K.fbin"
    # groundtruth_path = "Text2Image/my_groundtruth.ibin"
    # print("Loading T2I data...")
    # dataset = read_fbin(base_path)
    # queries = read_fbin(query_path)
    # true_neighbors = read_ibin(groundtruth_path)

    # SIFT
    print("Loading SIFT data...")
    dataset = read_fvecs("SIFT/sift_base.fvecs")
    queries = read_fvecs("SIFT/sift_query.fvecs")
    true_neighbors = read_ivecs("SIFT/sift_groundtruth.ivecs")

    dataset = torch.tensor(dataset[:]).to(device)
    queries = torch.tensor(queries[:10000]).to(device)
    raw_queries_for_diagnostics = queries.clone()
    queries = normalize_rows(queries)
    true_neighbors = torch.tensor(true_neighbors[:10000, :TARGET_K]).to(device)
    print(f"queries.shape:{queries.shape}")
    print(f"true_neighbors.shape:{true_neighbors.shape}")
    dataset_norms = torch.norm(dataset, p=2, dim=1, keepdim=True)
    dataset_normalized = dataset / dataset_norms
    print(f"dataset_normalized.shape:{dataset_normalized.shape}")
    exact_baseline = compute_exact_normalized_ip_recall_upper_bound(
        queries_normalized=queries,
        dataset_normalized=dataset_normalized,
        true_neighbors=true_neighbors,
        target_k=TARGET_K,
        database_chunk_size=100000,
    )

    CACHE = 'kmeans_cache_sift.pt'
    # CACHE = 'kmeans_cache.pt'
    ckpt = torch.load(CACHE, weights_only=False)
    cluster_centers, primary_assignments, primary_inverted_index = ckpt['centers'], ckpt['assignments'], ckpt[
        'inverted_index']

    print("Quantizing...")
    print(f"Using RaBitQ quantize num_candidates: {QUANTIZE_NUM_CANDIDATES}")
    quantizer_kwargs = {
        "dim": dataset_normalized.shape[1],
        "ex_bits": 8,
        "device": device,
    }
    if "rounding_mode" in inspect.signature(ExtendedRaBitQQuantizer).parameters:
        quantizer_kwargs["rounding_mode"] = QUANTIZE_ROUNDING_MODE
    quantizer = ExtendedRaBitQQuantizer(**quantizer_kwargs)
    setattr(quantizer, "rounding_mode", QUANTIZE_ROUNDING_MODE)
    print(f"Using RaBitQ quantize rounding mode: {QUANTIZE_ROUNDING_MODE}")

    quantize_kwargs = {
        "chunk_size": 5000,
        "num_candidates": QUANTIZE_NUM_CANDIDATES,
    }
    if "rounding_mode" in inspect.signature(quantizer.quantize_batch).parameters:
        quantize_kwargs["rounding_mode"] = QUANTIZE_ROUNDING_MODE
    else:
        print(
            "WARNING: quantize_batch does not accept rounding_mode; "
            "make sure gemini_quantize.py reads quantizer.rounding_mode."
        )
    rabitq_codes, rabitq_scales, rabitq_norms = quantizer.quantize_batch(
        dataset_normalized,
        cluster_centers,
        primary_assignments,
        **quantize_kwargs,
    )

    permutation_indices = torch.argsort(primary_assignments)
    original_indices_reordered = permutation_indices.to(device)
    primary_assignments = primary_assignments.to(device)
    cluster_centers = cluster_centers.to(device)

    codes_reordered = rabitq_codes[permutation_indices].to(device)
    scales_reordered = rabitq_scales[permutation_indices].to(torch.float16)
    norms_reordered = rabitq_norms[permutation_indices].to(torch.float16)

    P_half = quantizer.P.to(device).half()
    target_dim = quantizer.D
    print_query_bias_diagnostics("raw_queries", raw_queries_for_diagnostics, target_dim, P_half)
    print_query_bias_diagnostics("normalized_queries", queries, target_dim, P_half)
    del raw_queries_for_diagnostics

    cluster_centers_half = cluster_centers.half()
    if cluster_centers_half.shape[1] < target_dim:
        cluster_centers_half = F.pad(cluster_centers_half, (0, target_dim - cluster_centers_half.shape[1]))
    cluster_centers_rotated = torch.matmul(cluster_centers_half, P_half)

    print("\n" + "=" * 30 + "  启动自动化 QPS-Recall 测试  " + "=" * 30)

    # 你可以在这里指定想测试的 TopC 列表，我们用一个密集扫描的配置
    #test_topc_list = [10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 128, 160]

    benchmark_qps_recall_cuda_manual(
        queries=queries,
        target_dim=target_dim,
        rotation_matrix_half=P_half,
        cluster_centers_rotated=cluster_centers_rotated,
        codes_reordered=codes_reordered,
        scales_reordered=scales_reordered,
        norms_reordered=norms_reordered,
        original_indices_reordered=original_indices_reordered,
        primary_assignments=primary_assignments,
        true_neighbors=true_neighbors,
        target_k=TARGET_K,
        num_clusters=2000,
        bench_topc=None,
        output_dir="V100/QPS_recall_SIFT_recall10_batch10000_log",
        exact_baseline=exact_baseline,
    )


    # print("Running Warm-up...")
    # warmup_queries = queries_rotated[:100]
    # warmup_coarse = torch.mm(warmup_queries, cluster_centers_rotated.T)
    # warmup_scores, warmup_ids = torch.topk(warmup_coarse, TOP_C, dim=1)
    # warmup_bias = (warmup_queries.sum(dim=1, keepdim=True) * (255.0 / 2.0)).half()
    # _, _ = optimized_search(warmup_queries, codes_reordered, warmup_ids.int(), warmup_scores.float(),
    #                         scales_reordered, norms_reordered, warmup_bias, original_indices_reordered,
    #                         primary_assignments, k=TARGET_K)
    # torch.cuda.synchronize()
    # print("Warm-up finished.")
    #
    # gc.collect()
    # torch.cuda.empty_cache()
    # torch.cuda.synchronize()
    #
    # # 正式计时开始
    # global_start = time.time()
    #
    # all_coarse_scores = torch.mm(queries_rotated, cluster_centers_rotated.T)
    # top_coarse_scores, topc_ids = torch.topk(all_coarse_scores, TOP_C, dim=1)
    # max_val_half = 255.0 / 2.0
    # query_bias = (queries_rotated.sum(dim=1, keepdim=True) * max_val_half).half()
    #
    # start_time = time.time()
    #
    # raw_scores, raw_indices = optimized_search(
    #     queries=queries_rotated, codes=codes_reordered, topc_ids=topc_ids.int(), topc_scores=top_coarse_scores.float(),
    #     scales=scales_reordered, norms=norms_reordered, bias=query_bias,
    #     original_indices_reordered=original_indices_reordered,
    #     primary_assignments=primary_assignments, num_clusters=2000, k=TARGET_K
    # )
    #
    # torch.cuda.synchronize()
    # kernel_time = time.time() - start_time
    #
    # # Reduce (PyTorch 会使用高性能的 Radix Select 处理庞大矩阵)
    # final_vals, final_args = raw_scores.topk(TARGET_K, dim=1)
    # final_output_indices = torch.gather(raw_indices, 1, final_args)
    #
    # torch.cuda.synchronize()
    # total_latency = time.time() - global_start
    #
    # print("-" * 30)
    # print(f"Kernel QPS: {queries.shape[0] / kernel_time:.2f}")
    # print(f"End-to-End QPS:  {queries.shape[0] / total_latency:.2f}")
    # print("-" * 30)
    # avg_recall, recall_list = compute_recall_torch(final_output_indices.long(), true_neighbors)
    # print(f"CUDA Kernel Recall@{TARGET_K}: {avg_recall:.4f} (TopC={TOP_C})")
    # print("=" * 60 + "\n")
