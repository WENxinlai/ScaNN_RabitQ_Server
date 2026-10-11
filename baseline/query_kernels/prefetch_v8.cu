// Kernel v8: D128 register-prefetch, Q32/Q64 alias; v7 stays unchanged.
// Prior kernels remain unchanged. Shared storage is 12 KiB (Q32) or 20 KiB (Q64).
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <vector>
#include <algorithm>
using namespace nvcuda;
#define WARP_SIZE 32
#define THREADS_PER_BLOCK 128
template <int K, int QT, bool PROFILE, bool ALIAS>
__global__ void kernel_query_tiles(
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
    int dim, int top_c, const int* tile_tasks, const int* tile_bases, const int* tile_prefix, int active_clusters, unsigned long long* profile
) {
    static_assert((QT==32 || QT==64) && ALIAS, "D128 prefetch requires Q32/Q64 alias");
    if (blockIdx.x >= tile_prefix[active_clusters]) return;
    int task_idx = tile_tasks[blockIdx.x];
    int cluster_id = task_cluster_ids[task_idx];
    int c_start = cluster_offsets[cluster_id];
    int c_end = cluster_offsets[cluster_id + 1];
    int c_size = c_end - c_start;
    int q_task_start = task_ptrs[task_idx];
    int q_task_end = task_ptrs[task_idx + 1];
    int num_queries = q_task_end - q_task_start;

    if (c_size == 0 || num_queries == 0) return;

    extern __shared__ half smem[];
    // Candidate storage is dead after all warps finish reading their B fragments.
    // ALIAS reuses it for score output; guard the transition with a block barrier.
    const int scratch_halves = ALIAS ? max(16*dim, QT*16*2) : 16*dim;
    half* smem_vectors = smem;
    half* smem_queries = smem + scratch_halves;
    float* smem_results = ALIAS ? reinterpret_cast<float*>(smem_vectors)
                               : reinterpret_cast<float*>(smem_queries + QT*dim);
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int owned_query = warp_id*16 + lane;

    unsigned long long elapsed[4] = {0,0,0,0}, stamp = 0;
    const int first_q = tile_bases[blockIdx.x];
    const int end_q = min(first_q + QT, num_queries);
    for (int q_base = first_q; q_base < end_q; q_base += QT) {
        int current_q_batch = min(QT, num_queries - q_base);
        float top_scores[K];
        int top_indices[K];

        #pragma unroll
        for(int i = 0; i < K; ++i) { top_scores[i] = -1e9f; top_indices[i] = -1; }

        if constexpr (PROFILE) { if(threadIdx.x==0) stamp=clock64(); }
        // D-major 16x16 tiles: every WMMA load has leading dimension 16.
        // Only addresses change; operands and ascending 16D accumulation do not.
        for (int i=threadIdx.x; i<QT*(dim/2); i+=THREADS_PER_BLOCK) {
            int row=i/(dim/2), col=2*(i%(dim/2));
            const int dst=(col/16)*QT*16 + row*16 + col%16;
            *reinterpret_cast<unsigned int*>(smem_queries+dst) = row<current_q_batch
                ? *reinterpret_cast<const unsigned int*>(queries+task_query_indices[q_task_start+q_base+row]*dim+col) : 0u;
        }
        __syncthreads();
        if constexpr (PROFILE) { if(threadIdx.x==0) elapsed[0]+=clock64()-stamp; }
        // 4 packed uint32 values per thread cover 16 candidates x D128.
        // Array indices are compile-time constants to avoid local-memory arrays.
        if constexpr (PROFILE) { if(threadIdx.x==0) stamp=clock64(); }
        unsigned int packed[4];
        #pragma unroll
        for (int j=0; j<4; ++j) {
            const int i=threadIdx.x+128*j;
                const int row=i/32, col=4*(i%32);
            packed[j] = row<c_size
                ? *reinterpret_cast<const unsigned int*>(cluster_codes+(c_start+row)*128+col) : 0u;
        }
        if constexpr (PROFILE) { if(threadIdx.x==0) elapsed[0]+=clock64()-stamp; }
        for (int c_base=0; c_base<c_size; c_base+=16) {
            int current_c_batch=min(16,c_size-c_base);
            if constexpr (PROFILE) { if(threadIdx.x==0) stamp=clock64(); }
            #pragma unroll
            for (int j=0; j<4; ++j) {
                const int i=threadIdx.x+128*j;
                const int row=i/32, col=4*(i%32);
                const unsigned int v=packed[j];
                const int dst=(col/16)*16*16 + row*16 + col%16;
                reinterpret_cast<half2*>(smem_vectors+dst)[0]=__floats2half2_rn(float(v&255),float((v>>8)&255));
                reinterpret_cast<half2*>(smem_vectors+dst)[1]=__floats2half2_rn(float((v>>16)&255),float(v>>24));
            }
            __syncthreads();
            // Issue next tile loads before the current tile's independent WMMA.
            // No shared double buffer: packed[] is consumed on the next iteration.
            #pragma unroll
            for (int j=0; j<4; ++j) {
                const int i=threadIdx.x+128*j;
                const int row=i/32, col=4*(i%32);
                if (c_base+16+row<c_size) {
                    const unsigned int* ptr=reinterpret_cast<const unsigned int*>(cluster_codes+(c_start+c_base+16+row)*128+col);
                    asm volatile("ld.global.u32 %0, [%1];" : "=r"(packed[j]) : "l"(ptr));
                } else { packed[j]=0u; }
            }
            if constexpr (PROFILE) { if(threadIdx.x==0) { elapsed[0]+=clock64()-stamp; stamp=clock64(); } }
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator,16,16,16,float> acc_frag;
            wmma::fill_fragment(acc_frag,0.0f);
            if (warp_id*16<current_q_batch) {
                for (int d=0; d<dim; d+=16) {
                    wmma::load_matrix_sync(a_frag,smem_queries+d*QT+warp_id*16*16,16);
                    wmma::load_matrix_sync(b_frag,smem_vectors+d*16,16);
                    wmma::mma_sync(acc_frag,a_frag,b_frag,acc_frag);
                }
            }
            if constexpr (ALIAS) __syncthreads();
            if (warp_id*16<current_q_batch)
                wmma::store_matrix_sync(smem_results+warp_id*16*16,acc_frag,16,wmma::mem_row_major);
            __syncwarp();
            if constexpr (PROFILE) { if(threadIdx.x==0) elapsed[1]+=clock64()-stamp; }

            if constexpr (PROFILE) { if(threadIdx.x==0) stamp=clock64(); }
            if ((lane < 16) && owned_query < current_q_batch) {
                int local_q_idx = owned_query;
                int global_q_id = task_query_indices[q_task_start + q_base + local_q_idx];
                float c_score = coarse_scores[q_task_start + q_base + local_q_idx];
                half b_q = query_bias[global_q_id];

                for (int c_idx = 0; c_idx < current_c_batch; ++c_idx) {
                    float dot = smem_results[local_q_idx * 16 + c_idx];
                    int global_c_offset = c_start + c_base + c_idx;
                    float final_score = c_score + __half2float(scales[global_c_offset]) * (dot - __half2float(b_q)) * __half2float(norms[global_c_offset]);

                    if (final_score > top_scores[K - 1]) {

                            // Stable insertion: earlier equal-score candidates keep priority.
                            // Every array subscript becomes a compile-time register index.
                            const int candidate_id=original_indices[global_c_offset];
                            #pragma unroll
                            for (int j=K-1; j>=0; --j) {
                                if (final_score>top_scores[j]) {
                                    if (j<K-1) {
                                        top_scores[j+1]=top_scores[j];
                                        top_indices[j+1]=top_indices[j];
                                    }
                                    top_scores[j]=final_score;
                                    top_indices[j]=candidate_id;
                                }
                            }

                    }
                }
            }
            __syncthreads();
            if constexpr (PROFILE) { if(threadIdx.x==0) elapsed[2]+=clock64()-stamp; }
        }

        if constexpr (PROFILE) { if(threadIdx.x==0) stamp=clock64(); }
        if ((lane < 16) && owned_query < current_q_batch) {
            int task_offset_idx = q_task_start + q_base + owned_query;
            long long base_idx = (long long)task_query_indices[task_offset_idx] * (top_c * K) + task_rank_indices[task_offset_idx] * K;
            #pragma unroll
            for(int i = 0; i < K; ++i) {
                output_scores[base_idx + i] = top_scores[i];
                output_indices[base_idx + i] = top_indices[i];
            }
        }
        if constexpr (PROFILE) {
            __syncthreads();
            if(threadIdx.x==0) elapsed[3]+=clock64()-stamp;
        }
    }
    if constexpr (PROFILE) { if(threadIdx.x==0) for(int j=0;j<4;++j) profile[blockIdx.x*4+j]=elapsed[j]; }
}


__global__ void expand_query_tiles(const int* ptrs, const int* prefix,
                                   int* tile_tasks, int* tile_bases, int qt) {
    int task = blockIdx.x;
    int count = (ptrs[task+1] - ptrs[task] + qt - 1) / qt;
    for (int tile = threadIdx.x; tile < count; tile += blockDim.x) {
        tile_tasks[prefix[task] + tile] = task;
        tile_bases[prefix[task] + tile] = tile * qt;
    }
}

std::vector<torch::Tensor> launch_query_tiles(
    torch::Tensor codes, torch::Tensor offsets, torch::Tensor queries,
    torch::Tensor qids, torch::Tensor ranks, torch::Tensor ptrs, torch::Tensor clusters,
    torch::Tensor scales, torch::Tensor norms, torch::Tensor bias, torch::Tensor coarse,
    torch::Tensor original_ids, int64_t top_c, int64_t nq, int64_t dtile, int64_t qt, bool profile_enabled, bool alias_enabled) {
    const bool split = true;
    TORCH_CHECK((qt==32 || qt==64) && alias_enabled, "D128 prefetch requires Q32/Q64 alias");
    TORCH_CHECK(codes.is_cuda() && codes.scalar_type() == torch::kUInt8 && codes.is_contiguous(), "codes must be contiguous CUDA uint8");
    c10::cuda::CUDAGuard guard(codes.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(codes.get_device());
    for (const auto& x : {offsets,qids,ranks,ptrs,clusters,original_ids}) {
        TORCH_CHECK(x.device() == codes.device() && x.scalar_type() == torch::kInt32 && x.is_contiguous() && x.dim() == 1, "index arrays must be contiguous int32 on the same GPU");
    }
    for (const auto& x : {queries,scales,norms,bias}) {
        TORCH_CHECK(x.device() == codes.device() && x.scalar_type() == torch::kFloat16 && x.is_contiguous(), "query and scale arrays must be contiguous half on the same GPU");
    }
    TORCH_CHECK(coarse.device() == codes.device() && coarse.scalar_type() == torch::kFloat32 && coarse.is_contiguous(), "coarse scores must be contiguous float32");
    TORCH_CHECK(codes.dim()==2, "codes must be a matrix");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(codes.data_ptr())%4==0 && reinterpret_cast<uintptr_t>(queries.data_ptr())%4==0, "packed loads require 4-byte alignment");
    const int dim = codes.size(1), nt = clusters.numel();
    TORCH_CHECK(codes.dim()==2 && queries.dim()==2 && queries.size(1)==dim && dim%16==0 && dim>0, "dimensions must match and be multiples of 16");
    TORCH_CHECK(dim==128 && dtile==0, "prefetch v8 supports D128 full-D only");
    TORCH_CHECK(nq==queries.size(0) && top_c>0 && top_c<=2000 && ptrs.numel()==nt+1, "invalid task shapes");
    TORCH_CHECK(qids.numel()==nq*top_c && ranks.numel()==qids.numel() && coarse.numel()==qids.numel(), "query tasks must cover all selected clusters");
    TORCH_CHECK(scales.numel()==codes.size(0) && norms.numel()==codes.size(0) && original_ids.numel()==codes.size(0) && bias.numel()==nq, "metadata size mismatch");
    auto opts_f = codes.options().dtype(torch::kFloat32);
    auto opts_i = codes.options().dtype(torch::kInt32);
    auto scores = torch::full({nq,top_c*10}, -1e9, opts_f);
    auto ids = torch::full({nq,top_c*10}, -1, opts_i);
    if (!nt || !nq) return {scores,ids};
    torch::Tensor prefix, tasks, bases;
    int blocks = nt;
    if (split) {
        auto sizes = ptrs.slice(0,1,nt+1) - ptrs.slice(0,0,nt);
        auto tile_counts = torch::floor_divide(sizes + qt - 1, qt);
        prefix = torch::cat({torch::zeros({1},opts_i), tile_counts.cumsum(0,torch::kInt32)});
        // sum ceil(n_i/qt) <= floor(sum n_i/qt) + number of active clusters.
        // Overlaunch a bounded number of blocks; no device->host count transfer.
        blocks = qids.numel()/qt + nt;
        tasks = torch::empty({blocks},opts_i); bases = torch::empty({blocks},opts_i);
        expand_query_tiles<<<nt,128,0,stream>>>(ptrs.data_ptr<int>(),prefix.data_ptr<int>(),tasks.data_ptr<int>(),bases.data_ptr<int>(),qt);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    int shared = qt*dim*sizeof(half) + (alias_enabled ? std::max(16*dim*int(sizeof(half)),int(qt)*16*int(sizeof(float))) : 16*dim*sizeof(half)+qt*16*sizeof(float));
    auto profile = profile_enabled ? torch::zeros({blocks,4},codes.options().dtype(torch::kInt64)) : torch::empty({0},codes.options().dtype(torch::kInt64));
    #define RUN(Q,P,A) \
        if (shared>48*1024) { C10_CUDA_CHECK(cudaFuncSetAttribute(kernel_query_tiles<10,Q,P,A>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared)); } \
        kernel_query_tiles<10,Q,P,A><<<blocks,128,shared,stream>>>( \
            codes.data_ptr<uint8_t>(),offsets.data_ptr<int>(),reinterpret_cast<half*>(queries.data_ptr()), \
            qids.data_ptr<int>(),ranks.data_ptr<int>(),ptrs.data_ptr<int>(),clusters.data_ptr<int>(), \
            reinterpret_cast<half*>(scales.data_ptr()),reinterpret_cast<half*>(norms.data_ptr()),reinterpret_cast<half*>(bias.data_ptr()), \
            coarse.data_ptr<float>(),original_ids.data_ptr<int>(),scores.data_ptr<float>(),ids.data_ptr<int>(), \
            dim,top_c,tasks.data_ptr<int>(),bases.data_ptr<int>(),prefix.data_ptr<int>(),nt, \
            profile_enabled?reinterpret_cast<unsigned long long*>(profile.data_ptr<int64_t>()):nullptr)
    #define OPTIONS(P) if(qt==32) { RUN(32,P,true); } else { RUN(64,P,true); }
    if(profile_enabled) { OPTIONS(true); } else { OPTIONS(false); }
    #undef OPTIONS
    #undef SELECT
    #undef RUN
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if(profile_enabled) return {scores,ids,profile};
    return {scores,ids};
}
