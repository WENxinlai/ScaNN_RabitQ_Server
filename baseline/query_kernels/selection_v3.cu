// Round 3: stable register insertion and aligned packed loads. Based on tiles_v2.cu; v1/v2 remain unchanged.
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <vector>
using namespace nvcuda;
#define WARP_SIZE 32
#define THREADS_PER_BLOCK 128
template <int K, int DTILE, bool SPLIT, int QT, bool PROFILE, bool UNROLL, bool PACKED>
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
    if (SPLIT && blockIdx.x >= tile_prefix[active_clusters]) return;
    int task_idx = SPLIT ? tile_tasks[blockIdx.x] : blockIdx.x;
    int cluster_id = task_cluster_ids[task_idx];
    int c_start = cluster_offsets[cluster_id];
    int c_end = cluster_offsets[cluster_id + 1];
    int c_size = c_end - c_start;
    int q_task_start = task_ptrs[task_idx];
    int q_task_end = task_ptrs[task_idx + 1];
    int num_queries = q_task_end - q_task_start;

    if (c_size == 0 || num_queries == 0) return;

    extern __shared__ half smem[];
    const int stride = DTILE == 0 ? dim : DTILE;
    half* smem_vectors = smem;
    half* smem_queries = smem + 16 * stride;
    float* smem_results = (float*)(smem_queries + QT * stride);
    int warp_id = threadIdx.x / WARP_SIZE;

    unsigned long long elapsed[4] = {0,0,0,0}, stamp = 0;
    const int first_q = SPLIT ? tile_bases[blockIdx.x] : 0;
    const int end_q = SPLIT ? min(first_q + QT, num_queries) : num_queries;
    for (int q_base = first_q; q_base < end_q; q_base += QT) {
        int current_q_batch = min(QT, num_queries - q_base);
        float top_scores[K];
        int top_indices[K];

        #pragma unroll
        for(int i = 0; i < K; ++i) { top_scores[i] = -1e9f; top_indices[i] = -1; }

        if constexpr (PROFILE) { if(threadIdx.x==0) stamp=clock64(); }
        if constexpr (DTILE == 0) {
        if constexpr (PACKED) {
            for (int i=threadIdx.x; i<QT*(dim/2); i+=THREADS_PER_BLOCK) {
                int row=i/(dim/2), col=i%(dim/2);
                reinterpret_cast<unsigned int*>(smem_queries)[i] = row<current_q_batch
                    ? reinterpret_cast<const unsigned int*>(queries)[task_query_indices[q_task_start+q_base+row]*(dim/2)+col] : 0u;
            }
        } else {
        for (int i = threadIdx.x; i < QT * dim; i += THREADS_PER_BLOCK) {
            int row = i / dim; int col = i % dim;
            if (row < current_q_batch) {
                smem_queries[row * dim + col] = queries[task_query_indices[q_task_start + q_base + row] * dim + col];
            } else {
                smem_queries[row * dim + col] = __float2half(0.0f);
            }
        }
        }
        __syncthreads();

        }

        if constexpr (PROFILE) { if(threadIdx.x==0) elapsed[0]+=clock64()-stamp; }
        for (int c_base = 0; c_base < c_size; c_base += 16) {
            int current_c_batch = min(16, c_size - c_base);
            if constexpr (DTILE == 0) {
            if constexpr (PROFILE) { if(threadIdx.x==0) stamp=clock64(); }
            if constexpr (PACKED) {
            for (int i=threadIdx.x; i<16*(dim/4); i+=THREADS_PER_BLOCK) {
                int row=i/(dim/4), col=4*(i%(dim/4));
                unsigned int v = row<current_c_batch ? *reinterpret_cast<const unsigned int*>(cluster_codes+(c_start+c_base+row)*dim+0+col) : 0u;
                reinterpret_cast<half2*>(smem_vectors)[2*i] = __floats2half2_rn(float(v&255),float((v>>8)&255));
                reinterpret_cast<half2*>(smem_vectors)[2*i+1] = __floats2half2_rn(float((v>>16)&255),float(v>>24));
            }
            } else {
            for (int i = threadIdx.x; i < 16 * dim; i += THREADS_PER_BLOCK) {
                int row = i / dim; int col = i % dim;
                if (row < current_c_batch) {
                    smem_vectors[row * dim + col] = __float2half((float)cluster_codes[(c_start + c_base + row) * dim + col]);
                } else {
                    smem_vectors[row * dim + col] = __float2half(0.0f);
                }
            }
            }
            __syncthreads();

            if constexpr (PROFILE) { if(threadIdx.x==0) { elapsed[0]+=clock64()-stamp; stamp=clock64(); } }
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

            if constexpr (PROFILE) { if(threadIdx.x==0) elapsed[1]+=clock64()-stamp; }
            } else {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_frag;
            wmma::fill_fragment(acc_frag, 0.0f);
            for (int d_base = 0; d_base < dim; d_base += DTILE) {
                if constexpr (PROFILE) { if(threadIdx.x==0) stamp=clock64(); }
                if constexpr (PACKED) {
                    for (int i=threadIdx.x; i<QT*(DTILE/2); i+=THREADS_PER_BLOCK) {
                        int row=i/(DTILE/2), col=2*(i%(DTILE/2));
                        reinterpret_cast<unsigned int*>(smem_queries)[i] = row<current_q_batch && d_base+col<dim
                            ? *reinterpret_cast<const unsigned int*>(queries+task_query_indices[q_task_start+q_base+row]*dim+d_base+col) : 0u;
                    }
            for (int i=threadIdx.x; i<16*(DTILE/4); i+=THREADS_PER_BLOCK) {
                int row=i/(DTILE/4), col=4*(i%(DTILE/4));
                unsigned int v = row<current_c_batch && d_base+col<dim ? *reinterpret_cast<const unsigned int*>(cluster_codes+(c_start+c_base+row)*dim+d_base+col) : 0u;
                reinterpret_cast<half2*>(smem_vectors)[2*i] = __floats2half2_rn(float(v&255),float((v>>8)&255));
                reinterpret_cast<half2*>(smem_vectors)[2*i+1] = __floats2half2_rn(float((v>>16)&255),float(v>>24));
            }
                } else {
                for (int i = threadIdx.x; i < QT * DTILE; i += THREADS_PER_BLOCK) {
                    int row = i / DTILE, col = i % DTILE;
                    smem_queries[i] = row < current_q_batch && d_base + col < dim
                        ? queries[task_query_indices[q_task_start + q_base + row] * dim + d_base + col]
                        : __float2half(0.0f);
                }
                for (int i = threadIdx.x; i < 16 * DTILE; i += THREADS_PER_BLOCK) {
                    int row = i / DTILE, col = i % DTILE;
                    smem_vectors[i] = row < current_c_batch && d_base + col < dim
                        ? __float2half((float)cluster_codes[(c_start + c_base + row) * dim + d_base + col])
                        : __float2half(0.0f);
                }
                }
                __syncthreads();
                if constexpr (PROFILE) { if(threadIdx.x==0) { elapsed[0]+=clock64()-stamp; stamp=clock64(); } }
                if (warp_id * 16 < current_q_batch) {
                    // Preserve the original ascending 16-dimensional accumulation order.
                    for (int d = 0; d < min(DTILE, dim - d_base); d += 16) {
                        wmma::load_matrix_sync(a_frag, smem_queries + warp_id * 16 * DTILE + d, DTILE);
                        wmma::load_matrix_sync(b_frag, smem_vectors + d, DTILE);
                        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                    }
                }
                __syncthreads();
                if constexpr (PROFILE) { if(threadIdx.x==0) elapsed[1]+=clock64()-stamp; }
            }
            if constexpr (PROFILE) { if(threadIdx.x==0) stamp=clock64(); }
            if (warp_id * 16 < current_q_batch) {
                wmma::store_matrix_sync(smem_results + warp_id * 16 * 16, acc_frag, 16, wmma::mem_row_major);
            }
            __syncthreads();
            if constexpr (PROFILE) { if(threadIdx.x==0) elapsed[1]+=clock64()-stamp; }
            }

            if constexpr (PROFILE) { if(threadIdx.x==0) stamp=clock64(); }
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
                        if constexpr (UNROLL) {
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
                        } else {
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
            }
            __syncthreads();
            if constexpr (PROFILE) { if(threadIdx.x==0) elapsed[2]+=clock64()-stamp; }
        }

        if constexpr (PROFILE) { if(threadIdx.x==0) stamp=clock64(); }
        if (threadIdx.x < current_q_batch) {
            int task_offset_idx = q_task_start + q_base + threadIdx.x;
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
    torch::Tensor original_ids, int64_t top_c, int64_t nq, int64_t dtile, int64_t qt, bool profile_enabled, bool unroll_enabled, bool packed_enabled) {
    const bool split = true;
    TORCH_CHECK(qt==32 || qt==64, "query tile must be 32/64");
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
    const int dim = codes.size(1), nt = clusters.numel();
    TORCH_CHECK(codes.dim()==2 && queries.dim()==2 && queries.size(1)==dim && dim%16==0 && dim>0, "dimensions must match and be multiples of 16");
    TORCH_CHECK(dim<=512 && (dtile==0 || dtile==128), "supported dimensions <=512, dtile=0 or128");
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
    int shared = (16+qt)*(dtile ? dtile:dim)*sizeof(half)+qt*16*sizeof(float);
    auto profile = profile_enabled ? torch::zeros({blocks,4},codes.options().dtype(torch::kInt64)) : torch::empty({0},codes.options().dtype(torch::kInt64));
    #define RUN(D,Q,P,U,V) \
        if (shared>48*1024) { C10_CUDA_CHECK(cudaFuncSetAttribute(kernel_query_tiles<10,D,true,Q,P,U,V>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared)); } \
        kernel_query_tiles<10,D,true,Q,P,U,V><<<blocks,128,shared,stream>>>( \
            codes.data_ptr<uint8_t>(),offsets.data_ptr<int>(),reinterpret_cast<half*>(queries.data_ptr()), \
            qids.data_ptr<int>(),ranks.data_ptr<int>(),ptrs.data_ptr<int>(),clusters.data_ptr<int>(), \
            reinterpret_cast<half*>(scales.data_ptr()),reinterpret_cast<half*>(norms.data_ptr()),reinterpret_cast<half*>(bias.data_ptr()), \
            coarse.data_ptr<float>(),original_ids.data_ptr<int>(),scores.data_ptr<float>(),ids.data_ptr<int>(), \
            dim,top_c,tasks.data_ptr<int>(),bases.data_ptr<int>(),prefix.data_ptr<int>(),nt, \
            profile_enabled?reinterpret_cast<unsigned long long*>(profile.data_ptr<int64_t>()):nullptr)
    #define DISPATCH(Q,P,U,V) if(dtile==0) { RUN(0,Q,P,U,V); } else { RUN(128,Q,P,U,V); }
    #define SELECT(P,U,V) if(qt==32) { DISPATCH(32,P,U,V); } else { DISPATCH(64,P,U,V); }
    #define OPTIONS(P) if(unroll_enabled) { if(packed_enabled) { SELECT(P,true,true); } else { SELECT(P,true,false); } } else { if(packed_enabled) { SELECT(P,false,true); } else { SELECT(P,false,false); } }
    if(profile_enabled) { OPTIONS(true); } else { OPTIONS(false); }
    #undef OPTIONS
    #undef SELECT
    #undef DISPATCH
    #undef RUN
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if(profile_enabled) return {scores,ids,profile};
    return {scores,ids};
}
