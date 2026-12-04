"""Fixed-routing cluster-centric query, with on-chip PQ/AVQ reconstruction.

PQ and AVQ differ only in stored codeword IDs. Both use the SAME scan kernel.
Current prototype is SIFT D=128 only, q32 / 128 threads, fused local top-10.
"""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import hashlib
import torch

HERE = Path(__file__).resolve().parent


def generated_source():
    """Derive from the FP16 control without editing any existing source file."""
    source = HERE.parent/'query_quantization_ablation/layout_fp16.cu'
    text = source.read_text()
    substitutions = [
        ('const half* __restrict__ cluster_codes,', 'const uint8_t* __restrict__ cluster_codes,'),
        ('codes.scalar_type() == torch::kFloat16', 'codes.scalar_type() == torch::kUInt8'),
        ('codes must be contiguous CUDA half', 'codes must be contiguous CUDA uint8'),
        ('const int dim = codes.size(1), nt = clusters.numel();',
         'const int dim = queries.size(1), nt = clusters.numel();'),
        ('dim%16==0 && dim>0', 'dim==128 && codes.size(1)*2==dim'),
        ('reinterpret_cast<half*>(codes.data_ptr()),offsets.data_ptr<int>()',
         'codes.data_ptr<uint8_t>(),offsets.data_ptr<int>()'),
    ]
    for old, new in substitutions:
        if text.count(old) != 1:
            raise RuntimeError(f'FP16 source changed; audit derivation: {old}')
        text = text.replace(old, new)
    start = text.index('            for (int i=threadIdx.x; i<16*(dim/4);')
    end = text.index('            __syncthreads();', start)
    text = text[:start] + '''            // Codebooks: [D/2,256,2] half in scales; IVF centers half in norms.
            // Reconstruct only this candidate tile, directly into shared memory.
            for (int i=threadIdx.x; i<16*dim; i+=THREADS_PER_BLOCK) {
                int row=i/dim, col=i%dim, sub=col/2;
                half value=__float2half(0.0f);
                if (row<current_c_batch) {
                    int code=cluster_codes[(c_start+c_base+row)*(dim/2)+sub];
                    float r=__half2float(scales[(sub*256+code)*2+col%2]);
                    float c=__half2float(norms[cluster_id*dim+col]);
                    value=__float2half_rn(c+r);
                }
                int dst=(col/16)*16*16 + row*16 + col%16;
                smem_vectors[dst]=value;
            }
''' + text[end:]
    check = '    TORCH_CHECK(original_ids.numel()==codes.size(0), "metadata size mismatch");'
    text = text.replace(check, check + '''
    TORCH_CHECK(scales.numel()==(dim/2)*256*2, "expected 256 two-dimensional codewords per subspace");
    TORCH_CHECK(norms.dim()==2 && norms.size(1)==dim && norms.size(0)+1==offsets.numel(), "invalid IVF centers");
''')
    return text, hashlib.sha256(source.read_bytes()).hexdigest()


@lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load
    text, base_sha = generated_source()
    build = Path('/home/lwx/.cache/emeans_avq/kernel')
    build.mkdir(parents=True, exist_ok=True)
    code = build/'decode_scan.cu'
    # Preserve mtime so a new Python worker can reuse the compiled extension.
    if not code.exists() or code.read_text() != text:
        code.write_text(text)
    key = hashlib.sha256(text.encode()).hexdigest()[:12]
    return load(name='emeans_avq_decode_'+key,
        sources=[str(HERE.parent/'query_quantization_ablation/bindings.cpp'), str(code)],
        extra_cflags=['-O3'], extra_cuda_cflags=['-O3', '--use_fast_math'], verbose=False)


@torch.no_grad()
def prepare_index(x, centers, labels, *, codes=None, books=None, predecode=False):
    """Per-method storage only. Full reconstructed rows exist only in control."""
    from .codec import decode
    if x.shape[1] != 128:
        raise ValueError('Initial query implementation is SIFT D128 only')
    ids = labels.argsort(stable=True)
    offsets = torch.cat([torch.zeros(1, device=x.device, dtype=torch.int64),
        torch.bincount(labels, minlength=len(centers)).cumsum(0)]).int()
    c_half = centers.half().contiguous()
    raw = None
    if codes is None:
        raw = x[ids].half().contiguous()
    elif predecode:
        raw = torch.empty_like(x, dtype=torch.float16)
        for a in range(0, len(ids), 4096):
            ii = ids[a:a+4096]
            raw[a:a+len(ii)] = (c_half[labels[ii]].float()+decode(codes[ii], books).float()).half()
    return SimpleNamespace(centers=centers, center_half=c_half,
        offsets=offsets, ids=ids.int(), raw=raw,
        codes=None if raw is not None else codes[ids].contiguous(),
        books=None if raw is not None else books.contiguous(),
        dummy=torch.empty(0, device=x.device, dtype=torch.float16))


@torch.no_grad()
def search(index, q, top_c):
    from baseline.query_kernels.routing import prepare
    from baseline.query_quantization_ablation.kernel import launch
    # Common FP32 router for every representation. FP16 only for the inner scan.
    coarse, clusters = (q @ index.centers.T).topk(top_c, dim=1)
    qh = q.half().contiguous()
    qids, ranks, ptrs, active, cs = prepare(clusters.int(), coarse.float(), len(index.centers))
    if index.raw is not None:
        scores, ids = launch('scan_v6_q32_alias', index.raw, index.offsets, qh,
            qids, ranks, ptrs, active, index.dummy, cs, index.ids, top_c)
    else:
        scores, ids = extension().launch_query_tiles(index.codes, index.offsets, qh,
            qids, ranks, ptrs, active, index.books, index.center_half, index.dummy,
            cs, index.ids, top_c, len(q), 0, 32, False, True)
    final, rank = scores.topk(10, dim=1)
    return ids.gather(1, rank), final
