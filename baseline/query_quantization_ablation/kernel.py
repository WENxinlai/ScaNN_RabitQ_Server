"""FP16 variants with the same launch geometry as accepted quantized variants."""
from functools import lru_cache
from pathlib import Path
from torch.utils.cpp_extension import load

HERE = Path(__file__).resolve().parent
CONFIG = {'scan_v6_q32_alias': ('layout', 32),
          'scan_v8_q64_prefetch': ('prefetch', 64),
          'scan_v9_q32_t64': ('twowarp', 32)}


@lru_cache(None)
def extension(kind):
    return load(name='fp16_ablation_'+kind+'_v1',
                sources=[str(HERE/'bindings.cpp'), str(HERE/(kind+'_fp16.cu'))],
                extra_cflags=['-O3'], extra_cuda_cflags=['-O3', '--use_fast_math'], verbose=False)


def launch(backend, vectors, offsets, queries, qids, ranks, ptrs, clusters,
           dummy, coarse, original_ids, top_c, profile=False):
    kind, qt = CONFIG[backend]
    return extension(kind).launch_query_tiles(vectors, offsets, queries, qids, ranks, ptrs, clusters,
             dummy, dummy, dummy, coarse, original_ids, top_c, len(queries), 0, qt, profile, True)
