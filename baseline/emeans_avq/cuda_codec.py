from functools import lru_cache
from pathlib import Path
import torch


@lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load
    return load(name='emeans_avq_encode_v1', sources=[str(Path(__file__).with_name('encode.cu'))],
                extra_cflags=['-O3'], extra_cuda_cflags=['-O3', '--fmad=false'], verbose=False)


def encode(x, residuals, books, avq=True, threshold=.2, rounds=10):
    # Validate assumptions before entering native kernel; all this work belongs
    # inside fresh-encoding timing. No host copies of dataset contents.
    if not bool(torch.isfinite(x).all() & torch.isfinite(residuals).all() & torch.isfinite(books).all()):
        raise ValueError('Non-finite input')
    norm2=x.double().square().sum(1)
    if bool((norm2 <= threshold**2).any()):
        raise ValueError('Threshold above norm')
    if avq and bool(((x.shape[1]-1)*threshold**2/(norm2-threshold**2) < 1).any()):
        raise ValueError('Requires eta >= 1')
    return extension().encode(x.contiguous(),residuals.contiguous(),books.contiguous(),threshold,rounds,avq)
