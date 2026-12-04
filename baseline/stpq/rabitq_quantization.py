"""Opt-in candidate-score fusion; all other RaBitQ operations stay unchanged."""
import torch
from gemini_quantize import ExtendedRaBitQQuantizer
from functools import lru_cache
from pathlib import Path
from torch.utils.cpp_extension import load

@lru_cache(None)
def load_extension():
    return load(name="stpq_rabitq_quantization_v1", sources=[str(Path(__file__).with_name("rabitq_quantization.cu"))], extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "--fmad=false"], verbose=False)


class FusedRaBitQQuantizer(ExtendedRaBitQQuantizer):
    def find_optimal_t_grid_search(self, o_prime_batch, num_candidates=128):
        if (not o_prime_batch.is_cuda or o_prime_batch.dtype != torch.float32
                or not o_prime_batch.is_contiguous() or self.D > 1024):
            return super().find_optimal_t_grid_search(o_prime_batch, num_candidates)
        max_vals = o_prime_batch.max(dim=1, keepdim=True).values.clamp(min=1e-6)
        limit = (self.max_int - 1) / 2.0
        t_start = (limit / 3.0) / max_vals
        t_end = (limit + 10.0) / max_vals
        steps = torch.linspace(0, 1, num_candidates, device=self.device).unsqueeze(0)
        # Preserve PyTorch linspace, broadcasting and FP32 arithmetic exactly.
        candidates = t_start.unsqueeze(1) + steps.unsqueeze(2) * (t_end-t_start).unsqueeze(1)
        scores = load_extension().quantization_scores(o_prime_batch, candidates.squeeze(2), limit)
        best = torch.argmax(scores, dim=1)
        return torch.gather(candidates, 1, best.view(-1, 1, 1)).squeeze(1)
