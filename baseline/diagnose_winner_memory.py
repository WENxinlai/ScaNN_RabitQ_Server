"""Separate allocator high-water marks by build stage outside formal timing."""
import argparse
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from benchmark_index_build import dataset
from benchmark_query_round13 import assert_exclusive
from benchmark_similarity_join import OursBackend, write_json
from benchmark_winner_assignment import OPTIONS, METHODS
from baseline.index_build_kernels.cached import CachedBuilder


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    uuid = subprocess.check_output(["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
        "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
    x, *_ = dataset("LAION")
    report = {}
    for method, cls in {**METHODS, "cached": CachedBuilder}.items():
        args = SimpleNamespace(seed=100, clusters=2000, kmeans_iters=100,
            index_backend="cuda_"+method, quantize_backend="fused", index_options=OPTIONS)
        assert_exclusive(uuid)
        b = OursBackend(x, args)
        readings = report[method] = {"assignment": [], "update": []}

        def start_interval():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        def finish_interval():
            torch.cuda.synchronize()
            return torch.cuda.max_memory_allocated()

        def sample(fn, phase):
            def wrapped(*args, **kwargs):
                start_interval()
                result = fn(*args, **kwargs)
                peak = finish_interval()
                if phase == "quantization":
                    readings[phase] = peak
                    start_interval()
                else:
                    readings[phase].append(peak)
                return result
            return wrapped

        with patch.object(cls, "assign", sample(cls.assign, "assignment")), \
             patch.object(cls, "update", sample(cls.update, "update")), \
             patch.object(b.quantizer_cls, "quantize_batch", sample(b.quantizer_cls.quantize_batch, "quantization")):
            b.build()
        readings["layout"] = finish_interval()
        assert_exclusive(uuid)
        write_json(a.output, report)
        del b
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
