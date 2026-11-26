"""LAION full-build ablation; run each method in a fresh process on the same GPU."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
from types import SimpleNamespace

import torch
from benchmark_index_build import dataset
from benchmark_query_tiles import quality
from benchmark_query_round13 import assert_exclusive
from benchmark_similarity_join import OursBackend, ROOT, write_json
from profile_query_pipeline import measure
from baseline.index_build_kernels.optimized import Builder
from baseline.index_build_kernels.incremental import IncrementalBuilder
from baseline.index_build_kernels.winner import WinnerBuilder
from baseline.query_kernels.context import QueryIndexContext
from scann_indexing import compute_eta

METHODS = {"incremental": IncrementalBuilder, "winner": WinnerBuilder}
OPTIONS = dict(batch_size=16384, cluster_tile=2000, solve_batch=128, refresh_interval=20)


def cleanup():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def query_check(b, q, gt, ctx):
    rows = []
    os.environ["RABITQ_QUERY_BACKEND"] = "scan_v7_q32_prefetch"
    os.environ["RABITQ_QUERY_ROUTING"] = "histogram"
    i = b.integration
    for batch, budgets in [(1000, (77, 176, 512)), (10000, (79, 180, 512))]:
        rotated, prep = measure(torch, lambda: i.rotate_queries(
            i.prepare_queries_half_padded(q[:batch], b.dim), b.p))
        for c in budgets:
            (ids, _), times = measure(torch, lambda: i.full_pipeline_search(
                rotated, b.centers, b.codes, b.scales, b.norms, b.ids, b.assignments,
                top_c=c, target_k=10, num_clusters=2000, query_context=ctx if batch == 1000 else None))
            quality_result = quality(torch, ids, gt[:batch])
            assert quality_result["invalid_ids"] == quality_result["duplicate_ids"] == 0
            digest = hashlib.sha256(ids.cpu().contiguous().numpy().tobytes()).hexdigest()
            rows.append(dict(batch=batch, top_c=c, preprocess_s=prep, pipeline_s=times,
                             ids_sha256=digest, qps=batch/(statistics.mean(prep)+statistics.mean(times)),
                             **quality_result))
    return rows


def diagnose(x, method):
    from baseline.index_build_kernels.cached import CachedBuilder
    cls = CachedBuilder if method == "cached" else METHODS[method]
    torch.manual_seed(100)
    centers = x[torch.randperm(len(x))[:2000]]
    eta = compute_eta(x, .1)
    builder = cls(x, eta, update_mode=method, **OPTIONS)
    brute = Builder(x, eta, 16384, 2000)
    rows = []
    for it in range(1, 101):
        torch.cuda.synchronize()
        start = time.perf_counter()
        labels, losses = builder.assign(centers)
        torch.cuda.synchronize()
        row = dict(iteration=it, assignment_s=time.perf_counter()-start)
        if method == "winner":
            row.update(rescanned_rows=builder.rescanned_rows, changed_centers=builder.changed_count)
        if method == "cached":
            row.update(changed_centers=builder.recomputed_centers)
        if it in (1, 20, 40, 60, 80, 100):
            ref, values = brute.assign(centers)
            diff = ref != labels
            row.update(different_labels=int(diff.sum()), max_loss_error=float((losses-values).abs().max()))
            torch.testing.assert_close(losses, values, atol=3e-6, rtol=2e-5)
            if diff.any():
                row["examples"] = torch.stack((diff.nonzero().flatten()[:5],
                    labels[diff][:5], ref[diff][:5])).T.cpu().tolist()
            del ref, values, diff
        old = centers.clone()
        centers = builder.update(labels, centers)
        rows.append(row)
        if torch.norm(centers-old, p="fro") < 1e-5:
            break
    return rows


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["winner", "incremental", "cached"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as f:
        f.write("{}")
    x, q, gt, meta, _, _ = dataset("LAION")
    uuid = subprocess.check_output(["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
        "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
    settings = SimpleNamespace(seed=100, clusters=2000, kmeans_iters=100,
        index_backend="cuda_"+args.method, quantize_backend="fused", index_options=OPTIONS)
    out = dict(status="running", method=args.method, ground_truth=meta, gpu=uuid, builds=[])
    try:
        for rep in range(3):
            assert_exclusive(uuid)
            b = OursBackend(x, settings)
            cleanup()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            b.build()
            b.sync()
            build_s = time.perf_counter()-start
            start = time.perf_counter()
            ctx = QueryIndexContext(b.assignments, b.ids, 2000)
            b.sync()
            context_s = time.perf_counter()-start
            out["builds"].append(dict(seconds=build_s, context_s=context_s,
                ready_s=build_s+context_s, peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(), details=b.detail))
            print(args.method, rep+1, out["builds"][-1]["ready_s"], flush=True)
            write_json(args.output, out)
            if rep == 2:
                out["queries"] = query_check(b, torch.from_numpy(q).cuda(), torch.from_numpy(gt).cuda(), ctx)
                write_json(args.output, out)
            del ctx, b
            cleanup()
            assert_exclusive(uuid)
        out["diagnostic"] = diagnose(torch.from_numpy(x).cuda(), args.method)
        assert_exclusive(uuid)
        out["status"] = "complete"
    except BaseException as exc:
        out.update(status="failed", error=repr(exc))
        raise
    finally:
        write_json(args.output, out)


if __name__ == "__main__":
    main()
