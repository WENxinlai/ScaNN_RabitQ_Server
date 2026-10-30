"""Formal host-to-host Ours curve using each dataset's accepted search path."""
import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "baseline"))
from benchmark_index_build import dataset, state
from benchmark_similarity_join import OursBackend
from hitcher_adapter.common import sha, write, quality, timing
from baseline.query_kernels.context import QueryIndexContext
from baseline.similarity_join_analysis.stages import query_config
from baseline.query_kernels import routing, layout, prefetch, prefetch128, twowarp
from profile_query_pipeline import fingerprint_tensor

ACCEPTED = {
    "T2I": {1000: ("scan_v6_q32_alias", False), 10000: ("scan_v6_q32_alias", False)},
    "LAION": {1000: ("scan_v7_q32_prefetch", True), 10000: ("scan_v7_q32_prefetch", False)},
    "SIFT": {1000: ("scan_v9_q32_t64", True), 10000: ("scan_v8_q64_prefetch", True)},
}


def gpu_processes(uuid):
    text = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
        "--format=csv,noheader,nounits"], text=True)
    found = []
    for line in text.splitlines():
        values = [v.strip() for v in line.split(",")]
        if values and values[0] == uuid:
            found.append(dict(pid=int(values[1]), memory_mib=int(values[2]) if values[2].isdigit() else None))
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["T2I", "LAION", "SIFT"], required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--cache", type=Path, default=ROOT / ".cache/hitcher_equal_nlist_20261030")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    a.cache = (a.cache / a.dataset).resolve()
    a.output = a.output.resolve()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.output.exists():
        raise FileExistsError(f"Refusing to overwrite {a.output}")
    data_meta = json.loads((a.cache / "DATA.json").read_text())
    for name, row in data_meta["files"].items():
        assert sha(a.cache / name) == row["sha256"], f"Prepared input changed: {name}"
    x, q, gt, cosine_meta, _, history_source = dataset(a.dataset)
    build_cfg_path = ROOT / f"V100/index_build_optimization/20260922/{a.dataset}.json"
    query_cfg_path = ROOT / f"V100/query_optimization/20261011_routing_transfer/{a.dataset}.json"
    build_cfg = json.loads(build_cfg_path.read_text())["methods"]["cuda_cached_fused"]
    query_histories = {query_cfg_path: json.loads(query_cfg_path.read_text())}
    if a.dataset == "SIFT":
        sift_small_path = ROOT / "V100/query_optimization/20261011_sift_routing/SIFT.json"
        query_histories[sift_small_path] = json.loads(sift_small_path.read_text())
    for history in query_histories.values():
        assert history["same_index_as_p0"]
    history_rows = [r for history in query_histories.values() for r in history["full"]]
    gpu_uuid = subprocess.check_output(
        ["nvidia-smi", "-i", a.gpu, "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
    assert not gpu_processes(gpu_uuid), f"Selected GPU has running compute processes: {gpu_processes(gpu_uuid)}"

    def digest_array(v):
        return hashlib.sha256(np.ascontiguousarray(v).view(np.uint8)).hexdigest()

    assert digest_array(x) == cosine_meta["base_sha256"]
    assert digest_array(q[:10000]) == cosine_meta["query_sha256"]
    assert np.array_equal(gt[:10000], np.load(a.cache / "gt.npy", mmap_mode="r")[:10000])
    backend_args = SimpleNamespace(
        seed=100, clusters=2000, kmeans_iters=100, index_backend="cuda_cached",
        quantize_backend="fused", index_options=build_cfg["index_options"])

    start_init = time.perf_counter()
    b = OursBackend(np.asarray(x[:1]), backend_args)
    import torch as t
    t.set_grad_enabled(False)
    t.backends.cuda.matmul.allow_tf32 = False
    t.cuda.init()
    b.sync()
    import_s = time.perf_counter() - start_init

    # Compile all selected query/routing kernels before any official timing.
    selected_backends = sorted({v[0] for v in ACCEPTED[a.dataset].values()})
    jit_start = time.perf_counter()
    routing.extension()
    for variant in selected_backends:
        if variant.startswith("scan_v6_"):
            layout.extension()
        elif variant.startswith("scan_v7_"):
            prefetch.extension()
        elif variant.startswith("scan_v8_"):
            prefetch128.extension()
        elif variant.startswith("scan_v9_"):
            twowarp.extension()
        else:
            raise ValueError(variant)
    b.sync()
    query_jit_s = time.perf_counter() - jit_start
    write(a.output, dict(status="building", method="Ours", dataset=a.dataset,
                         n_base=1_000_000, nlist=2_000, physical_gpu=a.gpu,
                         gpu_uuid=gpu_uuid, query_jit_s=query_jit_s))

    # Three fresh preparations: include base H2D, complete index build, and
    # accepted static query metadata. Keep the final index for the full sweep.
    build_trials = []
    context = None
    fingerprints = None
    for build_rep in range(3):
        context = None
        for key in ["p", "centers", "codes", "scales", "norms", "ids", "assignments"]:
            if hasattr(b, key):
                delattr(b, key)
        if hasattr(b, "x"):
            del b.x
        gc.collect()
        t.cuda.empty_cache()
        build_start = time.perf_counter()
        b.x = t.from_numpy(np.asarray(x)).to("cuda")
        b.build()
        context_start = time.perf_counter()
        context = QueryIndexContext(b.assignments, b.ids, 2000) if any(
            use_context for _, use_context in ACCEPTED[a.dataset].values()) else None
        b.sync()
        context_s = time.perf_counter() - context_start
        elapsed_build = time.perf_counter() - build_start
        current_fingerprints = {k: fingerprint_tensor(v) for k, v in state(b).items()}
        if fingerprints is None:
            fingerprints = current_fingerprints
        else:
            assert current_fingerprints == fingerprints, "Fresh Ours builds differ from each other"
        build_trials.append(dict(rep=build_rep, seconds=elapsed_build,
                                 context_prepare_s=context_s, details=dict(b.detail),
                                 index_fingerprints=current_fingerprints))
        if build_rep < 2:
            context = None
            for key in ["p", "centers", "codes", "scales", "norms", "ids", "assignments", "x"]:
                if hasattr(b, key):
                    delattr(b, key)
            gc.collect()
            t.cuda.synchronize()
            t.cuda.empty_cache()
    index_prepare_s = float(np.median([z["seconds"] for z in build_trials]))
    context_prepare_s = float(np.median([z["context_prepare_s"] for z in build_trials]))
    p0 = json.loads((ROOT / f"V100/query_optimization/20261008/{a.dataset}.json").read_text())
    assert fingerprints == p0["index_fingerprints"], "Fresh Ours index does not match the accepted P0 index"
    assert b.centers.shape[0] == 2000

    # Pinned host input is prepared before timing and reported separately.
    host_query_start = time.perf_counter()
    hq = t.from_numpy(np.array(q[:10000], copy=True)).pin_memory()
    host_query_prepare_s = time.perf_counter() - host_query_start
    cache = a.cache
    raw_dir = cache / "ours_outputs"
    raw_dir.mkdir(parents=True, exist_ok=False)

    records = dict(
        status="running", method="Ours", dataset=a.dataset, n_base=len(x),
        dim=int(x.shape[1]), nlist=2000, metric="cosine", query_batches=[1000, 10000],
        k=10, top_c_source=[str(p.relative_to(ROOT)) for p in query_histories],
        accepted_search_config={str(k): {"backend": v[0], "routing": "histogram", "context": v[1]}
                                for k, v in ACCEPTED[a.dataset].items()},
        ground_truth=cosine_meta, data_manifest=str((cache / "DATA.json").relative_to(ROOT)),
        physical_gpu=a.gpu, gpu_uuid=gpu_uuid, gpu=t.cuda.get_device_name(0),
        versions={"torch": t.__version__, "cuda": t.version.cuda},
        timing=dict(boundary="host query submission to host complete int64 IDs and float32 scores",
                    warmups=2, formal_trials=3, statistic="median", includes=["H2D", "query preprocessing",
                    "coarse search", "task preparation", "scan and local top-10", "global top-10", "D2H", "synchronization"],
                    excludes=["file IO", "normalization", "GT", "JIT", "index build"]),
        preparation=dict(import_and_extension_init_s=import_s, query_jit_s=query_jit_s,
                         full_base_h2d_build_and_context_median_s=index_prepare_s,
                         fresh_builds=build_trials, context_prepare_median_s=context_prepare_s,
                         host_query_pinned_buffer_prepare_s=host_query_prepare_s,
                         build_details=b.detail, index_fingerprints=fingerprints, same_as_p0=True),
        build_config_source=str(build_cfg_path.relative_to(ROOT)),
        build_config_sha256=sha(build_cfg_path), history_source=str(history_source),
        data_sha256={"base": cosine_meta["base_sha256"], "query": cosine_meta["query_sha256"]},
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in [
            ROOT / "scann_indexing.py", ROOT / "gemini_quantize.py", ROOT / "integration_copy.py",
            ROOT / "baseline/benchmark_similarity_join.py", ROOT / "baseline/benchmark_index_build.py",
            ROOT / "baseline/hitcher_adapter/ours_equal_nlist.py",
            ROOT / "baseline/hitcher_adapter/prepare_equal_nlist.py",
            ROOT / "baseline/hitcher_adapter/common.py",
            *query_histories.keys(),
            ROOT / "baseline/query_kernels/README.md", ROOT / "baseline/query_kernels/optimized.py",
            ROOT / "baseline/query_kernels/context.py", ROOT / "baseline/query_kernels/routing.py",
            ROOT / "baseline/query_kernels/layout.py", ROOT / "baseline/query_kernels/prefetch.py",
            ROOT / "baseline/query_kernels/prefetch128.py", ROOT / "baseline/query_kernels/twowarp.py"]},
        measurements=[])
    write(a.output, records)

    try:
        for batch in [1000, 10000]:
            backend, use_context = ACCEPTED[a.dataset][batch]
            rowset = [r for r in history_rows if r["batch_size"] == batch]
            top_cs = sorted({int(r["top_c"]) for r in rowset})
            assert len(top_cs) == (44 if a.dataset == "LAION" else 25)
            active_context = context if use_context else None
            with query_config(backend, "histogram"):
                for top_c in top_cs:
                    trial_rows = []
                    digests = []
                    for rep in range(-2, 3):
                        started = time.perf_counter()
                        qdev = hq[:batch].to("cuda", non_blocking=True)
                        ids, scores = b.integration.full_pipeline_search_from_raw_queries(
                            qdev, b.dim, b.p, b.centers, b.codes, b.scales, b.norms, b.ids,
                            b.assignments, top_c, 10, 2000, active_context)
                        host_ids = ids.to(t.int64).cpu().numpy()
                        host_scores = scores.float().cpu().numpy()
                        b.sync()
                        elapsed = time.perf_counter() - started
                        check = quality(host_ids, gt[:batch], len(x))
                        assert check["valid"] and np.isfinite(host_scores).all()
                        id_sha = hashlib.sha256(host_ids.tobytes()).hexdigest()
                        score_sha = hashlib.sha256(host_scores.tobytes()).hexdigest()
                        digests.append((id_sha, score_sha))
                        saved = None
                        if rep >= 0:
                            saved = raw_dir / f"b{batch}_c{top_c}_r{rep}.npz"
                            np.savez_compressed(saved, ids=host_ids, scores=host_scores)
                        trial_rows.append(dict(rep=rep, seconds=elapsed, **check,
                                               ids_sha256=id_sha, scores_sha256=score_sha,
                                               raw_output=str(saved.relative_to(ROOT)) if saved else None,
                                               raw_output_sha256=sha(saved) if saved else None))
                    assert len(set(digests)) == 1, "Ours returned unstable IDs or scores across repeats"
                    stats = timing([r["seconds"] for r in trial_rows if r["rep"] >= 0])
                    row = dict(batch_size=batch, top_c=top_c, backend=backend,
                               routing="histogram", context=use_context,
                               trials=trial_rows, timing=stats, qps=batch/stats["median_s"],
                               recall_at_10=float(np.mean([r["recall_at_10"] for r in trial_rows if r["rep"] >= 0])))
                    records["measurements"].append(row)
                    other = [p for p in gpu_processes(gpu_uuid) if p["pid"] != os.getpid()]
                    assert not other, f"GPU became busy during Ours query: {other}"
                    write(a.output, records)
                    print("OURS", a.dataset, batch, top_c, round(row["qps"]),
                          f"recall={row['recall_at_10']:.5f}", flush=True)
        records["status"] = "complete"
    except BaseException as exc:
        records.update(status="failed", error=repr(exc))
        write(a.output, records)
        raise
    finally:
        records["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        write(a.output, records)
        del hq, b
        gc.collect()
        t.cuda.empty_cache()


if __name__ == "__main__":
    main()
