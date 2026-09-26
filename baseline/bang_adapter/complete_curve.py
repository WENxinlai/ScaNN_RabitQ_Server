"""Measure one fixed T2I BANG index with complete parent capacity.

The resident allocation uses max(L+120, 2L), so low, middle, and high search
budgets can be scanned on the same graph/PQ index without capacity failures.
The output is separate from the formal and 2L follow-up directories.
"""
import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from setup import ROOT, CACHE, MKL
from resident import Bang, compile_resident
from check import convert_graph, write_bin
sys.path.insert(0, str(ROOT / "baseline"))
from benchmark_anns_confirmed import measure, recall
from rerun_capacity import dataset
from benchmark import LENGTHS

OUT = ROOT / "V100" / "anns_bang_complete"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("T2I",), default="T2I")
    ap.add_argument("--work-root", type=Path, default=Path("/dev/shm/bang_complete"))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    args.work_root.mkdir(parents=True, exist_ok=True)
    x, q, gt, meta = dataset(args.dataset)
    n, dim = x.shape
    work = args.work_root / args.dataset
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    write_bin(work / "base.bin", x)
    prefix = work / "index"
    graph = work / "graph.bin"
    command = [str(CACHE / "diskann_build/tests/build_disk_index"), "float", "l2",
               str(work / "base.bin"), str(prefix), "64", "200",
               str(n * 100.5 / 1024**3), "8", "16", "0"]
    env = dict(os.environ, OMP_NUM_THREADS="16", MKL_NUM_THREADS="16",
               LD_LIBRARY_PATH=str(MKL / "lib") + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
    log = OUT / f"{args.dataset}_build.log"
    start = time.perf_counter()
    with log.open("w") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                       env=env, check=True)
    after_native = time.perf_counter()
    metadata = convert_graph(str(prefix) + "_disk.index", graph, x)
    after_conversion = time.perf_counter()
    libs = {length: compile_resident(dim, 100, length) for length in LENGTHS}
    index = Bang(graph, prefix, q, metadata["medoid"], 512,
                 library=libs[512], defer_query=True)
    index.sync()
    after_prepare = time.perf_counter()
    index.close()

    measurements = []
    failures = []
    for batch in (1000, 10000):
        for length in LENGTHS:
            idx = None
            try:
                idx = Bang(graph, prefix, q[:batch], metadata["medoid"], length,
                           library=libs[length])
                _, groups = measure(idx.search, idx.sync)
                ids = idx.download()
                result = recall(ids, gt[:batch], n)
                if not result["valid"]:
                    raise RuntimeError(f"Invalid output {result}")
                row = dict(batch_size=batch, params=dict(L=length),
                           pipeline_group_seconds=groups,
                           qps=batch / statistics.mean(groups), **result)
                measurements.append(row)
                print(args.dataset, batch, length, result["recall_at_10"],
                      row["qps"], flush=True)
            except RuntimeError as exc:
                failures.append(dict(batch_size=batch, L=length, error=str(exc)))
                print(args.dataset, batch, length, "FAILED", exc, flush=True)
            finally:
                if idx is not None:
                    idx.close()

    report = dict(
        status="complete",
        algorithm="BANG-InMemory",
        dataset=args.dataset,
        capacity="max(L+120,2L)",
        base_shape=list(x.shape), query_shape=list(q.shape),
        base_sha256=meta["base_sha256"], query_sha256=meta["query_sha256"],
        ground_truth=meta,
        build=dict(seconds=after_prepare - start,
                   native_cpu_io_s=after_native - start,
                   conversion_s=after_conversion - after_native,
                   gpu_prepare_s=after_prepare - after_conversion,
                   graph_sha256=sha(graph), pq_sha256=sha(str(prefix) + "_pq_compressed.bin"),
                   pivots_sha256=sha(str(prefix) + "_pq_pivots.bin"), command=command),
        query=dict(batches=[1000, 10000], lengths=LENGTHS,
                   warmup=2, groups=3, repeats_per_group=3),
        measurements=measurements, failures=failures,
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in [
            Path(__file__), Path(__file__).with_name("resident.py"),
            Path(__file__).with_name("resident.cu"),
        ]},
    )
    (OUT / f"{args.dataset}.json").write_text(json.dumps(report, indent=2) + "\n")
    (OUT / "REPORT.md").write_text(
        "# BANG T2I 完整曲线\n\n"
        "固定同一份 fresh graph/PQ index，使用 `max(L+120, 2L)` parent capacity，"
        "扫描全部低、中、高 L；完整原始点见 `T2I.json`。\n"
    )
    shutil.rmtree(work)
    print("wrote", OUT / f"{args.dataset}.json")

if __name__ == "__main__":
    main()
