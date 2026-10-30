"""Run the approved equal-nlist-2000 host-to-host Hitcher QPS/Recall grid."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from baseline.hitcher_adapter.common import ROOT, ini, read_fbin, sha, write, quality, timing, source_hashes

BIN = ROOT / ".cache/similarity_join_20261029/check_build/hitcher_formal3"
NPROBES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1536, 2000]


def gpu_processes(uuid):
    text = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
        "--format=csv,noheader,nounits"], text=True)
    out = []
    for line in text.splitlines():
        s = [v.strip() for v in line.split(",")]
        if s and s[0] == uuid:
            out.append(dict(pid=int(s[1]), memory_mib=int(s[2]) if s[2].isdigit() else None))
    return out


def digest_source(paths):
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["T2I", "LAION", "SIFT"], required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--cache", type=Path, default=ROOT / ".cache/hitcher_equal_nlist_20261030")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--attempt", default="formal_001")
    a = ap.parse_args()
    cache = (a.cache / a.dataset).resolve()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / "HITCHER.json"
    if status_path.exists():
        raise FileExistsError(f"Refusing to overwrite {status_path}")
    meta = json.loads((cache / "DATA.json").read_text())
    for name, item in meta["files"].items():
        assert sha(cache / name) == item["sha256"], f"Prepared data changed: {name}"
    base = cache / "base.fbin"
    q = read_fbin(cache / "query_10000.fbin")
    x = read_fbin(base)
    gt = np.load(cache / "gt.npy", mmap_mode="r")
    assert x.shape == (1_000_000, meta["dim"]) and q.shape == (10_000, meta["dim"])
    assert gt.shape == (10_000, 10)

    physical = a.gpu
    uuid = subprocess.check_output([
        "nvidia-smi", "-i", physical, "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
    assert not gpu_processes(uuid), f"Selected V100 is occupied: {gpu_processes(uuid)}"
    cpus = sorted(os.sched_getaffinity(0))[:24]
    assert len(cpus) == 24
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=physical,
               LD_LIBRARY_PATH=str(ROOT / ".conda/envs/TCR/lib") + ":" + os.environ.get("LD_LIBRARY_PATH", ""),
               OMP_NUM_THREADS="24", OPENBLAS_NUM_THREADS="24", MKL_NUM_THREADS="24",
               PATH=str(ROOT / ".conda/envs/TCR/bin") + ":" + os.environ.get("PATH", ""),
               CUDA_HOME=str(ROOT / ".conda/envs/TCR"), TORCH_CUDA_ARCH_LIST="7.0", MAX_JOBS="4")

    prefix = cache / "hitcher_n2000"
    manifest_path = cache / "hitcher_n2000_manifest.json"
    source_paths = [ROOT / "baseline/hitcher_adapter/formal_driver.cpp",
                    ROOT / "baseline/hitcher_adapter/CMakeLists.txt",
                    ROOT / "baseline/hitcher_adapter/suite_equal_nlist.py",
                    ROOT / "baseline/hitcher_adapter/result_completion.patch",
                    ROOT / ".cache/similarity_join_20261029/Hitcher/build_v100/faiss/libfaiss.so",
                    BIN]
    sources = digest_source(source_paths)
    record = dict(status="starting", method="Hitcher", dataset=a.dataset, n_base=1_000_000,
                  dim=meta["dim"], nlist=2_000, train_rows=100_000, train_seed=100,
                  train_iterations=20, nprobes=NPROBES, metric="cosine via normalized FP32 L2 ranking",
                  physical_gpu=physical, gpu_uuid=uuid, cpu_affinity=cpus,
                  cpu_threads=dict(openmp=24, Hitcher_workers=16), source_sha256=sources,
                  data_source=str((cache / "DATA.json").relative_to(ROOT)),
                  timing=dict(boundary="host query submission to host complete top-10 IDs and scores",
                              warmups=2, formal_trials=3, statistic="median",
                              includes=["query scheduling", "CPU/GPU coordination", "H2D and candidate processing",
                                        "local top-k", "final merge and host result arrays", "synchronization"],
                              excludes=["file IO", "normalization", "index build", "GT validation", "result file writes"]),
                  measurements=[])
    write(status_path, record)

    def running_process(tag, cmd, timeout_s=7200):
        logfile = out / f"{tag}.log"
        monitorfile = out / f"{tag}.gpu.jsonl"
        assert not logfile.exists() and not monitorfile.exists()
        start = time.monotonic()
        peak_gpu = 0
        peak_rss = 0
        interference = []
        with logfile.open("x") as lf, monitorfile.open("x") as mf:
            proc = subprocess.Popen(["taskset", "-c", ",".join(map(str, cpus)), *map(str, cmd)],
                                    env=env, stdout=lf, stderr=subprocess.STDOUT)
            while proc.poll() is None:
                sample = {"elapsed_s": time.monotonic()-start, "pid": proc.pid}
                try:
                    for line in Path(f"/proc/{proc.pid}/status").read_text().splitlines():
                        if line.startswith(("VmRSS:", "VmHWM:")):
                            sample[line.split(":")[0]+"_bytes"] = int(line.split()[1]) * 1024
                except FileNotFoundError:
                    pass
                processes = gpu_processes(uuid)
                sample["gpu_processes"] = processes
                others = [p for p in processes if p["pid"] != proc.pid]
                if others:
                    interference.extend(others)
                mymem = [p["memory_mib"] for p in processes if p["pid"] == proc.pid and p["memory_mib"] is not None]
                peak_gpu = max([peak_gpu, *mymem])
                peak_rss = max(peak_rss, sample.get("VmRSS_bytes", 0))
                mf.write(json.dumps(sample) + "\n")
                mf.flush()
                if time.monotonic()-start > timeout_s:
                    proc.terminate()
                    proc.wait(timeout=30)
                    raise TimeoutError(f"Timed out: {tag}")
                time.sleep(1)
            code = proc.wait()
        run = dict(tag=tag, exit_code=code, wall_seconds=time.monotonic()-start,
                   cpu_rss_sample_peak_bytes=peak_rss, gpu_process_sample_peak_mib=peak_gpu,
                   interference=bool(interference), interfering_process_samples=interference,
                   log=str(logfile.relative_to(ROOT)), monitor=str(monitorfile.relative_to(ROOT)))
        record.setdefault("runs", []).append(run)
        write(status_path, record)
        assert code == 0, f"{tag} failed; inspect {logfile}"
        assert not interference, f"GPU competition detected during {tag}; retain but exclude this configuration"
        return run

    try:
        # Three fresh CPU IVF-Flat builds. Reuse a completed, hash-verified
        # three-build manifest when resuming a query-only failure.
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            assert manifest["base_sha256"] == sha(base)
            assert manifest["train_ids_sha256"] == sha(cache / "train_ids.i64")
            assert len(manifest["builds"]) == 3
            for path, value in manifest["index_files"].items():
                assert sha(path) == value
            record["index_reused"] = True
        else:
            build_trials = []
            for rep in range(3):
                run = running_process(f"hitcher_build_rep{rep}", [BIN, "prepare", base, prefix, 2_000,
                                              cache / "train_ids.i64", 24], timeout_s=3600)
                build_json = json.loads(Path(str(prefix) + ".build.json").read_text())
                build_trials.append(dict(rep=rep, **build_json, run=run))
            manifest = dict(base_sha256=sha(base), train_ids_sha256=sha(cache / "train_ids.i64"),
                            builds=build_trials,
                            median_total_prepare_s=float(np.median([z["total_prepare_s"] for z in build_trials])),
                            index_files={str(prefix)+s: sha(str(prefix)+s) for s in [".index", ".id", ".vec"]})
            write(manifest_path, manifest)
            record["index_reused"] = False
        record["index_build"] = manifest
        write(status_path, record)

        raw = cache / "hitcher_outputs" / a.attempt
        raw.mkdir(parents=True, exist_ok=False)
        for batch in [1_000, 10_000]:
            for probe in NPROBES:
                tag = f"b{batch}_p{probe}"
                cfg = out / f"{tag}.ini"
                ini(cfg, prefix, cache / f"query_{batch}.fbin", batch, probe)
                output = raw / tag
                assert not Path(str(output)+".timings.jsonl").exists()
                run = running_process(tag, [BIN, "query", cfg, output])
                timings = [json.loads(line) for line in Path(str(output)+".timings.jsonl").read_text().splitlines()]
                assert len(timings) == 6 and timings[0]["kind"] == "load"
                formal = [row for row in timings[1:] if row["rep"] >= 0]
                assert [r["rep"] for r in formal] == [0, 1, 2]
                trials = []
                for trial in formal:
                    stem = str(output) + f"_{trial['rep']}"
                    ids = np.fromfile(stem + ".ids", dtype="int64").reshape(batch, 10)
                    scores = np.fromfile(stem + ".scores", dtype="float32").reshape(batch, 10)
                    qpart = q[:batch]
                    result_quality = quality(ids, gt[:batch], len(x))
                    assert np.isfinite(scores).all()
                    max_err = 0.0
                    valid_mask = (ids >= 0) & (ids < len(x))
                    rows, cols = np.nonzero(valid_mask)
                    for start in range(0, len(rows), 65_536):
                        rr, cc = rows[start:start+65_536], cols[start:start+65_536]
                        selected = np.asarray(x[ids[rr, cc]], dtype=np.float64)
                        delta = selected - qpart[rr].astype(np.float64)
                        dist = np.einsum("nd,nd->n", delta, delta)
                        max_err = max(max_err, float(np.max(np.abs(dist - scores[rr, cc]))))
                    assert max_err < 3e-5, f"Hitcher score mismatch: {max_err}"
                    trials.append(dict(rep=trial["rep"], seconds=trial["seconds"], **result_quality,
                                       max_score_abs_error=max_err,
                                       ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                                       scores_sha256=hashlib.sha256(scores.tobytes()).hexdigest(),
                                       ids_path=str(Path(stem+".ids").relative_to(ROOT)),
                                       scores_path=str(Path(stem+".scores").relative_to(ROOT))))
                stats = timing([r["seconds"] for r in trials])
                row = dict(batch_size=batch, nprobe=probe, query_load=timings[0],
                           timings=stats, qps=batch/stats["median_s"],
                           recall_at_10=float(np.mean([r["recall_at_10"] for r in trials])),
                           trials=trials, run=run, config_sha256=sha(cfg))
                record["measurements"].append(row)
                write(status_path, record)
                print("HITCHER", a.dataset, batch, probe, round(row["qps"]),
                      f"recall={row['recall_at_10']:.5f}", flush=True)
        record["status"] = "complete"
    except BaseException as exc:
        record.update(status="failed", error=repr(exc))
        write(status_path, record)
        raise
    finally:
        record["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        write(status_path, record)


if __name__ == "__main__":
    main()
