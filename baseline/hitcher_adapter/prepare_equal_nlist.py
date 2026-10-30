"""Prepare 1M normalized cosine datasets for the equal-nlist Hitcher comparison."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT / "baseline"))
from benchmark_index_build import dataset
from hitcher_adapter.common import fbin, sha, write


def link_or_write(dst: Path, source: Path | None, writer):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if source is not None:
        dst.symlink_to(source.resolve())
    else:
        writer(dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["T2I", "LAION", "SIFT"], required=True)
    ap.add_argument("--cache", type=Path, default=ROOT / ".cache/hitcher_equal_nlist_20261030")
    a = ap.parse_args()
    cache = (a.cache / a.dataset).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    x, q, gt, meta, history, history_path = dataset(a.dataset)
    assert x.shape[0] == 1_000_000 and q.shape[0] >= 10_000
    assert gt.shape[0] >= 10_000 and gt.shape[1] == 10
    assert int(np.max(gt[:10_000])) < len(x)
    t0 = time.perf_counter()

    # Reuse the already verified T2I fbin conversion; for the new datasets
    # materialize one contiguous fbin copy needed by Hitcher's persistent index.
    old_t2i = ROOT / ".cache/hitcher_1m/T2I"
    for name, arr, old_name in [
        ("base.fbin", x, "base.fbin"),
        ("query_1000.fbin", q[:1_000], "query_1000.fbin"),
        ("query_10000.fbin", q[:10_000], "query_10000.fbin"),
    ]:
        candidate = old_t2i / old_name if a.dataset == "T2I" else None
        if candidate is not None and candidate.is_file():
            # Confirm the reused binary data match the currently loaded dataset.
            with candidate.open("rb") as f:
                shape = np.fromfile(f, dtype=np.int32, count=2)
            assert tuple(shape.tolist()) == arr.shape, f"shape mismatch: {candidate}"
            raw = np.memmap(candidate, dtype=np.float32, mode="r", offset=8, shape=arr.shape)
            assert hashlib.sha256(np.ascontiguousarray(raw).view(np.uint8)).hexdigest() == hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest(), f"data mismatch: {candidate}"
            link_or_write(cache / name, candidate, lambda p: fbin(p, arr))
        else:
            fbin(cache / name, arr)

    gt_path = old_t2i / "gt.npy" if a.dataset == "T2I" else None
    if gt_path is not None and gt_path.is_file():
        old_gt = np.load(gt_path, mmap_mode="r")
        assert np.array_equal(old_gt[:10_000], gt[:10_000])
        link_or_write(cache / "gt.npy", gt_path, lambda p: np.save(p, gt[:10_000]))
    else:
        np.save(cache / "gt.npy", gt[:10_000])

    train_path = old_t2i / "train_ids.i64" if a.dataset == "T2I" else None
    expected_train = np.sort(np.random.RandomState(100).choice(len(x), 100_000, replace=False)).astype("int64")
    if train_path is not None and train_path.is_file():
        old_train = np.fromfile(train_path, dtype="int64")
        assert np.array_equal(old_train, expected_train)
        link_or_write(cache / "train_ids.i64", train_path, lambda p: expected_train.tofile(p))
    else:
        expected_train.tofile(cache / "train_ids.i64")

    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)}
             for p in sorted(cache.iterdir()) if p.is_file()}
    record = dict(
        status="prepared", dataset=a.dataset, n_base=len(x), dim=int(x.shape[1]),
        n_query=10_000, nlist=2_000, metric="cosine via normalized FP32 L2 ranking",
        normalization="benchmark_index_build.dataset() and exact cosine-GT source",
        ground_truth=meta, ours_history=str(history_path),
        ours_history_sha256=sha(history_path), cache=str(cache), files=files,
        host_prepare_s=time.perf_counter()-t0,
    )
    write(cache / "DATA.json", record)
    print(json.dumps({"dataset": a.dataset, "cache": str(cache), "files": files,
                      "host_prepare_s": record["host_prepare_s"]}, indent=2))


if __name__ == "__main__":
    main()
