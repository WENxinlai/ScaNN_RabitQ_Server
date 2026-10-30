"""Make the host-to-host Ours/Hitcher comparison and exact measured-point table."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, required=True)
    a = ap.parse_args()
    root = a.results.resolve()
    datasets = ["T2I", "LAION", "SIFT"]
    all_rows = []
    fig, axes = plt.subplots(3, 2, figsize=(13, 14), sharex=False)
    colors = {"Ours": "#1f77b4", "Hitcher": "#d95f02"}
    markers = {"Ours": "o", "Hitcher": "s"}
    for i, dataset in enumerate(datasets):
        ours_path = root / dataset / "OURS.json"
        hitcher_candidates = sorted((root / dataset).glob("Hitcher*/HITCHER.json"))
        hitcher_complete = [p for p in hitcher_candidates
                            if json.loads(p.read_text()).get("status") == "complete"]
        hitcher_path = hitcher_complete[-1] if hitcher_complete else (root / dataset / "Hitcher" / "HITCHER.json")
        ours = json.loads(ours_path.read_text())
        hitcher = json.loads(hitcher_path.read_text())
        assert ours["status"] == "complete" and hitcher["status"] == "complete"
        for col, batch in enumerate([1000, 10000]):
            ax = axes[i, col]
            for method, records in [("Ours", ours["measurements"]), ("Hitcher", hitcher["measurements"])]:
                selected = [r for r in records if r["batch_size"] == batch]
                assert selected
                curve = []
                for r in selected:
                    recall, qps = float(r["recall_at_10"]), float(r["qps"])
                    knob = int(r["top_c"] if method == "Ours" else r["nprobe"])
                    if method == "Ours":
                        valid = all(t.get("valid", False) for t in r["trials"] if t.get("rep", 0) >= 0)
                        invalid_ids = sum(int(t.get("invalid_ids", 0)) for t in r["trials"] if t.get("rep", 0) >= 0)
                        duplicate_ids = sum(int(t.get("duplicate_ids", 0)) for t in r["trials"] if t.get("rep", 0) >= 0)
                    else:
                        valid = all(t.get("valid", False) for t in r["trials"])
                        invalid_ids = sum(int(t.get("invalid_ids", 0)) for t in r["trials"])
                        duplicate_ids = sum(int(t.get("duplicate_ids", 0)) for t in r["trials"])
                    point = dict(dataset=dataset, batch_size=batch, method=method,
                                 knob_name="top_c" if method == "Ours" else "nprobe",
                                 knob=knob, recall_at_10=recall, qps=qps,
                                 median_seconds=batch/qps, valid=valid,
                                 invalid_ids=invalid_ids, duplicate_ids=duplicate_ids)
                    all_rows.append(point)
                    if valid:
                        curve.append((recall, qps, knob))
                curve.sort(key=lambda row: row[0])
                ax.plot([z[0] for z in curve], [z[1] for z in curve],
                        color=colors[method], marker=markers[method], markersize=3.2,
                        linewidth=1.5, label=method)
            ax.set_title(f"{dataset} 1M, batch={batch}")
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(
                lambda value, _: f"{value / 1000:g}K" if value >= 1000 else f"{value:g}"))
            ax.grid(True, which="both", alpha=0.22)
            if col == 0:
                ax.set_ylabel("QPS")
            ax.set_xlabel("recall@10")
            ax.tick_params(axis="x", labelbottom=True)
            ax.legend(loc="best", frameon=True)
            ax.set_xlim(0.85, 1.0)
            ax.set_xticks(np.round(np.arange(0.86, 1.001, 0.02), 2))
    fig.suptitle("Ours vs Hitcher, host-to-host search, nlist=2000, 3-trial median\n"
                 "Recall@10 view: 0.85–1.00; LAION Hitcher nprobe=1 invalid/duplicate IDs are kept in CSV, omitted from curves",
                 y=0.998, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.966))
    png = root / "QPS_RECALL_OURS_HITCHER_EQUAL_NLIST.png"
    fig.savefig(png, dpi=220)
    plt.close(fig)

    rows_path = root / "ALL_POINTS.csv"
    with rows_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "batch_size", "method", "knob_name", "knob",
                                               "recall_at_10", "qps", "median_seconds", "valid",
                                               "invalid_ids", "duplicate_ids"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)

    targets = [0.85, 0.90, 0.95, 0.98, 0.99]
    summary = {}
    for dataset in datasets:
        for batch in [1000, 10000]:
            summary[f"{dataset}_b{batch}"] = {}
            for method in ["Ours", "Hitcher"]:
                points = [r for r in all_rows if r["dataset"] == dataset and
                          r["batch_size"] == batch and r["method"] == method and r["valid"]]
                summary[f"{dataset}_b{batch}"][method] = {}
                for target in targets:
                    eligible = [r for r in points if r["recall_at_10"] >= target]
                    summary[f"{dataset}_b{batch}"][method][f"recall_ge_{target:.2f}"] = (
                        max(eligible, key=lambda r: r["qps"]) if eligible else None)
    (root / "RECALL_TARGETS.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"png": str(png), "all_points": str(rows_path),
                      "n_points": len(all_rows), "thresholds": str(root / "RECALL_TARGETS.json")}, indent=2))


if __name__ == "__main__":
    main()
