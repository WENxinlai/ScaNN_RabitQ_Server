"""Draw the five-method GPU ANNS summary from completed formal result files.

Only measured Pareto-frontier points are shown.  BANG uses the formal SIFT run, the complete T2I scan, and the persisted PQ256 LAION scan.  The two BANG runs remain
separate JSON records; capacity results are not mixed into formal build means.
"""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "V100" / "anns_five_method_summary"
DATASETS = ("SIFT", "T2I", "LAION")
BATCHES = (1000, 10000)
METHODS = ("Ours", "CAGRA", "GGNN", "GANNS", "BANG")
COLORS = {
    "Ours": "tab:blue",
    "CAGRA": "tab:orange",
    "GGNN": "tab:green",
    "GANNS": "tab:red",
    "BANG": "tab:purple",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def source_path(dataset: str, method: str) -> Path:
    if method == "Ours":
        return ROOT / "V100" / "index_build_optimization" / "20260922" / f"{dataset}.json"
    if method == "GANNS":
        # Use the approved expanded-search measurements for T2I/LAION;
        # SIFT keeps the earlier formal run because it was not part of this
        # two-stage re-evaluation.
        if dataset in ("T2I", "LAION"):
            return ROOT / "V100" / "anns_ganns_expanded" / f"{dataset}.json"
        return ROOT / "V100" / "anns_ganns" / f"{dataset}.json"
    if method == "BANG":
        if dataset == "SIFT":
            return ROOT / "V100" / "anns_bang_complete" / "SIFT_pq100_Lbuild200_R64" / "SIFT_COMPLETE.json"
        if dataset == "T2I":
            # A single persisted graph scanned with max(L+120,2L), with the complete batch=1000/10000 capacity-floor scans merged.
            return ROOT / "V100" / "anns_bang_complete" / "T2I.json"
        if dataset == "LAION":
            return ROOT / "V100" / "anns_bang_high_quality" / "LAION_pq256_Lbuild200_R64" / "RESULT.json"
        return ROOT / "V100" / "anns_bang" / f"{dataset}.json"
    if dataset == "LAION":
        return ROOT / "V100" / "anns_confirmed" / "LAION" / "run_20260914_recovery" / f"{method.lower()}.json"
    return ROOT / "V100" / "anns_confirmed" / dataset / f"{method.lower()}_repeat.json"


def measurements(data: dict, method: str) -> list[dict]:
    if method == "Ours":
        return data["methods"]["cuda_cached_fused"]["measurements"]
    return data["measurements"]


def pareto_frontier(rows: list[dict]) -> list[dict]:
    """Return all measured points not dominated by a higher-recall point."""
    valid = [r for r in rows if r.get("valid", True) and r.get("qps", 0) > 0]
    # Walk from high recall to low recall and keep a point when it improves QPS.
    frontier = []
    best_qps = -1.0
    for row in sorted(valid, key=lambda r: (r["recall_at_10"], r["qps"]), reverse=True):
        if row["qps"] > best_qps:
            frontier.append(row)
            best_qps = row["qps"]
    return list(reversed(frontier))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {}
    sources = {}
    for dataset in DATASETS:
        runs[dataset] = {}
        sources[dataset] = {}
        for method in METHODS:
            path = source_path(dataset, method)
            data = json.loads(path.read_text())
            rows = measurements(data, method)
            assert rows, (dataset, method)
            runs[dataset][method] = rows
            sources[dataset][method] = {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256(path),
                "points": len(rows),
            }

    # Dataset-specific limits keep the T2I 0.86--0.90 and LAION low-recall
    # regions visible while retaining the common high-recall region.
    xlimits = {"SIFT": (0.85, 1.0), "T2I": (0.85, 1.0), "LAION": (0.85, 1.0)}
    fig, axes = plt.subplots(3, 2, figsize=(15, 13), squeeze=False)
    validation = {"status": "passed", "datasets": {}, "methods": list(METHODS)}
    for i, dataset in enumerate(DATASETS):
        validation["datasets"][dataset] = {}
        for j, batch in enumerate(BATCHES):
            ax = axes[i][j]
            validation["datasets"][dataset][str(batch)] = {}
            ymax = 0.0
            for method in METHODS:
                rows = pareto_frontier(
                    [r for r in runs[dataset][method] if r.get("batch_size") == batch]
                )
                assert rows, (dataset, batch, method)
                xs = [r["recall_at_10"] for r in rows]
                ys = [r["qps"] / 1000.0 for r in rows]
                ymax = max(ymax, max(y for x, y in zip(xs, ys) if x >= xlimits[dataset][0]))
                ax.plot(
                    xs,
                    ys,
                    "-o",
                    color=COLORS[method],
                    label=method,
                    markersize=3,
                    linewidth=1.5,
                )
                validation["datasets"][dataset][str(batch)][method] = {
                    "frontier_points": len(rows),
                    "min_recall": min(xs),
                    "max_recall": max(xs),
                    "max_qps": max(r["qps"] for r in rows),
                }
            ax.set(
                title=f"{dataset} 1M, batch={batch}",
                xlabel="recall@10",
                ylabel="QPS",
                xlim=xlimits[dataset],
                ylim=(0, ymax * 1.10),
            )
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}k"))
            ax.grid(alpha=0.25)
            ax.legend(loc="best", fontsize=9)

    fig.suptitle(
        "GPU ANNS similarity-join summary: Ours, CAGRA, GGNN, GANNS, BANG",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "QPS_RECALL_5METHODS.png", dpi=180)
    plt.close(fig)
    (OUT / "SOURCES.json").write_text(json.dumps(sources, indent=2) + "\n")
    (OUT / "VALIDATION.json").write_text(json.dumps(validation, indent=2) + "\n")
    report = [
        "# 五方法 QPS–Recall 汇总",
        "",
        "图 `QPS_RECALL_5METHODS.png` 汇总 Ours、CAGRA、GGNN、GANNS 和 BANG 的 1M 查询结果。T2I/LAION 的 GANNS 使用本轮扩大搜索预算后的实测结果，SIFT 保留原正式结果。",
        "每个子图按 batch=1000/10000 展示；横轴为 `recall@10`，纵轴为 QPS，刻度统一为 k。",
        "图中只保留各方法已测点的 Pareto 前沿，不补画 faint raw points，也不把失败点当作零 QPS。",
        "",
        "BANG 的 SIFT 曲线使用 `/home/lwx/V100/anns_bang_complete/SIFT_pq100_Lbuild200_R64/SIFT_COMPLETE.json` 的单索引完整扫描，T2I 使用 `/home/lwx/V100/anns_bang_complete/` 单索引完整扫描，LAION 使用 `/home/lwx/V100/anns_bang_high_quality/LAION_pq256_Lbuild200_R64/RESULT.json` 的 PQ256 单索引完整扫描。",
        "各轮原始测量均保留为 JSON；BANG 的不同 PQ 配置和 fresh build 不混合为同一条曲线。",
        "完整来源路径、SHA256 和每个子图的可见点数见 `SOURCES.json` 与 `VALIDATION.json`。",
    ]
    (OUT / "REPORT.md").write_text("\n".join(report) + "\n")
    print(OUT / "QPS_RECALL_5METHODS.png")


if __name__ == "__main__":
    main()
