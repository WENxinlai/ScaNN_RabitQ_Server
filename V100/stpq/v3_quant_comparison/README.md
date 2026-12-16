# STPQ v3 comparison: current status

QPS plotting completed. Fresh quantization timing / memory / error benchmark
awaits the two protocol confirmations requested in this conversation; no GPU
benchmark has started in this directory.

- QPS_RECALL.png: LAION10K, Cohere10K, GIST1K; Ours v3 versus cuVS individual.
- The original P1-A and P1-B figure paths now also have connecting lines.
- archived_figures/: original scatter-only figures, preserved byte-for-byte.
- QPS_PARETO_POINTS.csv / PLOT_AUDIT.json: all source hashes and exact Pareto sets.
- Reproduce plots: python baseline/stpq/v3_quant_comparison/plots.py.

Curve data remain the existing P1-A/P1-B measurements; native baseline curves
use archived raw medians. They are not the later P2-A interleaved main points.
This figure does not imply the missing fresh v3 quantization timing is complete.
