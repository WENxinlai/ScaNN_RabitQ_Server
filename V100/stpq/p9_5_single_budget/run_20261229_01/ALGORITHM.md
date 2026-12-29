# SMQ single-budget entry point

```text
given normalized base, workload, B_avg, frozen model and thresholds
    partition by sampled b3 and compute residual PCA
    G = ordered positive supported triples whose exact payload <= B_avg × D
    reject if G is empty or spectrum has zero energy
    sample 128 nonzero base IDs once and compute exact neighbors excluding self
    for (widths, max_C) in (3,256), (5,256), (all,256/512/1024/2000)
        shortlist near E2 crossing with distortion and byte tie rules
        skip repeated shortlists at the same max_C
        share prefix computations, obtain coverage and predicted rerank loss
        minimize the worst normalized target cost within the current shortlist
        if the original finite replay condition fires, check candidate unions
        if one split covers every goal, encode that split once and return
    reject with a recorded reason
```

The budget check is an integer comparison. A candidate that did not pass replay is never sent to a second budget. The shortlist is a heuristic, so rejection is not an exhaustive impossibility result. Use the workload parameters corresponding to the intended query kernel. For the GIST archival mode use L=16 and mode=2. The other runs use L=32 and mode=0.

```python
from baseline.stpq.p9_5_single_budget.smq import build, search

# x and q are contiguous normalized FP32 CUDA tensors, with pre-existing IDs.
index, log = build(x, targets=[0.95, 0.97], batch=1000,
                   R=[32, 64, 128, 256], B_avg="8.0")
if index is not None:
    ids = search(index, q, C=48, R=64)
else:
    print(log["reason"])
```

This example uses a fixed workload and externally supplied query point. It makes no target guarantee. A populated P7 encoder cache, the existing TCR environment, the original spherical and query extensions, and at least 512000 nonzero rows are required. No baseline index is needed. Model coefficients and weights are copied verbatim from the archived V100 calibration. For exact fold reproduction pass the recorded fold dictionary. The all-training default has eta 0.95. The separate legacy entry is baseline.stpq.p8_5_transfer.worker.build_one with mode Y and review enabled. No default routing in production is changed.
