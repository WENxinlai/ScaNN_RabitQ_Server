# P10-A isolated SMQ experiment

Use the TCR environment in /home/lwx with the pinned P9.5 sources. The published run is V100/stpq/p10a_projection_reuse/run_20261229_01. Its frozen entry is `bench.make` with the two switches in `FROZEN.json`. A0 remains callable independently. All experiment imports refer to the historical STPQ directory names.

## Read or regenerate tables and figures on CPU

Run from the repository root using the released archive. No data, snapshots or GPU are needed to replot. The summarizer also checks the tracked P9 and P9.5 source archives.

```bash
a=baseline/stpq/p10a_projection_reuse
b=V100/stpq/p10a_projection_reuse/run_20261229_01
(cd "$b" && sha256sum --quiet -c SHA256SUMS)
bash "$a/run.sh" summarize
bash "$a/run.sh" figures
bash "$a/run.sh" report
```

The tables use booktabs. The PNGs and vector PDFs share a plotting script and CSV inputs. The archive includes every synchronized build trial, every ANN slot, individual per-query hit counts and aggregate ID hashes. It excludes raw embeddings, raw query vectors, compiled objects and model caches.

## Reconstruction on the original server

The preconditions are P9.5 data, the 20 exact frozen NPZs in SNAPSHOTS.csv, the corresponding P9.5 archives, TCR, the original native bridge and the recorded exclusive GPU UUIDs. A different set of snapshots is a new experiment. Do not treat equal seeds as sufficient. Keep the published evidence immutable. Use an isolated working copy for a fresh replication, retain PROTOCOL.md and create an empty logs directory. For interrupted work on this server run the unfinished step with its same arguments. Individual JSON files are sealed with a sibling SHA256. The workers skip verified completed units and fail on mismatched keys. Each dataset stays on one device. The GPU series requires the approved performance protocol and the recorded free devices.

```bash
a=baseline/stpq/p10a_projection_reuse
mkdir -p V100/stpq/p10a_projection_reuse/run_20261229_01/logs
bash "$a/run.sh" history
bash "$a/run.sh" common
bash "$a/lane.sh" 6 dev DBPEDIA
bash "$a/lane.sh" 7 dev GIST
# The tenth pilot was preregistered after dev. Use its archived COMBO_LOCK.json and .sha256.
bash "$a/lane.sh" 6 combo DBPEDIA
bash "$a/lane.sh" 7 combo GIST
bash "$a/run.sh" plan
bash "$a/lane.sh" 6 verify DBPEDIA DEEP256
bash "$a/lane.sh" 7 verify GIST COHERE
bash "$a/finish.sh"
bash "$a/run.sh" summarize
bash "$a/run.sh" figures
bash "$a/run.sh" report
```

In the actual run independent datasets on lanes 6 and 7 ran concurrently. The development rule chooses by measured medians. Check the plan against the archived PLAN.json before attributing a different replication to this version. The measurement script assumes the approved and observed set of eligible variants. The formal gate locks all code and all 20 correctness checks before the evaluator reads test data. The 30 old point checks precede timed builds. The ID evaluator and dedup workflow run in separate processes from construction.

For a single build in the configured worker environment, supply the normalized GPU base and locked workload as in `reuse.setup`. The training fold and execution-cost table must be supplied together. This experiment targets the four frozen workloads only.

```python
from baseline.stpq.p10a_projection_reuse.bench import make
from baseline.stpq.p10a_projection_reuse.gate import frozen
from baseline.stpq.p9_5_single_budget.smq import search

method, shared = frozen()["A4"]  # "A0" for the archived implementation
index, ctx, log = make(x, workload, fold, hardware, 100, method, shared)
if index is not None:
    ids = search(index, query, C, R, L=workload["L"], mode=workload["mode"])
```
