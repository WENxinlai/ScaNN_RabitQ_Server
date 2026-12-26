set -euo pipefail
p=/home/lwx/.conda/envs/TCR/bin/python
m=baseline.stpq.p7_6_budget
y=V100/stpq/p7_6_budget/${P76_RUN:-run_20261226_01}
if [[ ! -f $y/SELECTOR_LOCK.json ]]; then "$p" -m "$m.seal"; fi
"$p" -m "$m.launch" rebuild
"$p" -m "$m.launch" formal
"$p" -m "$m.results"
