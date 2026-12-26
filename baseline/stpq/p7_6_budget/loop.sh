set -euo pipefail
m=baseline.stpq.p7_6_budget
p=/home/lwx/.conda/envs/TCR/bin/python
for j in 0 1 2; do
    "$p" -m "$m.launch" "dev$j"
    "$p" -m "$m.gate" "$j"
    if ! grep -q '"advance": true' "V100/stpq/p7_6_budget/${P76_RUN:-run_20261226_01}/GATE_$j.json"; then break; fi
done
