set -eu
cd /home/lwx
n=baseline/stpq/p8_system
y=V100/stpq/p8_system/${P8_RUN:-run_20261226_01}
# Queue independently as each evaluation releases its card.
for ds in DEEP256 DBPEDIA GIST COHERE LAION_S100 LAION_S101 LAION_S102; do
  (
    until [[ -f "$y/$ds/evaluate.done" ]]; do
      if grep -q 'Traceback' "$y"/logs/evaluate_"$ds"_*.log 2>/dev/null; then exit 1; fi
      sleep 10
    done
    if [[ "$ds" == COHERE || "$ds" == LAION_S100 ]]; then
      bash "$n/run.sh" dedup "$ds"
    fi
    bash "$n/run.sh" aux "$ds"
  ) &
done
wait
