set -eu
cd /home/lwx
n=baseline/stpq/p8_system
y=V100/stpq/p8_system/${P8_RUN:-run_20261226_01}
for iteration in {1..180}; do
  if [[ -e "$y/SELECTOR_LOCK.sha256" ]]; then
    bash "$n/run.sh" diagnostics || echo 'Check diagnostics logs'
    bash "$n/run.sh" evaluate
    exit
  fi
  sleep 3
done
exit 1
