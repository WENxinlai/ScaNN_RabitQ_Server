set -eu
cd /home/lwx
n=baseline/stpq/p8_system
y=V100/stpq/p8_system/${P8_RUN:-run_20261226_01}
for iteration in {1..120}; do
  if [[ $(find "$y" -name preflight.done | wc -l) == 7 ]]; then
    bash "$n/run.sh" build
    bash "$n/run.sh" seal
    exit
  fi
  sleep 3
done
exit 1
