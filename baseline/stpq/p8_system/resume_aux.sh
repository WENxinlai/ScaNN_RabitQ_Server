#!/usr/bin/env bash
set -eu
cd /home/lwx
n=baseline/stpq/p8_system
y=V100/stpq/p8_system/${P8_RUN:-run_20261226_01}
for ds in DBPEDIA LAION_S100 LAION_S101 LAION_S102; do
  if [[ ! -f "$y/$ds/aux.done" ]]; then
    export PYTHONDONTWRITEBYTECODE=1
    bash "$n/run.sh" aux_resume "$ds" &
  fi
done
wait
