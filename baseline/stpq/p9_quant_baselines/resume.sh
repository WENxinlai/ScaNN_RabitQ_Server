#!/bin/bash
set -euo pipefail
cd /home/lwx
ulimit -c 0
a=baseline/stpq/p9_quant_baselines
b=V100/stpq/p9_quant_baselines/run_20261228_01
t=/tmp/lwx_p9_20261228_01
datasets=(DEEP256 GIST COHERE DBPEDIA)
if [[ -f "$b/SHA256SUMS" ]] && grep -q '"complete": true' "$b/AUDIT.json"; then
  (cd "$b" && sha256sum --quiet -c SHA256SUMS)
  echo "Archived run complete. No trials scheduled."
  exit 0
fi
case "${1:-all}" in
 all|gpu)
 for d in "${datasets[@]}"; do
   bash "$a/run.sh" gpu "$d"
   bash "$a/run.sh" score "$d"
 done
 if [[ ${1:-all} = gpu ]];then exit;fi
 ;;
 cpu) ;;
 *) exit 2;;
esac
test -e "$b/SMOKE_CPU.json" || bash "$a/run.sh" cpu smoke
failed=0
for d in "${datasets[@]}";do
 bash "$a/run.sh" cpu "$d" >"$t/cpu_$d.log" 2>&1 || { tail -15 "$t/cpu_$d.log"; failed=1; continue; }
 tail -2 "$t/cpu_$d.log"
done
if (( failed )); then exit 1; fi
bash "$a/run.sh" verify mrq
bash "$a/run.sh" archive
bash "$a/run.sh" verify
