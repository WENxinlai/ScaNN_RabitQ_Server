#!/bin/bash
set -eu
cd /home/lwx
a=baseline/stpq/p9_5_single_budget
stage=$1;shift
export P95_RUN=${P95_RUN:-run_20261229_01}
o=V100/stpq/p9_5_single_budget/$P95_RUN
mkdir -p "$o/logs"
fail=0
for d in "$@";do
 log=$o/logs/${stage}_${d}_$(date +%s%N).log
 if ! bash "$a/run.sh" "$stage" "$d" >"$log" 2>&1;then fail=1;fi
 tail -8 "$log"
done
exit $fail
