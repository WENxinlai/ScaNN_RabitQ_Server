#!/bin/bash
set -euo pipefail
cd /home/lwx
a=baseline/stpq/p10a_projection_reuse
o=V100/stpq/p10a_projection_reuse/run_20261229_01
export GPU=$1
step=$2
shift 2
for d in "$@";do
  f=$o/logs/${step}_${d}_$(date +%s%N).log
  if ! bash "$a/run.sh" "$step" "$d" >"$f" 2>&1;then tail -25 "$f";exit 1;fi
  tail -2 "$f"
done
