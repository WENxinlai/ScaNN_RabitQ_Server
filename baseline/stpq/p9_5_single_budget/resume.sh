#!/bin/bash
# The two device groups must remain disjoint. Keep a single worker per device.
set -euo pipefail
cd /home/lwx
a=baseline/stpq/p9_5_single_budget
export P95_RUN=${P95_RUN:-run_20261229_01}
o=V100/stpq/p9_5_single_budget/$P95_RUN
export CUDA_HOME=/home/lwx/.conda/envs/TCR
mkdir -p "$o"
if [[ ! -e $o/PROTOCOL.md ]];then cp "$a/PROTOCOL.md" "$o/";fi
if [[ -e $o/SHA256SUMS ]];then (cd "$o";sha256sum --quiet -c SHA256SUMS);exit;fi
bash "$a/run.sh" register
lane(){
 export P95_DEVICE=$1
 step=$2; shift 2
 missing=()
 for d in "$@";do
    key=BASE_DONE
    if [[ "$step" = query ]];then key=QUERY_DONE;fi
    if [[ ! -e $o/$d/$key.sha256 ]];then missing+=("$d");fi
 done
 if (( ${#missing[@]} ));then bash "$a/batch.sh" "$step" "${missing[@]}";fi
}
[[ ${DEV_A:-7} != ${DEV_B:-6} ]]
for phase in build query; do
 lane "${DEV_A:-7}" "$phase" DEEP256 COHERE LAION_S100 LAION_S101 &
 u=$!
 lane "${DEV_B:-6}" "$phase" DBPEDIA GIST LAION_S102 &
 v=$!
 fail=0
 wait $u || fail=1
 wait $v || fail=1
 if [[ $phase = build ]];then
   (( fail == 0 )) || exit 1
   bash "$a/run.sh" seal
 fi
done
if [[ ! -e $o/DEDUP_DONE.sha256 ]];then
 P95_DEVICE=${DEV_A:-7} bash "$a/batch.sh" dedup COHERE
fi
(( fail == 0 )) || exit 1
for step in results report audit;do bash "$a/run.sh" "$step";done
