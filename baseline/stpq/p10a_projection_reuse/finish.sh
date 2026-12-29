#!/bin/bash
set -euo pipefail
cd /home/lwx
a=baseline/stpq/p10a_projection_reuse
pair(){
  "$@" 6 DBPEDIA DEEP256 & u=$!
  "$@" 7 GIST COHERE & v=$!
  fail=0
  wait "$u" || fail=1
  wait "$v" || fail=1
  return "$fail"
}
check(){
  local gpu=$1
  shift
  MODE=check bash "$a/lane.sh" "$gpu" query "$@" || return 1
}
formal(){
  local gpu=$1
  shift
  bash "$a/lane.sh" "$gpu" bench "$@" || return 1
  MODE=timed bash "$a/lane.sh" "$gpu" query "$@" || return 1
  if [[ $gpu = 7 ]];then bash "$a/lane.sh" 7 dedup COHERE || return 1;fi
}
bash "$a/run.sh" common
bash "$a/run.sh" gate
pair check
pair formal
