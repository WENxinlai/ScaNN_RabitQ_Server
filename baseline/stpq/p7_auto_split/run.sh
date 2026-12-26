#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
test "$(git branch --show-current)" = main
: "${P7_RUN:?choose a fresh P7_RUN or resume a private run}"
export CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=2 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
p="$CUDA_HOME/bin/python"
m=baseline.stpq.p7_auto_split
c=/home/lwx/.cache/stpq/p7_auto_split/$P7_RUN
r=/home/lwx/V100/stpq/p7_auto_split/$P7_RUN
export TORCH_EXTENSIONS_DIR="$c/extensions"
mkdir -p "$r/logs" "$c"
if ! test -f "$r/EXPERIMENT_LOCK.json"; then
    cp V100/stpq/p7_auto_split/run_20261223_01/{PROTOCOL,METHOD}.md "$r/"
    "$p" -B -m "$m.compile"
    "$p" -B -m "$m.freeze"
fi
if ! test -f "$r/SELECTOR_LOCK.json"; then
    "$p" -B -m "$m.history" &
    history_pid=$!
    if ! test -f "$r/DEVICE_MODEL.json"; then
        uuid=$("$p" -B -c 'from baseline.stpq.p6_build_profile.launch import idle; print(idle()[0])')
        CUDA_VISIBLE_DEVICES="$uuid" "$p" -B -m "$m.micro"
    fi
    for step in probe joint diagnostics; do "$p" -B -m "$m.launch" "$step"; done
    wait "$history_pid"
    "$p" -B -m "$m.seal"
fi
for step in formal pair build verify bias calpair; do
    "$p" -B -m "$m.launch" "$step"
done
"$p" -B -m "$m.report"
"$p" -B -m "$m.audit"
