#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
P1_PY=/home/lwx/.conda/envs/TCR/bin/python
# Use fresh STPQ_P1_OUTPUT and STPQ_P1_CACHE paths for an independent rerun.
"$P1_PY" -m baseline.stpq.p1_method_validation.orchestrate
