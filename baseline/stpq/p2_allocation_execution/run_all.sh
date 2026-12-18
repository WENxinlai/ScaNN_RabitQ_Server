#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
/home/lwx/.conda/envs/TCR/bin/python -m baseline.stpq.p2_allocation_execution.orchestrate
