#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
n=baseline/stpq/p8_5_transfer
for st in init dev decide;do bash "$n/run.sh" "$st";done
bash "$n/resume.sh" all
for st in report audit;do bash "$n/run.sh" "$st";done
