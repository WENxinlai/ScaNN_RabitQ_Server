"""Freeze current inputs/sources and detach the approved SIFT suite."""
import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from baseline.rabitq_comparison.common import ROOT,dump,digest
from .partition import DEFAULT_SOURCE
from .suite import RUN


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,default=4);a=p.parse_args()
    if (RUN/'PROGRESS.json').exists():raise RuntimeError('Existing suite: inspect/archive explicitly before retry')
    files=list((ROOT/'baseline/emeans_avq').glob('*.py'))+list((ROOT/'baseline/emeans_avq').glob('*.cu'))
    files+=list(DEFAULT_SOURCE.rglob('*.py'))
    for rel in ('baseline/query_quantization_ablation/layout_fp16.cu','baseline/query_quantization_ablation/bindings.cpp',
                'baseline/query_quantization_ablation/kernel.py','baseline/query_kernels/routing.py',
                'baseline/query_kernels/routing.cu','baseline/query_kernels/routing_bindings.cpp',
                'baseline/rabitq_comparison/common.py','baseline/rabitq_comparison/gpu.py',
                'baseline/emeans_avq/PROTOCOL.md'):
        files.append(ROOT/rel)
    frozen=ROOT/'.cache/emeans_avq/20261204_sift_v1/source';frozen.mkdir(parents=True,exist_ok=True)
    hashes={str(f):digest(f) for f in sorted(set(files))}
    for f in set(files):
        dest=frozen/f.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest)
    # The existing official source is a codeload archive, not a nested Git repo.
    # git -C here would otherwise report the OUTER paper worktree's commit.
    catalog=DEFAULT_SOURCE.parents[3]/'SOURCES.json'
    provenance=next(r['code'] for r in json.loads(catalog.read_text())['sources'] if r['id']==16)
    for rel,h in provenance['files_sha256'].items():
        assert digest(DEFAULT_SOURCE.parents[1]/rel)==h,rel
    dump(RUN/'SOURCE_LOCK.json',dict(files=hashes,external_source=str(DEFAULT_SOURCE),
        external_provenance=provenance,frozen_source=str(frozen)))
    with (RUN/'QUEUE.log').open('a') as log:
        proc=subprocess.Popen([str(ROOT/'.conda/envs/TCR/bin/python'),'-u','-m','baseline.emeans_avq.suite','--gpu',str(a.gpu)],
            cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    dump(RUN/'LAUNCH.json',dict(pid=proc.pid,gpu=a.gpu,detached=True,epoch=time.time()))
    print(f'Detached SIFT suite PID {proc.pid}, GPU {a.gpu}')


if __name__=='__main__':main()
