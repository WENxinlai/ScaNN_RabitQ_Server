"""Freeze approved inputs and environment metadata without running performance tests."""
import csv
import json
import os
from pathlib import Path
import subprocess
import numpy as np

from baseline.incremental_dedup.common import ROOT, sha_file, sha_array, write_json
from baseline.dedup_extensions.prepare_sources import OUT

RUN=ROOT/'V100/semantic_dedup_incremental/20261111_sift_four_methods_v1'


def main():
    RUN.mkdir(parents=True,exist_ok=False)
    prior=ROOT/'V100/semantic_dedup_incremental/20261024_sift_full10k_v1/SIFT/data/DATA.json'
    data=json.loads(prior.read_text());cache=Path(data['cache'])
    base=np.load(data['base_path'],mmap_mode='r');query=np.load(cache/'query.npy');ids=np.load(cache/'query_ids.npy')
    gt=np.load(cache/'reference.npz')
    assert base.shape==(1000000,128) and query.shape==(10000,128)
    assert np.array_equal(ids,np.arange(10000))
    for x,key in [(base,'base_sha256'),(query,'query_sha256'),(ids,'query_id_sha256')]:assert sha_array(x)==data[key]
    assert np.array_equal(gt['truth'],gt['score']>=.95)
    write_json(RUN/'DATA.json',dict(base_path=data['base_path'],query_path=str(cache/'query.npy'),reference_path=str(cache/'reference.npz'),
        base_sha256=data['base_sha256'],query_sha256=data['query_sha256'],reference_sha256=sha_file(cache/'reference.npz'),
        source_manifest=str(prior),source_manifest_sha256=sha_file(prior),ids='0..9999; ascending prefix',
        batches=[dict(batch=b,positives=int(gt['truth'][:b].sum())) for b in [100,1000,10000]]))
    with (RUN/'REFERENCE.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['query_row_id','reference_delete','full_S_score','witness_id'])
        w.writerows(zip(ids,gt['truth'].astype('i4'),gt['score'],gt['witness']))
    lock=dict(user_confirmed=True,approval='2026-11-11 user accepted four-method SIFT grid after integration validation',
        dataset='SIFT',history=1000000,tau=.95,precision_gate=.999,batches=[100,1000,10000],warmups=2,repeats=5,
        gpu=0,gpu_uuid='GPU-b784bec4-8a6c-c644-f478-271d959a084f',cpus=sorted(os.sched_getaffinity(0))[:8],
        sweeps=dict(ours=[1,2,4,8,16,32,64],semhash=[64,128,256,512,1024],
                    semdedup=[500,1000,2000,4000,8000],nemo=[500,1000,2000,4000,8000]),
        order=['semhash','ours','semdedup','nemo'],validation_dir=str(OUT),
        semhash_candidates='official default: first 100, capped queries expand to 1000',
        protocol_sha256=sha_file(ROOT/'baseline/dedup_extensions/FORMAL_PROTOCOL.md'))
    write_json(RUN/'LOCK.json',lock)
    envs={'semhash':ROOT/'.venvs/semhash_sift_20261111/bin/python',
          'semdedup':ROOT/'.venvs/semdedup_sift_20261111/bin/python',
          'nemo':ROOT/'.venvs/nemo_curator/bin/python','ours':ROOT/'.conda/envs/TCR/bin/python'}
    for name,exe in envs.items():
        value=subprocess.check_output([str(exe),'-m','pip','freeze'],text=True)
        (OUT/f'{name}_requirements.txt').write_text(value)
    (OUT/'CPU.txt').write_text(subprocess.check_output(['lscpu'],text=True))
    write_json(RUN/'PROGRESS.json',dict(status='awaiting_final_validation',configs_total=66,formal_trials_total=330,all_trials_total=462))
    print(RUN)


if __name__=='__main__':main()
