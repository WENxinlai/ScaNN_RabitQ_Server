"""Archive full outputs and independently audit every self-join row."""
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from .runner import ROOT,WORK,write,sha,load_sift
from .queue import RESULT,report

setup=ROOT/'V100/similarity_join_analysis/20261031_self_join_setup'
audit={}
runner=(ROOT/'baseline/self_join_adapter/runner.py').read_text()
# cuVS pilot predates the additional write-before-assert on correctness failure.
# Archive both exact source versions and match the recorded SHA, rather than
# claiming the newer file was what ran during cuVS measurement.
variants={'runner_current.py':runner,
    'runner_cuvs_pilot.py':runner.replace("                write(args.out/'RESULT.json',meta)\n",'')}
source_dir=setup/'snapshots'; source_dir.mkdir(exist_ok=True)
known={}
for name,content in variants.items():
    (source_dir/name).write_text(content)
    known[hashlib.sha256(content.encode()).hexdigest()]=name
for n in [100000,1000000]:
    gt=np.load(WORK/f'sift_{n}/gt/GT.npz')
    np.savez_compressed(RESULT/str(n)/'GT.npz',**{k:gt[k] for k in gt.files})
    x=load_sift(n)
    for method in ['cuvs','tagore']:
        out=RESULT/str(n)/method
        meta=json.loads((out/'RESULT.json').read_text())
        assert meta['runner_sha256'] in known
        inputs=np.load(WORK/f'sift_{n}/{method}/NEIGHBORS.npz')
        ids,dist=inputs['ids'],inputs['distances']
        assert ids.shape==(n,10) and ids.dtype==np.int64
        assert ((ids>=0)&(ids<n)).all()
        assert not (ids==np.arange(n)[:,None]).any()
        assert (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
        assert sha(ids)==meta['output_sha256']
        # Full N*10 score audit in CPU float64; no GPU rerun.
        max_error=0.
        for a in range(0,n,2048):
            b=min(a+2048,n)
            exact=((x[ids[a:b]].astype(np.float64)-x[a:b,None,:])**2).sum(2)
            max_error=max(max_error,float(np.abs(exact-dist[a:b]).max()))
        assert max_error==0
        monitor=json.loads((out/'GPU_MONITOR.json').read_text())
        assert not any(r.get('foreign') or r.get('error') for r in monitor)
        np.savez_compressed(out/'NEIGHBORS.npz',ids=ids,distances=dist)
        meta['neighbors_file']=str(out/'NEIGHBORS.npz')
        meta['neighbors_file_sha256']=hashlib.sha256((out/'NEIGHBORS.npz').read_bytes()).hexdigest()
        meta['measured_source_snapshot']=str(source_dir/known[meta['runner_sha256']])
        write(out/'RESULT.json',meta)
        audit[f'{n}/{method}']=dict(rows=n,complete=True,fp64_score_max_error=max_error,
            input_sha256=sha(x),output_sha256=sha(ids),source_snapshot=known[meta['runner_sha256']],
            gpu_no_foreign_processes=True)
for name in ['correctness_cuvs_003','correctness_tagore_layout','correctness_tagore_final','correctness_tagore_sync_v2']:
    dest=setup/name;dest.mkdir(exist_ok=True)
    for file in ['RESULT.json','GPU_MONITOR.json']:
        shutil.copy2(WORK/name/file,dest/file)
    arr=np.load(WORK/name/'NEIGHBORS.npz')
    np.savez_compressed(dest/'NEIGHBORS.npz',**{k:arr[k] for k in arr.files})
report()
write(RESULT/'AUDIT.json',dict(status='complete',cases=audit,
    tagore_layout_test='WMMA_LAYOUT_FIXED.log: 0/256 corrected mismatches',
    tagore_memcheck='tagore_memcheck_final.log: 0 errors',
    tagore_synccheck='tagore_synccheck_v2.log: 0 errors',
    output_note='Full output arrays are archived under this results directory; /tmp copies are expendable after verification'))
print(json.dumps(audit,indent=2))
