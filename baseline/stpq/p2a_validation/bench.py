"""One dataset, three resident indexes, interleaved queries in one process."""
import argparse
import gc
import importlib.util
import json
import os
import time
from datetime import datetime,timezone
import numpy as np
import torch
from .common import *
from baseline.stpq.fixed_cuvs_partition import worker as fixed
from baseline.stpq.fixed_cuvs_partition.common import tensor_inventory,recall
from baseline.stpq.pure_quant_comparison.common import inputs,partition

@torch.no_grad()
def run(ds):
    configure();dest=OUT/'interleaved'/ds;dest.mkdir(parents=True,exist_ok=True);tc,r,lk=BUDGET[ds]
    family='decoupled_sc_v3' if ds=='LAION' else 'tri_tier_v3'
    path=ROOT/'baseline/stpq'/family/'build.py'
    spec=importlib.util.spec_from_file_location(f'baseline.stpq.{family}._p2a_build',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);mod.OUT=dest/'v3_build'
    idx,q,gt,ref=mod.build(ds)
    api=__import__('baseline.stpq.'+family+'.api',fromlist=['search'])
    oldout=ROOT/('V100/stpq/p1b_laion_sc_gpu' if ds=='LAION' else 'V100/stpq/p1a_tri_tier_gpu')
    previous=json.loads((oldout/ds/'CORRECTNESS.json').read_text());mode=previous['selected_mode']
    idx['beta_aux']=(ref['delta_sorted_cpu'] if mode==0 else ref['total_beta_sorted_cpu']).cuda();del ref
    current_inv=tensor_inventory(idx);oldinv=json.loads((oldout/ds/'INDEX_AUDIT.json').read_text())
    assert sum(current_inv.values())==oldinv['resident_bytes']
    arrays=inputs(ds);cn,ln,ph=partition(ds)
    assert array_sha(q.cpu().numpy())==array_sha(arrays[1]) and np.array_equal(gt,np.asarray(arrays[2])[:,:10])
    x=torch.from_numpy(np.array(arrays[0],copy=True)).cuda();c=torch.from_numpy(cn).cuda();labels=torch.from_numpy(ln.astype(np.int64)).cuda()
    indexes={'v3':idx};mappings={};storage={'v3':dict(index_bytes=sum(current_inv.values()),tensor_bytes=current_inv,retained_build_workspace_bytes=0)}
    for method in ('rabitq_individual','fp16'):
        obj,mp,z,meta=fixed.make(x,c,labels,method,256)
        indexes[method]=obj;mappings[method]=(mp,z)
        if method=='rabitq_individual':
            assert torch.equal(obj.labels().long(),labels[mp]);inv=obj.inventory()
            b=sum(v['bytes'] for v in inv if v['kind']=='index')+mp.numel()*8+z.numel()*8
            storage[method]=dict(index_bytes=b,native_inventory=inv,retained_build_workspace_bytes=sum(v['bytes'] for v in inv if v['kind']!='index'))
        else:
            inv=tensor_inventory({**obj,'mapping':mp,'zeros':z});storage[method]=dict(index_bytes=sum(inv.values()),tensor_bytes=inv,retained_build_workspace_bytes=0)
        hist=json.loads((ROOT/'V100/stpq/fixed_cuvs_partition_ablation/runs'/ds/method/'RESULT.json').read_text())
        assert storage[method]['index_bytes']==hist['builds'][0]['index_bytes']
    assert storage['v3']['index_bytes']<=storage['rabitq_individual']['index_bytes']
    dump(dest/'INDEX_AUDIT.json',storage)
    def call(method):
        if method=='v3':return api.search(indexes[method],q,tc,r,lk,mode)[0]
        mp,z=mappings[method];return fixed.call(indexes[method],mp,z,q,tc,method,r,lk)
    checks={}
    for method in NAMES:
        ids=call(method);fixed.verify_ids(ids,len(x));rc=recall(ids.cpu().numpy(),gt)
        checks[method]=dict(recall=rc,top10_sha256=array_sha(ids.cpu().numpy()))
        if method=='v3':assert abs(rc-previous['modes'][mode]['recall10'])*100<=.02+1e-12
    del ids;gc.collect();torch.cuda.empty_cache()
    order=['v3','rabitq_individual','fp16','fp16','rabitq_individual','v3'];raw=[]
    for round_id in range(3):
        for slot,method in enumerate(order):
            for _ in range(2):call(method)
            torch.cuda.synchronize();started=datetime.now(timezone.utc).isoformat();t=time.perf_counter()
            for _ in range(3):ids=call(method)
            torch.cuda.synchronize();seconds=(time.perf_counter()-t)/3
            got=ids.cpu().numpy();rc=recall(got,gt);fixed.verify_ids(ids,len(x))
            row=dict(dataset=ds,method=method,round=round_id,slot=slot,direction='forward' if slot<3 else 'reverse',group=round_id,
                started_utc=started,pid=os.getpid(),batch=len(q),top_c=tc,R=r if method=='v3' else '',local_k=lk if method=='v3' else '',
                warmups=2,calls=3,seconds=seconds,recall=rc,resident_bytes=storage[method]['index_bytes'],top10_sha256=array_sha(got),mode=mode if method=='v3' else '')
            raw.append(row);write_csv(dest/'RAW.csv',raw);print(json.dumps(row),flush=True);del ids
    # Explicitly close native ownership before process exit.
    indexes['rabitq_individual'].close()
    dump(dest/'COMPLETE.json',dict(status='pass',rows=len(raw),timed_calls=54,one_process=os.getpid(),selected_v3_mode=mode,
        partition_hashes=ph,input_hashes={k:array_sha(a) for k,a in zip(('base','query','gt'),arrays)},checks=checks,sources=sources()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',choices=DATASETS);run(p.parse_args().dataset)
