import argparse
import gc
import json
import resource
import time
import numpy as np
from .common import ROOT,RUN,CACHE,METHODS,BUDGETS,affinity,load_data,partfile,dump,digest,sha

def build(ds,method,x):
    path=partfile(ds,method);out=RUN/ds/f'{method}_build.json'
    if out.exists():
        record=json.loads(out.read_text());assert record['partition_sha256']==digest(path)
        return
    if ds=='T2I' and method in ('ordinary','spherical','avq'):
        old=ROOT/f'V100/partition_ablation/20261201_cpu_t2i_v1/{method}_build.json'
        record=dict(**json.loads(old.read_text()),reused_from=str(old),status='complete')
    elif method=='faiss_penalty':
        from baseline.partition_ablation.cpu_expanded.adapters import faiss_penalty
        src=partfile(ds,'ordinary');z=np.load(src);c,l,record=faiss_penalty(x,z['centers'])
        record.update(initial_partition=str(src),initial_partition_sha256=digest(src),
                      initial_preparation_s=json.loads((RUN/ds/'ordinary_build.json').read_text())['preparation_s'])
        record['total_preparation_s']=record['preparation_s']+record['initial_preparation_s']
    elif method=='revisited':
        from baseline.partition_ablation.cpu_expanded.adapters import revisited
        c,l,record=revisited(x,2000)
    else:
        # Reuse the audited official ScaNN adapter, without changing locked sources.
        from baseline.partition_ablation.cpu.run import build as scann_build
        s,c,l,record=scann_build(x,method,2000,100,path.parent)
        del s;gc.collect()
    if not (ds=='T2I' and method in ('ordinary','spherical','avq')):
        assert c.shape==(2000,x.shape[1]) and np.isfinite(c).all()
        assert l.shape==(len(x),) and l.min()>=0 and l.max()<2000
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez(path,centers=c,labels=l)
    z=np.load(path);counts=np.bincount(z['labels'],minlength=2000)
    record.update(status='complete',dataset=ds,method=method,partition_sha256=digest(path),
                  cluster_min=int(counts.min()),cluster_max=int(counts.max()),
                  cluster_size_difference=int(counts.max()-counts.min()),
                  maxdiff1_satisfied=bool(counts.max()-counts.min()<=1),
                  imbalance_factor=float(np.mean(counts.astype(float)**2)/np.mean(counts)**2),
                  process_lifetime_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    dump(out,record)

def oracle(ds,x,q):
    path=(ROOT/'.cache/partition_ablation/20261201_cpu_t2i_v1/oracle_top1024.npz'
          if ds=='T2I' else CACHE/ds/'oracle_top1024.npz')
    if path.exists():
        z=np.load(path);assert str(z['base_sha256'])==sha(x) and str(z['query_sha256'])==sha(q)
        return z['ids']
    ids=np.empty((len(q),1024),np.int32)
    for a in range(0,len(q),16):
        scores=q[a:a+16]@x.T
        subset=np.argpartition(-scores,1023,axis=1)[:,:1024]
        values=np.take_along_axis(scores,subset,axis=1)
        ids[a:a+len(scores)]=np.take_along_axis(subset,np.argsort(-values,axis=1,kind='stable'),axis=1)
        if a%512==0:print('oracle',ds,a,flush=True)
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez(path,ids=ids,base_sha256=sha(x),query_sha256=sha(q))
    return ids

def quality(ds,method,x,q,gt,meta):
    out=RUN/ds/f'{method}.json'
    if out.exists() and json.loads(out.read_text())['status']=='complete':return
    z=np.load(partfile(ds,method));c=z['centers'];labels=z['labels'].astype(np.int64)
    assert c.dtype==np.float32 and c.shape==(2000,x.shape[1])
    assert len(labels)==len(x) and labels.min()>=0 and labels.max()<len(c)
    oi=oracle(ds,x,q)
    orders=np.argsort(-(q@c.T),axis=1,kind='stable')
    ranks=np.empty_like(orders,dtype=np.int32);ranks[np.arange(len(q))[:,None],orders]=np.arange(len(c))
    gr=np.take_along_axis(ranks,labels[gt[:,:10]],axis=1)
    oranks=np.take_along_axis(ranks,labels[oi],axis=1)
    counts=np.bincount(labels,minlength=len(c));scan=np.cumsum(counts[orders],axis=1)
    rec=dict(status='running',dataset=ds,method=method,input=meta,
             partition_sha256=digest(partfile(ds,method)),route='FP32 IP; center ties by ID',
             rows=[],oracle_fallbacks=0,quality_only_no_qps=True)
    target=CACHE/ds/method;target.mkdir(parents=True,exist_ok=True)
    for budget in BUDGETS:
        pred=np.empty((len(q),10),np.int32);valid_counts=np.empty(len(q),np.int32)
        for i in range(len(q)):
            choices=oi[i][oranks[i]<budget][:10]
            if len(choices)<10:
                valid=np.flatnonzero(ranks[i,labels]<budget);values=x[valid]@q[i]
                choices=valid[np.argsort(-values,kind='stable')[:10]];rec['oracle_fallbacks']+=1
            assert len(choices)==10 and len(np.unique(choices))==10
            pred[i]=choices;valid_counts[i]=np.isin(choices,gt[i,:10]).sum()
        np.save(target/f'neighbors_c{budget}.npy',pred)
        for batch in (1000,10000):
            rec['rows'].append(dict(batch=batch,top_c=budget,recall=float(valid_counts[:batch].mean()/10),
                                   candidate_coverage=float((gr[:batch]<budget).mean()),
                                   scanned_mean=float(scan[:batch,budget-1].mean()),
                                   scanned_p95=float(np.quantile(scan[:batch,budget-1],.95))))
        dump(out,rec);print(ds,method,'quality',budget,flush=True)
    rec.update(status='complete',process_lifetime_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    dump(out,rec)

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['LAION'],required=True)
    p.add_argument('--method',required=True);p.add_argument('--action',choices=['build','quality'],required=True)
    a=p.parse_args();affinity();x,q,gt,meta=load_data(a.dataset)
    dump(RUN/a.dataset/'INPUT.json',meta)
    if a.action=='build':
        assert a.method in METHODS;build(a.dataset,a.method,x)
    else:quality(a.dataset,a.method,x,q,gt,meta)

if __name__=='__main__':main()
