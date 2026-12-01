"""Small correctness checks, not performance measurements."""
import argparse
import json
import subprocess
import numpy as np
from .common import CACHE,RUN,affinity,dump,sha
from baseline.partition_ablation.cpu_expanded.common import BK

def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['revisited','faiss_penalty','scann'],required=True)
    a=p.parse_args();affinity()
    n=2048 if a.method=='scann' else 512
    rng=np.random.default_rng(100);x=rng.normal(size=(n,512)).astype(np.float32)
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    folder=CACHE/'smoke';folder.mkdir(parents=True,exist_ok=True)
    record=dict(method=a.method,status='passed',n=n,d=512,k=8,input_sha256=sha(x))
    if a.method=='revisited':
        from baseline.partition_ablation.cpu_expanded.adapters import revisited
        c,l,_=revisited(x,8,100)
        np.savetxt(folder/'x.txt',x,fmt='%.9g')
        args=[str(BK/'bkmeans'),'-i',str(folder/'x.txt'),'-k','8','--seed','100','--iter','100',
              '--maxdiff','1','--switch','0','-o',str(folder/'labels.txt'),'-c',str(folder/'centers.txt')]
        with (folder/'official_cli.log').open('w') as log:
            subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
        # Official CLI relabels assignments by centroid coordinate 0; output
        # centers remain in native order. Compare after undoing this ID change.
        cli_l=np.loadtxt(folder/'labels.txt',dtype=np.int32)
        cli_c=np.loadtxt(folder/'centers.txt',dtype=np.float32)
        order=np.argsort(c[:,0],kind='stable');mapped=order[cli_l]
        assert np.array_equal(l,mapped)
        assert np.max(np.abs(c-cli_c))<1e-6
        means=np.stack([x[l==i].astype(np.float64).mean(0) for i in range(8)])
        assert np.max(np.abs(c-means))<1e-6
        record.update(official_cli_labels_equal=True,center_mean_max_error=float(np.max(np.abs(c-means))))
    elif a.method=='faiss_penalty':
        from baseline.partition_ablation.cpu_expanded.adapters import faiss_penalty
        c=x[:8].copy();original=c.copy();c,l,meta=faiss_penalty(x,c)
        assert np.array_equal(c,original)
        # Independent direct-L2 implementation of the documented penalty loop.
        d=((x[:,None,:]-c[None,:,:])**2).sum(2);penalty=np.ones(8,np.float32)
        for _ in range(20):
            ref=(d+penalty[None,:]**2).argmin(1)
            penalty*= (np.bincount(ref,minlength=8)/(len(x)/8))**.03
        assert np.array_equal(l,ref)
        record.update(direct_penalty_reference_equal=True,meta=meta)
    else:
        from baseline.partition_ablation.cpu.run import build
        q=rng.normal(size=(19,512)).astype(np.float32);q/=np.linalg.norm(q,axis=1,keepdims=True)
        scores=q@x.T
        for m in ('ordinary','spherical','avq'):
            s,c,l,meta=build(x,m,8,4,folder/m)
            order=np.argsort(-(q@c.T),axis=1,kind='stable')
            for budget in (2,8):
                ids,ds=s.search_batched(q,leaves_to_search=budget)
                mask=np.any(l[None,:,None]==order[:,:budget][:,None,:],axis=2)
                expected=np.argsort(-np.where(mask,scores,-np.inf),axis=1)[:,:10]
                assert all(set(u)==set(v) for u,v in zip(ids,expected))
                assert np.max(np.abs(np.take_along_axis(scores,ids,axis=1)-ds))<3e-6
        record['official_exported_queries_equal']=True
        dump(RUN/'SMOKE_scann.json',record);return
    assert np.isfinite(c).all() and l.min()>=0 and l.max()<8
    counts=np.bincount(l,minlength=8);assert np.all(counts>0)
    record.update(cluster_min=int(counts.min()),cluster_max=int(counts.max()))
    dump(RUN/f'SMOKE_{a.method}.json',record)

if __name__=='__main__':main()
