"""2A adapters. Faiss is native CPU-update/GPU-assignment; internal copies timed."""
import time, math
import numpy as np
import torch
from .common import *
from baseline.partition_opt.trainer import Config,fit

def config(method,ds,k=2000):
    if method=='cg3':return Config(k=k,warm=15,refine=3,threshold=.1 if ds=='SIFT' else .05,relative_tol=0,changed_fraction_tol=0)
    if method=='full_scann':return Config(k=k,method='full_scann')
    return Config(k=k,method='ordinary' if method=='ordinary' else 'spherical',frac=.5 if method.endswith('f05') else 1.,max_iters=20,reference_tol=0)

@torch.no_grad()
def faiss_fit(x,frac,k=2000):
    import faiss
    faiss.omp_set_num_threads(8)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();base=torch.cuda.memory_allocated();start=time.perf_counter()
    ntrain=int(len(x)*frac)
    permutation=torch.randperm(len(x),generator=torch.Generator().manual_seed(100))
    ids=permutation[:ntrain].cuda()
    train=(x if frac==1 else x[ids]).cpu().numpy()
    km=faiss.Kmeans(x.shape[1],k,niter=20,nredo=1,seed=100,gpu=1,spherical=True,
                    max_points_per_centroid=max(1000,math.ceil(ntrain/k)))
    km.train(train)
    torch.cuda.synchronize();train_s=time.perf_counter()-start;st=time.perf_counter()
    # Official clustering updates centroids on CPU; final index accepts CUDA tensors.
    import faiss.contrib.torch_utils
    _,labels=km.index.search(x,1)
    labels=labels[:,0].long().contiguous();c=torch.as_tensor(km.centroids,device=x.device).contiguous()
    torch.cuda.synchronize();final_s=time.perf_counter()-st;st=time.perf_counter()
    order=labels.argsort();counts=torch.bincount(labels,minlength=k);offsets=torch.cat((counts.new_zeros(1),counts.cumsum(0)))
    torch.cuda.synchronize();organize=time.perf_counter()-st
    return dict(centers=c,labels=labels,order=order,offsets=offsets,metadata=dict(
        times=dict(total_partition_time=time.perf_counter()-start,train_time=train_s,final_assign_time=final_s,organize_time=organize),
        config=dict(method='faiss_spherical',version=faiss.__version__,frac=frac,niter=20,nredo=1,seed=100,ntrain=ntrain,max_points_per_centroid=max(1000,math.ceil(ntrain/k))),
        peak_active_bytes=None,torch_only_peak_bytes=torch.cuda.max_memory_allocated(),input_resident_bytes=base,
        memory_note='Faiss allocations bypass Torch. External sampled process peak recorded separately; Torch-only is not total active peak.',
        required_internal_d2h_included=True))

@torch.no_grad()
def run(x,method,ds,k=2000):
    if method.startswith('faiss'):return faiss_fit(x,.5 if method.endswith('f05') else 1.,k)
    if method=='emeans':
        from baseline.partition_opt.native import fit_emeans
        return fit_emeans(x,k=k)
    return fit(x,config(method,ds,k))

@torch.no_grad()
def audit(x,c,l,method,ds):
    from baseline.partition_opt.trainer import safe_eta
    sample=torch.randperm(len(x),generator=torch.Generator().manual_seed(100))[:2048].cuda()
    sx=x[sample].double();cc=c.double();dots=sx@cc.T
    if 'spherical' in method or 'faiss' in method:loss=-dots
    else:
        sq=sx.square().sum(1,keepdim=True);loss=sq+cc.square().sum(1)[None]-2*dots
        if method in ('cg3','full_scann'):
            eta=safe_eta(x[sample],config(method,ds).threshold).double()
            loss+=(eta-1)*(sq-dots).square()/sq.clamp_min(1e-8)
    excess=loss.gather(1,l[sample,None]).squeeze()-loss.min(1).values
    assert torch.isfinite(c).all() and int(l.min())>=0 and int(l.max())<len(c)
    assert float(excess.max())<1e-5,(method,float(excess.max()))
    return dict(max_fp64_excess_loss=float(excess.max()),sample_size=len(sample))

def main(ds,method):
    configure();dest=OUT/'partition'/ds/method;cp=CACHE/'partition'/ds/method
    if (dest/'RESULT.json').exists():return
    dest.mkdir(parents=True,exist_ok=True);cp.mkdir(parents=True,exist_ok=True)
    xn,qn,gt,_,_,manifest=load(ds);x=torch.from_numpy(np.array(xn,copy=True)).cuda()
    manifest=dict(manifest,base_sha256=sha(xn),query_sha256=sha(qn),gt_sha256=sha(gt))
    from baseline.partition_opt.bench_partition import evaluate
    from baseline.stpq.cuda_v2 import extension
    extension()
    if method=='balanced':
        records=json.loads((dest/'NATIVE.json').read_text())['builds']
    else:
        dump(dest/'PROGRESS.json',dict(status='warmup',pid=os.getpid()))
        z=run(x,method,ds);del z;clean();records=[]
    quality=[]
    for trial in range(3):
        dump(dest/'PROGRESS.json',dict(status='formal',trial=trial,pid=os.getpid()))
        if method=='balanced':
            z=np.load(cp/f'trial{trial}.npz');c=torch.from_numpy(z['centers']).cuda();l=torch.from_numpy(z['labels']).cuda()
        else:
            result=run(x,method,ds);records.append(result['metadata']);c,l=result['centers'],result['labels']
            np.savez(cp/f'trial{trial}.npz',centers=c.cpu().numpy(),labels=l.cpu().numpy());del result
        aa=audit(x,c,l,method,ds)
        q=torch.from_numpy(np.array(qn,copy=True)).cuda();g=torch.as_tensor(np.asarray(gt,dtype=np.int64),device='cuda')
        points,layout,clusters=evaluate(x,q,g,c,l,batches(ds))
        quality.append(dict(trial=trial,points=points,clusters=clusters,assignment_audit=aa,partition_sha=dict(centers=sha(c.cpu().numpy()),labels=sha(l.cpu().numpy())),fp16_layout_s=layout))
        dump(dest/'PROGRESS.json',dict(status='measuring',builds=records,quality=quality,pid=os.getpid()))
        del c,l,q,g;clean()
    dump(dest/'RESULT.json',dict(status='complete',dataset=ds,method=method,builds=records,quality=quality,manifest=manifest,gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),cache=str(cp)))
    csv_write(dest/'QUALITY.csv',[dict(trial=r['trial'],**p) for r in quality for p in r['points']])

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('method');a=p.parse_args();main(a.dataset,a.method)
