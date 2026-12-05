"""Confirmed A1/A3/A4 runner. See E2E_PROTOCOL.md.

Quality is evaluated without RaBitQ: one common full-dimensional FP16 scanner.
Coverage and final Recall are separate; no threshold interpolation/extrapolation.
"""
import argparse
import gc
import json
import hashlib
import time
import numpy as np
import torch
from .bench_solvers import ROOT,OUT,CACHE,dump
from .trainer import Config,fit


@torch.no_grad()
def evaluate(x, q, gt, centers, labels, batches, top_cs=(32,48,64,96)):
    from baseline.stpq.baselines_cuda import build
    from baseline.stpq.cuda_v2 import full_search
    index,layout_s=build(x,centers,labels,'fp16')
    counts=torch.bincount(labels,minlength=len(centers))
    rows=[]
    for batch in batches:
        qq=q[:batch];gg=gt[:batch]
        for top_c in top_cs:
            selected=(qq@centers.T).topk(top_c,dim=1).indices
            truth_clusters=labels[gg]
            coverage=(truth_clusters[:,:,None]==selected[:,None,:]).any(2).float().mean()
            scanned=counts[selected].sum(1).float()
            ids,_,_=full_search(index,qq,top_c)
            recall=(ids[:,:,None]==gg[:,None,:]).any(2).float().mean()
            rows.append(dict(batch=batch,top_c=top_c,candidate_coverage_at10=float(coverage),
                recall_at10=float(recall),mean_scanned_vectors=float(scanned.mean()),
                p95_scanned_vectors=float(torch.quantile(scanned,.95))))
    return rows,layout_s,dict(cluster_size_cv=float(counts.float().std(unbiased=False)/counts.float().mean()),
                             max_cluster_size=int(counts.max()),empty_clusters=int((counts==0).sum()))


@torch.no_grad()
def main(args):
    from baseline.stpq.bench_cuda_v2 import load_data
    torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    xn,qn,gn,_,_,manifest=load_data(args.dataset)
    x=torch.from_numpy(np.array(xn,copy=True)).cuda()
    cfg=Config(frac=args.frac,warm=args.warm,refine=args.refine,solver=args.solver,method=args.method)
    dest=OUT/'e2e'/args.dataset/args.name;dest.mkdir(parents=True,exist_ok=True)
    cp=CACHE/'e2e'/args.dataset/args.name;cp.mkdir(parents=True,exist_ok=True)
    manifest=dict(manifest,base_sha256=hashlib.sha256(xn.tobytes()).hexdigest(),
                  query_sha256=hashlib.sha256(qn.tobytes()).hexdigest(),gt_sha256=hashlib.sha256(gn.tobytes()).hexdigest())
    dump(dest/'PROGRESS.json',dict(status='warmup',config=cfg.__dict__))
    if args.method=='balanced':
        native=json.loads((dest/'NATIVE.json').read_text());records=native['builds']
        z=np.load(cp/'partition.npz');centers=torch.from_numpy(z['centers']).cuda();labels=torch.from_numpy(z['labels']).cuda()
    else:
        if args.method=='emeans':
            from .native import fit_emeans
            call=lambda:fit_emeans(x)
        else:call=lambda:fit(x,cfg)
        warm=call();del warm
        records=[]
        for rep in range(3):
            gc.collect();torch.cuda.empty_cache()
            result=call();records.append(result['metadata'])
            dump(dest/'PROGRESS.json',dict(status='measuring',builds=records))
            print(args.dataset,args.name,rep,records[-1]['times'],flush=True)
            if rep<2:del result
        centers,labels=result['centers'],result['labels']
        np.savez(cp/'partition.npz',centers=centers.cpu().numpy(),labels=labels.cpu().numpy())
        del result
    assert torch.isfinite(centers).all() and labels.shape==(len(x),) and int(labels.min())>=0 and int(labels.max())<len(centers)
    # Separate from build timing: recompute assignment on a fixed 2048-row
    # sample in FP64. Report ties/numerical differences instead of changing labels.
    from .trainer import safe_eta
    sample=torch.randperm(len(x),generator=torch.Generator().manual_seed(100))[:2048].cuda()
    sx=x[sample].double();cc=centers.double();dots=sx@cc.T;sq=sx.square().sum(1,keepdim=True)
    if args.method=='spherical':loss=-dots
    else:
        loss=sq+cc.square().sum(1)[None]-2*dots
        if args.method not in ('ordinary','emeans','balanced'):
            eta=safe_eta(x[sample],.1).double()
            loss+=(eta-1)*(sq-dots).square()/sq.clamp_min(1e-8)
    optimal=loss.min(1).values;actual=loss.gather(1,labels[sample,None]).squeeze(1)
    excess=actual-optimal
    assert float(excess.max())<1e-5, ('final assignment audit',float(excess.max()))
    audit=dict(sample_size=len(sample),max_fp64_excess_loss=float(excess.max()),
               assigned_min_id_fraction=float((loss.argmin(1)==labels[sample]).float().mean()))
    from .solvers import diagnostics
    # Original objective only, diagnostic FP64 buffers excluded from all peaks.
    loss_info=diagnostics(x,labels,centers)
    q=torch.from_numpy(np.array(qn,copy=True)).cuda();gt=torch.from_numpy(np.asarray(gn,dtype=np.int64)).cuda()
    points,layout,clusters=evaluate(x,q,gt,centers,labels,[1000] if args.dataset=='GIST' else [1000,10000])
    thresholds=[.90,.95] if args.dataset=='GIST' else [.95]
    targets=[]
    for batch in sorted(set(r['batch'] for r in points)):
        for threshold in thresholds:
            good=[r for r in points if r['batch']==batch and r['recall_at10']>=threshold]
            targets.append(dict(batch=batch,target=threshold,best_measured=min(good,key=lambda r:r['mean_scanned_vectors']) if good else None))
    dump(dest/'RESULT.json',dict(status='complete',manifest=manifest,builds=records,points=points,
         targets=targets,assignment_audit=audit,objective=loss_info,fp16_layout_preparation_s=layout,clusters=clusters,partition_cache=str(cp/'partition.npz'),
         gpu=torch.cuda.get_device_name(),note='Stage diagnostics are CUDA events; total time is synchronized wallclock. Quality uses final build.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['SIFT','GIST','LAION'],required=True)
    p.add_argument('--name',required=True);p.add_argument('--method',choices=['two_stage','ordinary','spherical','full_scann','emeans','balanced'],default='two_stage')
    p.add_argument('--frac',type=float,default=1.);p.add_argument('--warm',type=int,default=15);p.add_argument('--refine',type=int,default=5)
    p.add_argument('--solver',choices=['cg1','cg2','cg3','cg5','rank1','chol_grouped','chol_cached'],default='cg3')
    main(p.parse_args())
