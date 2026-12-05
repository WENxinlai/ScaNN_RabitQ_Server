"""Stage-two runner, prepared for a separately confirmed A1/A3/A4 grid.

Quality is evaluated without RaBitQ: one common full-dimensional FP16 scanner.
Coverage and final Recall are separate; no threshold interpolation/extrapolation.
"""
import argparse
import gc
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
    dest=OUT/'stage2'/args.dataset/args.name;dest.mkdir(parents=True,exist_ok=True)
    # Full warmup and fresh builds. No cached center training is free.
    warm=fit(x,cfg);del warm
    records=[]
    for rep in range(3):
        gc.collect();torch.cuda.empty_cache()
        result=fit(x,cfg);records.append(result['metadata'])
        if rep<2:del result
    centers,labels=result['centers'],result['labels']
    cp=CACHE/'stage2'/args.dataset/args.name;cp.mkdir(parents=True,exist_ok=True)
    np.savez(cp/'partition.npz',centers=centers.cpu().numpy(),labels=labels.cpu().numpy())
    q=torch.from_numpy(np.array(qn,copy=True)).cuda();gt=torch.from_numpy(np.asarray(gn,dtype=np.int64)).cuda()
    points,layout,clusters=evaluate(x,q,gt,centers,labels,[1000] if args.dataset=='GIST' else [1000,10000])
    thresholds=[.90,.95] if args.dataset=='GIST' else [.95]
    targets=[]
    for batch in sorted(set(r['batch'] for r in points)):
        for threshold in thresholds:
            good=[r for r in points if r['batch']==batch and r['recall_at10']>=threshold]
            targets.append(dict(batch=batch,target=threshold,best_measured=min(good,key=lambda r:r['mean_scanned_vectors']) if good else None))
    dump(dest/'RESULT.json',dict(status='complete',manifest=manifest,builds=records,points=points,
         targets=targets,fp16_layout_preparation_s=layout,clusters=clusters,partition_cache=str(cp/'partition.npz'),
         note='Stage diagnostics are CUDA events; total time is synchronized wallclock. Quality uses final build.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['SIFT','GIST','LAION'],required=True)
    p.add_argument('--name',required=True);p.add_argument('--method',choices=['two_stage','ordinary','spherical','full_scann'],default='two_stage')
    p.add_argument('--frac',type=float,default=1.);p.add_argument('--warm',type=int,default=15);p.add_argument('--refine',type=int,default=5)
    p.add_argument('--solver',choices=['cg1','cg2','cg3','cg5','rank1','chol_grouped','chol_cached'],default='cg3')
    main(p.parse_args())
