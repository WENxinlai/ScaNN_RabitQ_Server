"""W1: approved fixed-round T sweep. New outputs only; production is read-only."""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
from .bench_solvers import ROOT, dump, digest
from .trainer import Config, fit, safe_eta
from .bench_partition import evaluate

OUT = ROOT/'V100/partition_opt/t_sweep'
CACHE = ROOT/'.cache/partition_opt/t_sweep'
TS = (.02, .05, .1, .2, .4, .6, .8)


def grid():
    jobs = []
    for ds in ('SIFT', 'LAION', 'GIST'):
        for frac in (.5, 1.):
            jobs.append((ds, f'spherical_f{frac:g}', Config(method='spherical', frac=frac,
                         max_iters=20, reference_tol=0.)))
            for t in TS:
                jobs.append((ds, f'cg3_f{frac:g}_t{t:g}', Config(frac=frac, warm=15,
                            refine=3, threshold=t, relative_tol=0., changed_fraction_tol=0.)))
    return jobs


@torch.no_grad()
def assignment_audit(x, centers, labels, cfg):
    ix = torch.randperm(len(x), generator=torch.Generator().manual_seed(100))[:2048].to(x.device)
    z, c = x[ix].double(), centers.double()
    dots = z@c.T
    if cfg.method == 'spherical':
        loss = -dots
    else:
        sq = z.square().sum(1, keepdim=True)
        loss = sq+c.square().sum(1)[None]-2*dots
        loss += (safe_eta(x[ix], cfg.threshold).double()-1)*(sq-dots).square()/sq.clamp_min(1e-8)
    best = loss.min(1).values
    excess = loss.gather(1, labels[ix, None]).flatten()-best
    relative = excess/(1+best.abs())
    assert float(relative.max()) < 1e-5, ('assignment mismatch', float(relative.max()))
    return dict(sample_size=len(ix), max_excess=float(excess.max()),
                max_scaled_excess=float(relative.max()),
                same_min_id_fraction=float((loss.argmin(1)==labels[ix]).float().mean()))


@torch.no_grad()
def dataset_statistics(x, qn, gn):
    scores = []
    for start in range(0, len(qn), 128):
        q = torch.from_numpy(np.array(qn[start:start+128], copy=True)).to(x.device)
        ids = torch.from_numpy(np.asarray(gn[start:start+128], dtype=np.int64)).to(x.device)
        scores.append((x[ids].double()*q.double()[:, None]).sum(-1).cpu().numpy())
    s = np.concatenate(scores)
    n2 = x.square().sum(1); valid = n2>0
    ratios = []
    for t in TS:
        eta = safe_eta(x, t).flatten()[valid]
        ratios.append(dict(T=t, unit_norm_eta=t*t*(x.shape[1]-1)/(1-t*t),
                           eta_mean=float(eta.mean()), eta_median=float(eta.median()),
                           eta_min=float(eta.min()), eta_max=float(eta.max()),
                           fraction_eta_below_one=float((eta<1).float().mean())))
    return dict(n=len(x), d=x.shape[1], queries=len(qn), zero_vectors=int((~valid).sum()),
                top10_cosine_mean=float(s.mean()), top10_cosine_median=float(np.median(s)),
                top10_cosine_quantiles={str(p):float(np.quantile(s,p)) for p in (.05,.25,.75,.95)},
                eta=ratios, note='GT scores diagnostic only; never used for training or threshold fitting')


@torch.no_grad()
def worker(ds, name):
    from baseline.stpq.bench_cuda_v2 import load_data
    cfg = next(c for d,n,c in grid() if (d,n)==(ds,name))
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    dest=OUT/ds/name;dest.mkdir(parents=True,exist_ok=True)
    xn,qn,gn,_,_,manifest=load_data(ds)
    manifest=dict(manifest,base_sha256=digest(xn),query_sha256=digest(qn),gt_sha256=digest(gn))
    x=torch.from_numpy(np.array(xn,copy=True)).cuda()
    if not (OUT/ds/'DATA_STATS.json').exists():
        stats=dataset_statistics(x,qn,gn);dump(OUT/ds/'DATA_STATS.json',stats)
        print('DATA_STATS',json.dumps(stats),flush=True)
    dump(dest/'PROGRESS.json',dict(status='warmup',config=cfg.__dict__))
    warm=fit(x,cfg);del warm
    builds=[];quality=[];partitions=[]
    for rep in range(3):
        gc.collect();torch.cuda.empty_cache()
        result=fit(x,cfg)
        meta=result['metadata']
        expected=20 if cfg.method=='spherical' else 18
        assert len(meta['history'])==expected
        centers,labels=result['centers'],result['labels']
        assert torch.isfinite(centers).all()
        audit=assignment_audit(x,centers,labels,cfg)
        q=torch.from_numpy(np.array(qn,copy=True)).cuda()
        gt=torch.from_numpy(np.asarray(gn,dtype=np.int64)).cuda()
        pts,layout,clusters=evaluate(x,q,gt,centers,labels,[1000] if ds=='GIST' else [1000,10000])
        quality.append(dict(rep=rep,points=pts,clusters=clusters,audit=audit,layout_s=layout))
        builds.append(meta)
        cn,ln=centers.cpu().numpy(),labels.cpu().numpy()
        cp=CACHE/ds/name/f'rep{rep}.npz';cp.parent.mkdir(parents=True,exist_ok=True)
        np.savez(cp,centers=cn,labels=ln)
        partitions.append(dict(rep=rep,path=str(cp),centers_sha256=digest(cn),labels_sha256=digest(ln)))
        dump(dest/'PROGRESS.json',dict(status='measuring',builds=builds,quality=quality))
        print(ds,name,rep,meta['times'],clusters,flush=True)
        del result,centers,labels,q,gt,cn,ln
    dump(dest/'RESULT.json',dict(status='complete',dataset=ds,name=name,config=cfg.__dict__,
         manifest=manifest,builds=builds,quality=quality,partitions=partitions,
         gpu=torch.cuda.get_device_name(),gpu_id=os.environ.get('CUDA_VISIBLE_DEVICES')))


def locked_sources():
    files=list((ROOT/'baseline/partition_opt').glob('*.py'))
    files+=list((ROOT/'baseline/index_build_kernels').glob('*.py'))
    files+=list((ROOT/'baseline/index_build_kernels').glob('*.cu'))
    files+=list((ROOT/'baseline/partition_ablation').glob('*.py'))
    files+=list((ROOT/'baseline/stpq').glob('*.py'))+list((ROOT/'baseline/stpq').glob('*.cu'))
    files += [ROOT/n for n in ('scann_indexing.py','gemini_quantize.py','integration_copy.py')]
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def queue(gpu):
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    lock=open(OUT/'queue.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sources=locked_sources();lockfile=OUT/'SOURCE_LOCK.json'
    if lockfile.exists():assert sources==json.loads(lockfile.read_text()), 'Source changed; do not mix runs'
    else:dump(lockfile,sources)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',
             PYTHONUNBUFFERED='1',TORCH_CUDA_ARCH_LIST='7.0',MAX_JOBS='2')
    env['PATH']=str(Path(sys.executable).parent)+':'+env['PATH']
    completed=[];start=time.time()
    dump(OUT/'MANIFEST.json',dict(jobs=[dict(dataset=d,name=n,config=c.__dict__) for d,n,c in grid()],gpu=gpu))
    try:
        for ds,name,cfg in grid():
            assert locked_sources()==sources, 'Source changed during run'
            dest=OUT/ds/name;dest.mkdir(parents=True,exist_ok=True)
            result=dest/'RESULT.json'
            if not result.exists():
                dump(OUT/'PROGRESS.json',dict(status='running',active=[ds,name],completed=completed,
                     total=48,pid=os.getpid(),gpu=gpu,elapsed_s=time.time()-start))
                with (dest/'RUN.log').open('a') as f:
                    subprocess.run([sys.executable,'-m','baseline.partition_opt.t_sweep','worker',
                                    '--dataset',ds,'--name',name],env=env,cwd=ROOT,stdout=f,
                                    stderr=subprocess.STDOUT,check=True)
            z=json.loads(result.read_text());assert z['status']=='complete' and z['config']==cfg.__dict__
            completed.append([ds,name]);print('completed',len(completed),ds,name,flush=True)
        assert locked_sources()==sources
        analyze()
        dump(OUT/'PROGRESS.json',dict(status='complete',completed=completed,total=48,
             elapsed_s=time.time()-start,source_unchanged=True,gpu=gpu))
    except Exception as e:
        dump(OUT/'PROGRESS.json',dict(status='failed',completed=completed,error=repr(e)));raise


def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def analyze():
    results=[json.loads(p.read_text()) for p in sorted(OUT.glob('*/*/RESULT.json'))]
    summary=[];points=[];trials=[];targets=[]
    for z in results:
        ds,name=z['dataset'],z['name'];times=[b['times']['total_partition_time'] for b in z['builds']]
        clusters=[r['clusters'] for r in z['quality']]
        row=dict(dataset=ds,name=name,frac=z['config']['frac'],T=z['config']['threshold'] if z['config']['method']=='two_stage' else '',
                 time_mean=statistics.mean(times),time_std=statistics.stdev(times),
                 train_mean=statistics.mean(b['times']['train_time'] for b in z['builds']),
                 final_assign_mean=statistics.mean(b['times']['final_assign_time'] for b in z['builds']),
                 peak_GiB=max(b['peak_active_bytes'] for b in z['builds'])/2**30,
                 cv_mean=statistics.mean(c['cluster_size_cv'] for c in clusters),
                 max_cluster=max(c['max_cluster_size'] for c in clusters),
                 empty_max=max(c['empty_clusters'] for c in clusters))
        summary.append(row)
        for b,q in zip(z['builds'],z['quality']):
            trials.append(dict(dataset=ds,name=name,rep=q['rep'],**b['times'],peak_active_bytes=b['peak_active_bytes'],**q['clusters']))
            for p in q['points']:points.append(dict(dataset=ds,name=name,rep=q['rep'],**p))
        for batch in sorted({p['batch'] for p in z['quality'][0]['points']}):
            for target in ((.9,.95) if ds=='GIST' else (.95,)):
                vals=[]
                for q in z['quality']:
                    good=[p for p in q['points'] if p['batch']==batch and p['recall_at10']>=target]
                    vals.append(min(good,key=lambda p:p['mean_scanned_vectors']) if good else None)
                targets.append(dict(dataset=ds,name=name,batch=batch,target=target,
                    reached_repeats=sum(v is not None for v in vals),
                    mean_scanned_vectors=statistics.mean(v['mean_scanned_vectors'] for v in vals) if all(vals) else '',
                    top_cs='/'.join(str(v['top_c']) if v else 'unreached' for v in vals)))
    for filename,rows in [('SUMMARY.csv',summary),('ALL_POINTS.csv',points),('BUILD_TRIALS.csv',trials),('TARGET_SCAN.csv',targets)]:
        write_csv(OUT/filename,rows)
    lines=['# W1：分区阈值与球面分区对照',f'\n已完成 {len(results)}/48 配置；每配置预热1次、正式3次。',
      '\n固定seed100，不代表多随机种子验证。每次构建都评估质量；相同frac共享初始中心和训练样本。',
      '球面20轮后按内积分配；CG3球面15轮＋精修3轮后按对应T分配。各向异性路径同时改变中心与最终标签规则。',
      '计时含抽样/训练/工作区/最终全量分配/倒排整理/同步，排除IO/归一化/H2D/JIT/质量评估；无量化、无QPS。',
      '峰值为构建阶段活跃显存（含GPU输入），另存各次原始计数；FP16布局及质量审计不计入构建峰值。',
      '\n## 构建与均衡', '\n|数据集|配置|时间均值±标准差(s)|峰值GiB|CV|最大簇|空簇|', '|---|---|---:|---:|---:|---:|---:|']
    for r in summary:lines.append(f"|{r['dataset']}|{r['name']}|{r['time_mean']:.3f}±{r['time_std']:.3f}|{r['peak_GiB']:.3f}|{r['cv_mean']:.4f}|{r['max_cluster']}|{r['empty_max']}|")
    lines+=['\n## Top-10相似度与权重比','\nη<1表示平行惩罚小于垂直惩罚；保留原网格，不裁剪η。GT相似度只用于解释结果。',
            '\n|数据集|真实Top10均值|中位数|T|η均值|η<1占比|','|---|---:|---:|---:|---:|---:|']
    for p in sorted(OUT.glob('*/DATA_STATS.json')):
        s=json.loads(p.read_text())
        for e in s['eta']:lines.append(f"|{p.parent.name}|{s['top10_cosine_mean']:.5f}|{s['top10_cosine_median']:.5f}|{e['T']}|{e['eta_mean']:.5f}|{e['fraction_eta_below_one']:.3f}|")
    lines+=['\n## CG3相对同frac球面的稳定性检查',
        '\n逐配置检查所有batch/top_c：用CG3三次Recall最小值减去球面三次最大值。只有所有点严格>0才称本网格重复测量下全面提高；不代表多seed统计显著性。',
        '\n|数据集|配置|最差Recall差(pp)|相对球面耗时比|所有点稳定提高|', '|---|---|---:|---:|---|']
    contrasts=[]
    for r in summary:
        if not r['name'].startswith('cg3'):continue
        base=f"spherical_f{r['frac']:g}"
        bp=[p for p in points if p['dataset']==r['dataset'] and p['name']==base]
        pp=[p for p in points if p['dataset']==r['dataset'] and p['name']==r['name']]
        if not bp:continue
        gaps=[min(p['recall_at10'] for p in pp if (p['batch'],p['top_c'])==key)-max(p['recall_at10'] for p in bp if (p['batch'],p['top_c'])==key) for key in {(p['batch'],p['top_c']) for p in bp}]
        br=next(s for s in summary if s['dataset']==r['dataset'] and s['name']==base)
        cr=dict(dataset=r['dataset'],name=r['name'],worst_recall_gap_pp=100*min(gaps),time_ratio=r['time_mean']/br['time_mean'],all_points_improve=min(gaps)>0)
        contrasts.append(cr)
        lines.append(f"|{cr['dataset']}|{cr['name']}|{cr['worst_recall_gap_pp']:+.4f}|{cr['time_ratio']:.3f}|{cr['all_points_improve']}|")
    write_csv(OUT/'CONTRASTS.csv',contrasts)
    lines+=['\n目标扫描量见TARGET_SCAN.csv，采用四档实际达标点，无插值；缺少达标点记unreached。',
            '本报告为探索性T扫描，配置选择使用当前查询集。稳定优势还需结合目标扫描量、簇均衡、计时波动和独立查询验证。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    if results:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,3,figsize=(18,5))
        for ax,ds in zip(axes,('SIFT','LAION','GIST')):
            batch=1000 if ds=='GIST' else 10000
            for r in summary:
                if r['dataset']!=ds:continue
                rr=[]
                for tc in (32,48,64,96):
                    ps=[p for p in points if p['dataset']==ds and p['name']==r['name'] and p['batch']==batch and p['top_c']==tc]
                    rr.append((statistics.mean(p['recall_at10'] for p in ps),statistics.mean(p['mean_scanned_vectors'] for p in ps)))
                ax.plot(*zip(*rr),marker='o',markersize=3,label=r['name'],linewidth=2 if r['name'].startswith('spherical') else 1)
            ax.set(title=f'{ds}, queries={batch}',xlabel='recall@10',ylabel='Mean scanned vectors per query');ax.grid(alpha=.2)
        axes[-1].legend(fontsize=6);fig.tight_layout();fig.savefig(OUT/'RECALL_SCAN.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['queue','worker','analyze'])
    p.add_argument('--gpu',default='6');p.add_argument('--dataset');p.add_argument('--name');a=p.parse_args()
    if a.action=='queue':queue(a.gpu)
    elif a.action=='worker':worker(a.dataset,a.name)
    else:analyze()
