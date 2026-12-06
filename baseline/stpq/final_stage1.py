"""Confirmed high-dimensional ID stage1. Offline quality; never a QPS benchmark."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from prepare_text_stage1 import CACHE, OUT, SOURCES, file_hash, write_json
from decoupled_feasibility import local_scan, merge, rerank, coverage, csv_write, select
from decoupled_v2 import quantize, storage
from baseline.partition_opt.trainer import fit, Config

HEADS = {'COHERE': [128,192,256,384], 'OPENAI': [192,256,384,512]}
TCS = [32,48,64,96]
SOURCE_FILES = [
    'baseline/stpq/final_stage1.py', 'baseline/stpq/prepare_text_stage1.py',
    'baseline/stpq/decoupled_feasibility.py', 'baseline/stpq/decoupled_v2.py',
    'baseline/partition_opt/trainer.py', 'baseline/partition_ablation/controlled.py',
    'baseline/index_build_kernels/optimized.py', 'baseline/index_build_kernels/ops.cu',
    'scann_indexing.py',
]
ROOT = Path(__file__).resolve().parents[2]


def source_lock():
    return {name: file_hash(ROOT / name) for name in SOURCE_FILES}


def hash_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def sync(): torch.cuda.synchronize()


def block_top10(scores, offset):
    """Exact FP32 ranking, smaller original ID wins equal-score boundary ties."""
    values, ids = scores.topk(min(11, scores.shape[1]), dim=1)
    ids += offset
    if values.shape[1] > 10:
        ties = torch.where(values[:,9] == values[:,10])[0]
        if len(ties):
            ii = torch.arange(scores.shape[1], device=scores.device).expand(len(ties),-1) + offset
            sv, si = select(scores[ties], ii, 10)
            values[ties,:10] = sv; ids[ties,:10] = si
    return values[:,:10], ids[:,:10]


@torch.no_grad()
def exact_gt(x, q, folder, split, progress):
    target = folder / f'{split}_gt.npz'
    if target.exists(): return np.load(target)['ids']
    result, values = [], []
    for qs in range(0,len(q),128):
        qq=q[qs:qs+128]
        best_s=torch.empty(len(qq),0,device=x.device)
        best_i=torch.empty(len(qq),0,device=x.device,dtype=torch.long)
        for xs in range(0,len(x),32768):
            v,i=block_top10(qq@x[xs:xs+32768].T,xs)
            best_s,best_i=select(torch.cat((best_s,v),1),torch.cat((best_i,i),1),10)
        result.append(best_i.cpu().numpy()); values.append(best_s.cpu().numpy())
        if qs%1024==0: progress('exact_gt',split=split,queries_done=qs+len(qq))
    ids=np.concatenate(result); scores=np.concatenate(values); audit=[]
    for qi in np.linspace(0,len(q)-1,min(8,len(q)),dtype=int):
        ss=[];ii=[]
        for xs in range(0,len(x),32768):
            v,i=block_top10(q[qi:qi+1].double()@x[xs:xs+32768].double().T,xs)
            ss.append(v); ii.append(i)
        vv,jj=select(torch.cat(ss,1),torch.cat(ii,1),10)
        check_ids=torch.as_tensor(ids[qi],device=x.device)
        actual=(x[check_ids].double()*q[qi].double()).sum(1)
        deficit=float(vv[0,-1]-actual.min())
        err=float(np.max(np.abs(actual.cpu().numpy()-scores[qi])))
        audit.append(dict(query_id=int(qi),fp64_overlap=float(np.isin(ids[qi],jj.cpu().numpy()).mean()),
                          max_score_error=err,boundary_deficit=deficit))
        if err>3e-6 or deficit>3e-6: raise RuntimeError('GT FP64 audit failed')
    write_json(folder/f'{split}_GT_AUDIT.json',dict(precision='FP32 TF32 off; exact equal-score ID ties',
              checks=audit,neighbor_sha256=hash_array(ids)))
    np.savez(target,ids=ids,scores=scores)
    return ids


def choose(rows):
    accepted=[]
    for dh,r,lk in sorted(set((v['D_head'],v['R'],v['local_k']) for v in rows)):
        group=[v for v in rows if (v['D_head'],v['R'],v['local_k'])==(dh,r,lk)]
        if len(group)==8 and all(v['delta_recall']<=.003+1e-12 and v['dimension_speedup']>=2 for v in group):
            accepted.append(dict(D_head=dh,R=r,local_k=lk,worst_validation_delta=max(v['delta_recall'] for v in group)))
    return accepted[0] if accepted else None


def report():
    all_rows=[]
    lines=['# 高维同分布文本阶段1：离线定参', '',
           '固定球面分区，全维FP16为同候选基线。delta为基线Recall减最终Recall；0.003=0.3个百分点。',
           '下表为验证集选择后冻结配置的独立测试结果。未完成的任务不作结论。理论维度比与存储字节为模型值，不代表实测CUDA加速或进程峰值。','',
           '| 数据集 | 状态 | D′ / R / local_k | 最差验证delta(pp) | 最差测试delta(pp) | 理论D/D′ |',
           '|---|---|---|---:|---:|---:|']
    for ds in SOURCES:
        f=OUT/ds/'RESULT.json'
        if not f.exists():
            p=OUT/ds/'PROGRESS.json'
            status=json.loads(p.read_text()).get('stage','pending') if p.exists() else 'pending'
            lines.append(f'| {ds} | 进行中：{status} | — | — | — | — |'); continue
        z=json.loads(f.read_text()); sel=z['selected']
        if sel:
            lines.append(f"| {ds} | {z['status']} | {sel['D_head']} / {sel['R']} / {sel['local_k']} | {100*sel['worst_validation_delta']:.4f} | {100*z['worst_test_delta']:.4f} | {SOURCES[ds][2]/sel['D_head']:.2f} |")
        else: lines.append(f'| {ds} | NO-GO（验证网格无全预算达标配置） | — | — | — | — |')
        all_rows+=z['validation_rows']+z['test_rows']
    lines+=['','每数据集 DATA_MANIFEST.json 记录下载来源、文件指纹和无交集划分；MANIFEST.json 记录代码与输入锁定；',
            'VALIDATION.csv/TEST.csv 保存全部原始质量点，SELECTION.json 记录冻结选择；PARTITION.json/PCA.json 记录一次准备成本。',
            '所有训练仅使用base；从源文件前缀随机拆分，不能代表整份源语料的全局随机抽样。',
            '主网格128行/数据集；候选覆盖率为精确GT top10进入全局TopR的比例，绝对Recall≥.95另列。',
            '8-bit尾码按32维分组，尺度FP16；FP16扫描和精排均采用FP32累加。无外部baseline、无新QPS实验。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    csv_write(OUT/'ALL_POINTS.csv',all_rows)


@torch.no_grad()
def run(ds):
    torch.set_num_threads(8); torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    folder= CACHE/ds; out=OUT/ds; out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    def progress(stage,**kw):
        write_json(out/'PROGRESS.json',dict(status='running',stage=stage,elapsed_s=time.monotonic()-started,**kw))
        print(ds,stage,kw,flush=True)
    data=json.loads((folder/'SPLIT.json').read_text())
    lock=dict(sources=source_lock(),data=data['file_sha256'],protocol='FINAL_STAGE1_PROTOCOL.md',
              heads=HEADS[ds],R=[64,128],local_k=[16,32],top_c=TCS,seed=100)
    lock_path=out/'INPUT_LOCK.json'
    if lock_path.exists() and json.loads(lock_path.read_text())!=lock:
        raise RuntimeError('Source/input changed since checkpoint; archive old run before resuming')
    write_json(lock_path,lock)
    for name, expected in data['file_sha256'].items():
        if file_hash(folder/name)!=expected: raise RuntimeError(f'Input checksum failure: {name}')
    write_json(out/'MANIFEST.json',dict(**lock,gpu=torch.cuda.get_device_name(),
             cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),torch=torch.__version__,
             device_properties=str(torch.cuda.get_device_properties(0))))
    progress('load_base')
    x=torch.from_numpy(np.array(np.load(folder/'base.npy',mmap_mode='r'),copy=True)).cuda()
    n,d=x.shape
    partition=folder/'partition.npz'
    if not partition.exists():
        progress('spherical_partition_20_iterations')
        z=fit(x,Config(method='spherical',k=2000,max_iters=20,reference_tol=0.,seed=100))
        assert len(z['metadata']['history'])==20
        c=z['centers']; labels=z['labels']
        np.savez(partition,centers=c.cpu().numpy(),labels=labels.cpu().numpy(),
                 order=z['order'].cpu().numpy(),offsets=z['offsets'].cpu().numpy())
        counts=torch.bincount(labels,minlength=2000).float()
        z['metadata']['balance']=dict(cv=float(counts.std(unbiased=False)/counts.mean()),max=int(counts.max()),empty=int((counts==0).sum()))
        write_json(out/'PARTITION.json',z['metadata']); del z
    part=np.load(partition)
    c=torch.from_numpy(part['centers']).cuda(); labels=torch.from_numpy(part['labels']).cuda()
    order=part['order']; offset=part['offsets']; counts=np.diff(offset)
    if not (len(labels)==n and offset[-1]==n and len(np.unique(order))==n): raise RuntimeError('Invalid partition')
    pca_path=folder/'pca.npz'
    if not pca_path.exists():
        progress('base_only_residual_pca')
        sync(); begin=time.perf_counter()
        sample=np.random.default_rng(100).choice(n,100000,replace=False)
        si=torch.as_tensor(sample,device=x.device)
        z=(x[si]-c[labels[si]]).double()
        cov=z.T@z/len(z); ev,p=torch.linalg.eigh(cov); ev=ev.flip(0); p=p.flip(1).float()
        sync(); duration=time.perf_counter()-begin
        orth=float((p.T@p-torch.eye(d,device=x.device)).abs().max())
        if orth>1e-4: raise RuntimeError('PCA is not orthogonal')
        np.savez(pca_path,p=p.cpu().numpy(),eigenvalues=ev.cpu().numpy(),sample_ids=sample)
        write_json(out/'PCA.json',dict(seconds=duration,definition='uncentered residual second moment',
                   sample_sha256=hash_array(sample),orthogonality_max=orth,pca_sha256=file_hash(pca_path)))
        del z,cov,si,p,ev
    pz=np.load(pca_path); p=torch.from_numpy(pz['p']).cuda(); ev=pz['eigenvalues']
    progress('rotate_base_residual')
    sync(); begin=time.perf_counter(); rot=torch.empty_like(x)
    for st in range(0,n,8192): rot[st:st+8192]=(x[st:st+8192]-c[labels[st:st+8192]])@p
    sync(); rotate_time=time.perf_counter()-begin
    write_json(out/'PREPARATION.json',dict(residual_rotation_seconds=rotate_time,
               measurement='single observation, no JIT/IO/H2D; PCA and partition recorded separately'))

    def evaluate(split, configs):
        progress('evaluate_start',split=split)
        q=torch.from_numpy(np.load(folder/f'{split}.npy')).cuda()
        gt=exact_gt(x,q,folder,split,progress)
        write_json(out/f'{split}_GT_AUDIT.json',json.loads((folder/f'{split}_GT_AUDIT.json').read_text()))
        cs=q@c.T
        cl=select(cs,torch.arange(len(c),device=x.device).expand(len(q),-1),max(TCS))[1].cpu().numpy()
        ranks=np.full((len(c),len(q)),max(TCS),np.int16)
        for rank in range(max(TCS)): ranks[cl[:,rank],np.arange(len(q))]=rank
        bp=folder/f'{split}_fp16.npz'
        if not bp.exists():
            progress('full_fp16_scan',split=split)
            xh=x.half(); qh=q.half()
            bs,bi=local_scan(xh,qh,order,offset,ranks,10,progress=lambda cid:progress('full_fp16_scan',split=split,cluster=cid))
            np.savez(bp,**{f'ids{tc}':merge(bs,bi,tc,10,10) for tc in TCS})
            del xh,qh,bs,bi
        baseline=np.load(bp); scan={tc:counts[cl[:,:tc]].sum(1) for tc in TCS}
        gt_clusters=part['labels'][gt]
        route={tc:(gt_clusters[:,:,None]==cl[:,None,:tc]).any(-1).mean(1) for tc in TCS}
        qr=(q@p).half(); result=[]
        for dh in sorted(set(v[0] for v in configs)):
            cp=out/f'{split}_d{dh}.json'
            if cp.exists(): result+=json.loads(cp.read_text()); continue
            subset=[v for v in configs if v[0]==dh]
            progress('head_scan',split=split,D_head=dh)
            head=rot[:,:dh].half()
            ls,li=local_scan(head,qr[:,:dh],order,offset,ranks,max(v[2] for v in subset),cs,
                  lambda cid:progress('head_scan',split=split,D_head=dh,cluster=cid))
            del head
            progress('tail8_encode',split=split,D_head=dh)
            sync(); begin=time.perf_counter(); representation=torch.empty((n,d),dtype=torch.half,device=x.device)
            for st in range(0,n,8192):
                block=rot[st:st+8192]; decoded,code,scale=quantize(block[:,dh:],8)
                if not torch.isfinite(decoded).all() or not torch.isfinite(scale).all(): raise RuntimeError('Invalid tail encoding')
                representation[st:st+len(block),:dh]=block[:,:dh].half()
                representation[st:st+len(block),dh:]=decoded
            sync(); encode_time=time.perf_counter()-begin
            rows=[]
            for tc in TCS:
                for lk in sorted(set(v[2] for v in subset)):
                    candidates=merge(ls,li,tc,lk,max(v[1] for v in subset if v[2]==lk))
                    for _,r,_ in [v for v in subset if v[2]==lk]:
                        ids=candidates[:,:r]
                        final=rerank(ids,qr,representation,labels,cs)
                        if (final<0).any(): raise RuntimeError('Fewer than ten valid outputs')
                        for batch in [1000,10000]:
                            br=coverage(baseline[f'ids{tc}'][:batch],gt[:batch]); fr=coverage(final[:batch],gt[:batch])
                            row=dict(dataset=ds,split=split,D=d,D_head=dh,R=r,local_k=lk,top_c=tc,batch=batch,
                                tail_bits=8,group_size=32,baseline_recall=br,final_recall=fr,delta_recall=br-fr,
                                stage1_recall_at10_R=coverage(ids[:batch],gt[:batch]),
                                fp16_top10_retained=coverage(ids[:batch],baseline[f'ids{tc}'][:batch]),
                                route_coverage=float(route[tc][:batch].mean()),
                                mean_scanned=float(scan[tc][:batch].mean()),p95_scanned=float(np.percentile(scan[tc][:batch],95)),
                                dimension_speedup=d/dh,energy_ratio=float(ev[:dh].sum()/ev.sum()),
                                quality_pass=br-fr<=.003+1e-12,absolute_recall_095=fr>=.95,
                                candidate_fraction_mean=float((r/scan[tc][:batch]).mean()),
                                tail_flops_over_head_mean=float((r*(d-dh)/(scan[tc][:batch]*dh)).mean()),
                                encoding_layout_seconds_single=encode_time,
                                storage_kind='required tensor payload model; excludes temporary decoded offline representation',
                                **storage(n,d,dh,8,len(c)))
                            rows.append(row)
            write_json(cp,rows); result+=rows
            csv_write(out/f'{split.upper()}.csv',result)
            progress('head_complete',split=split,D_head=dh,rows=len(result))
            del ls,li,representation,decoded,code,scale
        csv_write(out/f'{split.upper()}.csv',result)
        return result

    validation=evaluate('validation',[(dh,r,lk) for dh in HEADS[ds] for r in [64,128] for lk in [16,32]])
    assert len(validation)==128
    selected=choose(validation)
    write_json(out/'SELECTION.json',dict(selected=selected,selection_data='validation only',
        rule='all 4 budgets and both prefixes delta<=.003; prefer smallest head, then R, then local_k',
        validation_sha256=hash_array(np.array([[r['final_recall'],r['delta_recall']] for r in validation]))))
    test=[]
    if selected: test=evaluate('test',[(selected['D_head'],selected['R'],selected['local_k'])])
    worst=max((v['delta_recall'] for v in test),default=None)
    status='GO' if selected and worst<=.003+1e-12 else 'NO-GO'
    if source_lock()!=lock['sources']: raise RuntimeError('Dependencies changed during run; results require audit')
    write_json(out/'RESULT.json',dict(status=status,selected=selected,worst_test_delta=worst,
               validation_rows=validation,test_rows=test,elapsed_s=time.monotonic()-started,
               absolute_095_all_test_points=bool(test) and all(v['absolute_recall_095'] for v in test)))
    write_json(out/'PROGRESS.json',dict(status='complete',stage='complete',gate=status,elapsed_s=time.monotonic()-started))
    report()


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--dataset',choices=list(SOURCES)); parser.add_argument('--report',action='store_true')
    args=parser.parse_args()
    if args.report: report()
    else:
        try: run(args.dataset)
        except Exception as exc:
            write_json(OUT/args.dataset/'ERROR.json',dict(error=repr(exc),time=time.time()))
            raise
