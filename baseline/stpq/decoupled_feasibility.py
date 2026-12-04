"""Offline global shortlisting / grouped 4-bit reranking; no production imports."""
import argparse, hashlib, json, os, time, csv
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from offline_feasibility import load, dump, sha, ROOT

DIMS={'SIFT':[32,48,64], 'T2I':[32,48,64,80], 'LAION':[64,96,128,160]}
RS=[32,64,100,128]
TCS=[32,48,64]

def csv_write(path,rows):
    if not rows:return
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n');w.writeheader();w.writerows(rows)

def select(scores,ids,k):
    """Score descending, ID ascending ties; padding excluded by -inf."""
    byid=torch.argsort(ids,dim=-1,stable=True)
    scores=scores.gather(-1,byid);ids=ids.gather(-1,byid)
    pick=torch.argsort(scores,dim=-1,descending=True,stable=True)[...,:k]
    s=scores.gather(-1,pick);i=ids.gather(-1,pick)
    if s.shape[-1]<k:
        s=F.pad(s,(0,k-s.shape[-1]),value=-torch.inf)
        i=F.pad(i,(0,k-i.shape[-1]),value=-1)
    i=i.masked_fill(~torch.isfinite(s),-1)
    return s,i

def group_quantize(tail,group_size=32):
    """Signed [-7,7], nearest even, FP16 scale; exact zero groups supported."""
    n,d=tail.shape;g=(d+group_size-1)//group_size
    z=F.pad(tail,(0,g*group_size-d)).reshape(n,g,group_size)
    scale=(z.abs().amax(-1)/7).half()
    scale=torch.where((scale==0)&(z.abs().amax(-1)>0),torch.full_like(scale,2**-24),scale)
    denom=torch.where(scale>0,scale,torch.ones_like(scale)).float()
    code=(z/denom[...,None]).round().clamp(-7,7).to(torch.int8)
    decoded=(code.float()*scale.float()[...,None]).half().reshape(n,-1)[:,:d]
    return decoded,code,scale

def merge(local_s,local_i,tc,local_k,k=128,device='cuda'):
    out=np.empty((len(local_s),k),np.int64)
    for st in range(0,len(out),128):
        s=torch.as_tensor(local_s[st:st+128,:tc,:local_k].reshape(-1,tc*local_k),device=device)
        i=torch.as_tensor(local_i[st:st+128,:tc,:local_k].reshape(-1,tc*local_k).astype('int64'),device=device)
        out[st:st+len(s)]=select(s,i,k)[1].cpu().numpy()
    return out

def coverage(ids,gt):
    return float((ids[:,:,None]==gt[:,None,:10]).any(1).mean())

def payload_storage(n,d,d1,k=2000):
    groups=(d-d1+31)//32
    payload=n*(2*d1+16*groups+2*groups)
    common=n*4+(k+1)*8+k*d*4 # IDs int32, offsets int64, centers FP32
    rotation=d*d*4
    return dict(payload_bytes=payload,fp16_payload_bytes=n*d*2,
                payload_compression_ratio=n*d*2/payload,
                index_storage_bytes=payload+common+rotation,
                fp16_index_storage_bytes=n*d*2+common,
                index_compression_ratio=(n*d*2+common)/(payload+common+rotation),
                scale_bytes=n*2*groups,rotation_bytes=rotation,tail_groups=groups)

@torch.no_grad()
def local_scan(vectors,query,order,offset,ranks,k,center_scores=None,progress=None):
    nq=len(query);nc=ranks.shape[0];mc=int(ranks.max())
    ss=np.full((nq,mc,k),-np.inf,np.float32);ii=np.full((nq,mc,k),-1,np.int32)
    for cid in range(nc):
        qis=np.flatnonzero(ranks[cid]<mc);xis=order[offset[cid]:offset[cid+1]]
        if len(qis)==0 or len(xis)==0:continue
        for qs in range(0,len(qis),256):
            qi=qis[qs:qs+256];qt=torch.as_tensor(qi,device=query.device)
            bs=torch.empty((len(qi),0),device=query.device);bi=torch.empty((len(qi),0),device=query.device,dtype=torch.long)
            for xs in range(0,len(xis),2048):
                xi=torch.as_tensor(xis[xs:xs+2048],device=query.device)
                s=query[qt].float()@vectors[xi].float().T
                if center_scores is not None:s=s+center_scores[qt,cid,None]
                ids=xi.expand(len(qi),-1)
                bs,bi=select(torch.cat((bs,s),1),torch.cat((bi,ids),1),k)
            ss[qi,ranks[cid,qi]]=bs.cpu().numpy();ii[qi,ranks[cid,qi]]=bi.cpu().numpy()
        if progress and cid%200==0:progress(cid)
    return ss,ii

@torch.no_grad()
def rerank(ids,query,representation,labels=None,center_scores=None):
    result=np.empty((len(ids),10),np.int64)
    for st in range(0,len(ids),256):
        ci=torch.as_tensor(ids[st:st+256],device=query.device);safe=ci.clamp_min(0)
        s=(query[st:st+len(ci),None,:].float()*representation[safe].float()).sum(-1)
        if center_scores is not None:
            s=s+center_scores[st:st+len(ci)].gather(1,labels[safe])
        s.masked_fill_(ci<0,-torch.inf)
        result[st:st+len(ci)]=select(s,ci,10)[1].cpu().numpy()
    return result

@torch.no_grad()
def run(args):
    ds=args.dataset.upper();out=Path(args.out_dir)/ds;out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    xn,qn,gn,cn,ln,manifest=load(ds,None);qn=qn[:10000];gn=gn[:10000,:10]
    x,q,c=[torch.from_numpy(v).cuda() for v in [xn,qn,cn]];labels=torch.from_numpy(ln).cuda()
    n,d=x.shape;nq=len(q);cs=q@c.T;cl=cs.topk(64,dim=1).indices.cpu().numpy()
    ranks=np.full((len(c),nq),64,np.int16)
    for j in range(64):ranks[cl[:,j],np.arange(nq)]=j
    order=np.argsort(ln,kind='stable');count=np.bincount(ln,minlength=len(c));offset=np.r_[0,count.cumsum()]
    sample=np.random.default_rng(100).choice(n,100000,replace=False)
    manifest.update(config=vars(args),dim=d,batch=nq,pca_sample_sha256=sha(sample),
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    loader_sha256=hashlib.sha256((Path(__file__).parent/'offline_feasibility.py').read_bytes()).hexdigest(),
                    gpu=torch.cuda.get_device_name(),gpu_id=os.getenv('CUDA_VISIBLE_DEVICES'),torch=torch.__version__)
    dump(out/'MANIFEST.json',manifest)
    def progress(stage,**kw):
        dump(out/'PROGRESS.json',dict(status='running',stage=stage,elapsed_s=time.monotonic()-start,**kw))
        print(ds,stage,kw,round(time.monotonic()-start,1),flush=True)
    xh=x.half();qh=q.half()
    # Shared baseline and exact candidate-set top10, independent of projection.
    progress('fp16_baseline')
    bs,bi=local_scan(xh,qh,order,offset,ranks,10,progress=lambda cid:progress('fp16_baseline',cluster=cid))
    baseline={tc:merge(bs,bi,tc,10,10) for tc in TCS};del bs,bi
    progress('fp32_candidate_oracle')
    es,ei=local_scan(x,q,order,offset,ranks,10)
    exact={tc:merge(es,ei,tc,10,10) for tc in TCS};del es,ei
    scan={tc:count[cl[:,:tc]].sum(1) for tc in TCS}
    route={tc:float((ln[gn][:,:,None]==cl[:,None,:tc]).any(-1).mean()) for tc in TCS}
    rows=[];pca_info={}
    for projection in ['residual','original']:
        z=x[sample]-(c[labels[sample]] if projection=='residual' else 0)
        cov=z.double().T@z.double()/len(z);ev,p=torch.linalg.eigh(cov);ev=ev.flip(0);p=p.flip(1).float();del z,cov
        rot=torch.empty_like(x)
        for st in range(0,n,16384):
            z=x[st:st+16384]
            if projection=='residual':z=z-c[labels[st:st+16384]]
            rot[st:st+16384]=z@p
        qr=(q@p).half();rot_h=rot.half();correction=cs if projection=='residual' else None
        pca_info[projection]=dict(rotation_sha256=sha(p.cpu().numpy()),eigenvalues=ev.cpu().tolist(),orthogonality_max=float((p.T@p-torch.eye(d,device='cuda')).abs().max()))
        for d1 in DIMS[ds]:
            checkpoint=out/f'{projection}_d{d1}.json'
            if checkpoint.exists():rows+=json.loads(checkpoint.read_text());continue
            progress('coarse_scan',projection=projection,d1=d1)
            ls,li=local_scan(rot_h[:,:d1],qr[:,:d1],order,offset,ranks,128,correction,
                            lambda cid:progress('coarse_scan',projection=projection,d1=d1,cluster=cid))
            reconstructed=rot_h.clone()
            for st in range(0,n,16384):
                decoded,code,scale=group_quantize(rot[st:st+16384,d1:])
                assert torch.isfinite(decoded).all() and torch.isfinite(scale).all()
                reconstructed[st:st+len(decoded),d1:]=decoded
            new=[]
            for tc in TCS:
                for lk in [128,16,32]:
                    candidates=merge(ls,li,tc,lk,128)
                    for R in RS:
                        ids=candidates[:,:R]
                        final=rerank(ids,qr,reconstructed,labels,correction)
                        oracle=rerank(ids,qh,xh)
                        valid=(ids>=0).sum(1);fraction=valid/scan[tc]
                        tail_work=valid*(d-d1)/(scan[tc]*d1)
                        br=coverage(baseline[tc],gn);fr=coverage(final,gn)
                        row=dict(dataset=ds,projection=projection,D=d,D_head=d1,top_c=tc,R=R,
                                 local_k=lk,candidate_mode='global_exact' if lk==128 else f'local_{lk}',
                                 batch=10000,tail_bits=4,group_size=32,
                                 baseline_recall=br,stage1_recall_at10_R=coverage(ids,gn),
                                 stage1_candidate_set_top10_coverage=coverage(ids,exact[tc]),
                                 stage1_fp16_top10_retained=coverage(ids,baseline[tc]),
                                 route_coverage=route[tc],final_recall=fr,delta_recall=br-fr,
                                 fp16_rerank_recall=coverage(oracle,gn),
                                 dimension_speedup=d/d1,energy_ratio=float(ev[:d1].sum()/ev.sum()),
                                 mean_scanned=float(scan[tc].mean()),p95_scanned=float(np.percentile(scan[tc],95)),
                                 candidate_fraction_mean=float(fraction.mean()),candidate_fraction_p95=float(np.percentile(fraction,95)),
                                 candidate_fraction_max=float(fraction.max()),candidate_fraction_under_005=float((fraction<.005).mean()),
                                 tail_flops_over_head_mean=float(tail_work.mean()),tail_flops_over_head_p95=float(np.percentile(tail_work,95)),
                                 tail_flops_under_05=float((tail_work<.05).mean()),
                                 valid_candidates_min=int(valid.min()),valid_neighbors_min=int((final>=0).sum(1).min()),
                                 quality_pass=br-fr<=.003+1e-12,eligible=br-fr<=.003+1e-12 and d/d1>=2,
                                 **payload_storage(n,d,d1,len(c)))
                        assert row['valid_neighbors_min']==10
                        new.append(row)
            dump(checkpoint,new);rows+=new;csv_write(out/'ALL_POINTS.csv',rows)
            progress('checkpoint_complete',projection=projection,d1=d1,rows=len(rows))
            del ls,li,reconstructed
        del rot,rot_h,qr,p
    dump(out/'PCA_INFO.json',pca_info);csv_write(out/'ALL_POINTS.csv',rows)
    dump(out/'PROGRESS.json',dict(status='complete',rows=len(rows),elapsed_s=time.monotonic()-start))

def report(root):
    root=Path(root);rows=[];states={}
    for ds in DIMS:
        for f in sorted((root/ds).glob('*_d*.json')):rows+=json.loads(f.read_text())
        f=root/ds/'PROGRESS.json';states[ds]=json.loads(f.read_text()).get('status') if f.exists() else 'pending'
    csv_write(root/'ALL_POINTS.csv',rows)
    best=[];lines=['# 解耦两阶段离线可行性结果','','状态：'+str(states)+'。这里只报告质量、存储与算术模型，没有实测QPS。','','最佳按D/D\'、索引压缩比、较小R、较高Recall排序；每种候选写回模式单独列出。','','|数据集|候选模式|投影|D\'|top_c|R|Stage1覆盖|FP16基线|最终Recall|下降百分点|D/D\'|索引压缩比|候选占比|尾部/粗排算术量|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for ds in DIMS:
      for mode in ['global_exact','local_16','local_32']:
        a=[r for r in rows if r['dataset']==ds and r['candidate_mode']==mode and r['eligible']]
        if not a:lines.append(f'|{ds}|{mode}|无达标配置|||||||||||');continue
        r=max(a,key=lambda v:(v['dimension_speedup'],v['index_compression_ratio'],-v['R'],v['final_recall']));best.append(r)
        lines.append(f"|{ds}|{mode}|{r['projection']}|{r['D_head']}|{r['top_c']}|{r['R']}|{r['stage1_recall_at10_R']:.5f}|{r['baseline_recall']:.5f}|{r['final_recall']:.5f}|{r['delta_recall']*100:.3f}|{r['dimension_speedup']:.2f}|{r['index_compression_ratio']:.2f}|{r['candidate_fraction_mean']:.3%}|{r['tail_flops_over_head_mean']:.3%}|")
    lines+=['','完整网格见ALL_POINTS.csv；delta=同候选原向量FP16 Recall−最终Recall。所有指标按全库精确cosine GT，另存路由覆盖、候选集内部Top10覆盖及同Top-R原FP16精排对照。','','global_exact由各簇保留128个粗排候选后合并，足以精确支持R≤128；local16/32会额外截断，不混为相同算法。理论D/D\'不包括选簇、旋转、Top-R、解码、精排与归并；候选占比<0.5%及尾部算术量<5%逐query检查，不宣称实际时间满足。','','FP16 head仍有舍入误差；原向量/残差PCA均使用base-only未中心化二阶矩。尾码按[-7,7]及实际保存的FP16 scale量化。压缩比按打包4bit模型计入分组补齐、scale、旋转和共同索引元数据，不是PyTorch离线进程显存。']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n');csv_write(root/'BEST_CONFIGS.csv',best)
    dump(root/'SUMMARY.json',dict(states=states,rows=len(rows),status='complete' if all(s=='complete' for s in states.values()) else 'partial',eligible_counts={ds:sum(r['eligible'] for r in rows if r['dataset']==ds) for ds in DIMS}))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['sift','t2i','laion']);ap.add_argument('--out-dir',default=str(ROOT/'V100/stpq/decoupled_feasibility'));ap.add_argument('--report',action='store_true');a=ap.parse_args()
    if a.report:report(a.out_dir)
    else:assert a.dataset;run(a)
