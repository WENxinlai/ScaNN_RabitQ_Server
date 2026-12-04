"""Phase 0 only: causal per-cluster pruning, pure torch, no production imports."""
import argparse, csv, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2]

def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)
def sha(x): return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def save_csv(p,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with open(p,'w') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def top(s,k=10):
    ii=torch.argsort(s,dim=-1,descending=True,stable=True)[...,:k]
    values=s.gather(-1,ii)
    if values.shape[-1]<k:
        values=F.pad(values,(0,k-values.shape[-1]),value=-torch.inf)
        ii=F.pad(ii,(0,k-ii.shape[-1]),value=0)
    return values,ii

def online(scores,ub,valid,k=10):
    """[A,Q,C]; each row is one independent cluster/query. No global threshold."""
    a,q,c=ub.shape
    best=torch.full((a,q,k),-torch.inf,device=scores.device)
    ids=torch.full((a,q,k),-1,dtype=torch.long,device=scores.device)
    keep=torch.zeros_like(ub,dtype=torch.bool)
    for begin in range(0,c,16):
        end=min(begin+16,c)
        hit=(ub[...,begin:end]>best[...,-1:]) & valid[None,:,begin:end]
        keep[...,begin:end]=hit
        values=scores[None,:,begin:end].expand(a,-1,-1).masked_fill(~hit,-torch.inf)
        si=torch.arange(begin,end,device=scores.device).expand(a,q,-1)
        both=torch.cat((best,values),-1); bi=torch.cat((ids,si),-1)
        best,order=top(both,k);ids=bi.gather(-1,order)
    return best,ids,keep

def quantize(r,bits):
    m=2**(bits-1)-.5
    scale=(r.abs().amax(-1).clamp_min(1e-8)/m)
    code=(r/scale[:,None]+2**(bits-1)).floor().clamp(0,2**bits-1)
    return ((code-m)*scale.half().float()[:,None]).half().float()

def selftest(device):
    torch.manual_seed(11)
    s=torch.randn(7,43,device=device);u=s[None].repeat(3,1,1)+.1
    v=torch.ones_like(s,dtype=torch.bool)
    b,i,m=online(s,u,v)
    ref,ri=top(s)
    assert torch.equal(b[0],ref) and torch.equal(i[0],ri)
    # Deliberately unsafe bounds: independent scalar causal oracle for every alpha/query.
    u=torch.randn(3,7,43,device=device)
    b,i,m=online(s,u,v)
    sn,un=s.cpu().numpy(),u.cpu().numpy()
    for a in range(3):
        for q in range(7):
            acc=[];mask=np.zeros(43,bool)
            for start in range(0,43,16):
                threshold=sorted(acc,reverse=True)[9][0] if len(acc)>=10 else -np.inf
                for j in range(start,min(start+16,43)):
                    if un[a,q,j]>threshold:mask[j]=True;acc.append((float(sn[q,j]),-j))
            expected=sorted(acc,reverse=True)[:10]
            assert np.array_equal(mask,m[a,q].cpu().numpy())
            assert np.array_equal([-t[1] for t in expected],i[a,q,:len(expected)].cpu().numpy())
    assert torch.all(quantize(torch.zeros(2,16,device=device),4).abs()<1e-7)
    return dict(status='passed',tests=['unpruned top10 equality','scalar causal online oracle','partial candidate tile','zero tail'])

def load(ds,custom):
    base=ROOT/f'.cache/index_build_comparison/20261118_formal_v1/{ds}/base.fbin'
    shape=tuple(np.fromfile(base,'<i4',count=2));x=np.fromfile(base,'<f4',offset=8).reshape(shape)
    if ds=='LAION':
        qp=ROOT/'.cache/anns_confirmed/LAION/run_20260914_final/query.npy'
        gp=qp.with_name('gt.npz')
        pp=ROOT/'.cache/partition_ablation/20261201_cpu_laion_v1/LAION/avq/partition.npz'
    else:
        run='20261124_quantization_sift_v1' if ds=='SIFT' else '20261124_quantization_v1'
        qp=ROOT/f'.cache/rabitq_comparison/{run}/query_pairs.npy'
        gp=ROOT/f'.cache/anns_confirmed/{ds}_cosine_gt.npz'
        pp=ROOT/('kmeans_cache_sift.pt' if ds=='SIFT' else 'kmeans_cache.pt')
    pp=Path(custom) if custom else pp
    if pp.suffix=='.npz':
        z=np.load(pp);c=z['centers'];l=z['labels'].astype('int64')
    else:
        z=torch.load(pp,map_location='cpu',mmap=True,weights_only=False)
        c=z['centers'].float().numpy().copy();l=z.get('assignments',z.get('labels')).long().numpy().copy();del z
    q=np.load(qp);g=np.load(gp);meta=json.loads(str(g['metadata']))
    assert sha(x)==meta['base_sha256'] and sha(q)==meta['query_sha256']
    assert shape[0]==1000000 and len(l)==len(x) and c.shape==(2000,shape[1])
    assert l.min()>=0 and l.max()<len(c)
    return x,q,g['neighbors'].astype('int64'),c,l,dict(base=str(base),query=str(qp),gt=str(gp),partition=str(pp),base_sha256=sha(x),query_sha256=sha(q),centers_sha256=sha(c),labels_sha256=sha(l),partition_origin='official CPU ScaNN AVQ' if ds=='LAION' else 'GPU anisotropic cache')

@torch.no_grad()
def run(args):
    device='cuda';torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    out=Path(args.out_dir)/args.dataset.upper();out.mkdir(parents=True,exist_ok=True)
    xn,qn,gn,cn,ln,manifest=load(args.dataset.upper(),args.index_cache)
    qn=qn[:max(args.batch_sizes)];gn=gn[:len(qn)]
    x,q,c,g=[torch.from_numpy(a).to(device) for a in (xn,qn,cn,gn)]
    lab=torch.from_numpy(ln).to(device);d=x.shape[1];D=(d+15)//16*16
    x=F.pad(x,(0,D-d));q=F.pad(q,(0,D-d));c=F.pad(c,(0,D-d))
    idx=np.random.default_rng(100).choice(len(x),min(args.pca_samples,len(x)),replace=False)
    r=x[idx]-c[lab[idx]];cov=r.double().T@r.double()/len(r)
    val,p=torch.linalg.eigh(cov);val=val.flip(0);p=p.flip(1).float();del r,cov
    rr=torch.empty_like(x)
    for start in range(0,len(x),16384):rr[start:start+16384]=(x[start:start+16384]-c[lab[start:start+16384]])@p
    qr=q@p;qh=qr.half().float();cs=q@c.T
    clusters=cs.topk(max(args.top_c),dim=1).indices
    ranks=np.full((len(c),len(q)),max(args.top_c),dtype=np.int16)
    cli=clusters.cpu().numpy()
    for j in range(cli.shape[1]):ranks[cli[:,j],np.arange(len(q))]=j
    order=np.argsort(ln,kind='stable');counts=np.bincount(ln,minlength=len(c));offset=np.r_[0,counts.cumsum()]
    manifest.update(config=vars(args),pca_sample_ids_sha256=sha(idx),pca_matrix_sha256=sha(p.cpu().numpy()),dimension=d,padded_dimension=D,torch=torch.__version__,gpu=torch.cuda.get_device_name(),cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dump(out/'MANIFEST.json',manifest)
    np.savez(out/'PCA.npz',eigenvalues=val.cpu().numpy(),rotation=p.cpu().numpy())
    # GT top1 scores recalculated in FP64, for query-level fixed-threshold ground truth.
    exact_max=(q.double()*x[g[:,0]].double()).sum(1).cpu().numpy()
    rows=[];start_time=time.monotonic();maxc=max(args.top_c);nq=len(q);A=len(args.alphas)
    # CPU stores local results, all searched clusters. No index/cache writes.
    baseline_s=np.full((nq,maxc,10),-np.inf,np.float32);baseline_i=np.full((nq,maxc,10),-1,np.int64)
    for d1 in args.d1_list:
      if d1>=D:continue
      for bits in args.tail_bits:
        checkpoint=out/f'd{d1}_b{bits}.json'
        if checkpoint.exists():rows+=json.loads(checkpoint.read_text());continue
        scales=rr[:,d1:].norm(dim=1).half().float();qnorm=qr[:,d1:].norm(dim=1)
        tail=torch.empty((len(x),D-d1),device=device)
        for st in range(0,len(x),16384):tail[st:st+16384]=quantize(rr[st:st+16384,d1:],bits)
        locs=np.full((A+1,nq,maxc,10),-np.inf,np.float32);loci=np.full((A+1,nq,maxc,10),-1,np.int64)
        predictions=np.zeros((A,2,nq,maxc),bool)
        # Raw numerators: pairs, kept pairs, group-candidates, kept union, tiles, skipped tiles,
        # exact-positive pairs, surviving exact positives, native UB violations.
        accum={};alpha=torch.tensor(args.alphas,device=device)[:,None,None]
        for cid in range(len(c)):
            qi=np.flatnonzero(ranks[cid]<maxc);xi=order[offset[cid]:offset[cid+1]]
            if not len(qi) or not len(xi):continue
            qi_t=torch.as_tensor(qi,device=device);xi_t=torch.as_tensor(xi,device=device)
            head=qh[qi_t,:d1]@rr[xi_t,:d1].half().float().T
            approx=cs[qi_t,cid,None]+head+qh[qi_t,d1:]@tail[xi_t].T
            exact=q[qi_t]@x[xi_t].T
            bound=cs[qi_t,cid,None]+head+alpha*qnorm[qi_t,None]*scales[xi_t][None,:]
            valid=torch.ones_like(approx,dtype=torch.bool)
            ss,ii,keep=online(approx,bound,valid)
            no_s,no_i=top(approx)
            rank=ranks[cid,qi]
            locs[:A,qi,rank]=ss.cpu().numpy();loci[:A,qi,rank]=xi[ii.cpu().numpy().clip(0)]
            locs[A,qi,rank]=no_s.cpu().numpy();loci[A,qi,rank]=xi[no_i.cpu().numpy()]
            bs,bi=top(q[qi_t].half().float()@x[xi_t].half().float().T)
            baseline_s[qi,rank]=bs.cpu().numpy();baseline_i[qi,rank]=xi[bi.cpu().numpy()]
            masks=[keep]+[bound>=tau for tau in args.dedup_tau]
            for ti,tau in enumerate(args.dedup_tau):
                predictions[:,ti,qi,rank]=(masks[ti+1] & (approx[None]>=tau)).any(-1).cpu().numpy()
            # Transfer boolean masks once; no estimated counts or subsampling.
            mask_np=[m.cpu().numpy() for m in masks]
            truth=[(exact>=tau).cpu().numpy() for tau in args.dedup_tau]
            violation=(bound<exact[None]).cpu().numpy()
            pc=qr[qi_t,0].cpu().numpy()
            for batch in args.batch_sizes:
              for tc in args.top_c:
                sel=np.flatnonzero((qi<batch)&(rank<tc))
                if not len(sel):continue
                for sort in args.query_sort:
                  ordered=sel if sort=='none' else sel[np.argsort(pc[sel],kind='stable')]
                  for mi,mask in enumerate(mask_np):
                    v=mask[:,ordered];ng=(len(ordered)+31)//32;nt=(len(xi)+15)//16
                    union=np.pad(v,((0,0),(0,ng*32-len(ordered)),(0,0))).reshape(A,ng,32,len(xi)).any(2)
                    empty=~np.pad(union,((0,0),(0,0),(0,nt*16-len(xi)))).reshape(A,ng,nt,16).any(-1)
                    tp=truth[mi-1][ordered] if mi else np.zeros((len(ordered),len(xi)),bool)
                    stats=np.stack([np.full(A,len(ordered)*len(xi)),v.sum((1,2)),np.full(A,ng*len(xi)),union.sum((1,2)),np.full(A,ng*nt),empty.sum((1,2)),np.full(A,tp.sum()),(v&tp[None]).sum((1,2)),violation[:,ordered].sum((1,2))],1)
                    key=(batch,tc,sort,mi)
                    if key not in accum:accum[key]=np.zeros((A,9),np.int64)
                    accum[key]+=stats
            if cid%100==0:
                dump(out/'PROGRESS.json',dict(status='running',d1=d1,tail_bits=bits,cluster=cid,clusters=len(c),completed_rows=len(rows),elapsed_s=time.monotonic()-start_time))
                print(args.dataset,d1,bits,cid,round(time.monotonic()-start_time,1),flush=True)
        def merged(si,ids,b,tc):
            si=si[:b,:tc].reshape(b,-1);ids=ids[:b,:tc].reshape(b,-1)
            byid=np.argsort(ids,axis=1,kind='stable');si=np.take_along_axis(si,byid,1);ids=np.take_along_axis(ids,byid,1)
            z=np.argsort(-si,axis=1,kind='stable')[:,:10]
            return np.take_along_axis(ids,z,1)
        def recall(ids,b):return float((ids[:,:,None]==gn[:b,None,:10]).any(-1).mean())
        quality={}
        for b in args.batch_sizes:
          for tc in args.top_c:
            bid=merged(baseline_s,baseline_i,b,tc);br=recall(bid,b)
            nr=recall(merged(locs[A],loci[A],b,tc),b)
            for ai in range(A):
                found=merged(locs[ai],loci[ai],b,tc)
                quality[b,tc,ai]=dict(baseline_recall=br,recall_at10=recall(found,b),no_prune_recall=nr,baseline_ids_retained=float((found[:,:,None]==bid[:,None]).any(-1).mean()))
        new=[]
        for (b,tc,sort,mi),a_stats in accum.items():
          for ai,stats in enumerate(a_stats):
            pairs,kept,gc,gu,tiles,skip,pos,poskeep,bad=map(int,stats)
            pp=kept/pairs;pu=gu/gc
            row=dict(dataset=args.dataset.upper(),batch=b,top_c=tc,D1=d1,alpha=args.alphas[ai],tail_bits=bits,query_sort=sort,mode='local_topk' if mi==0 else 'fixed_tau',tau='' if mi==0 else args.dedup_tau[mi-1],energy_ratio=float(val[:d1].sum()/val.sum()),p_pair=pp,p_cand_union=pu,p_tile_skip=skip/tiles,pair_count=pairs,pair_survivors=kept,group_candidate_count=gc,group_candidate_survivors=gu,tile_count=tiles,skipped_tiles=skip,exact_positive_pairs=pos,pruning_positive_pair_recall=poskeep/pos if pos else None,native_ub_violations=bad,flops_speedup_ideal=D/(d1+pp*(D-d1)),flops_speedup_gamma4=D/(d1+4*pp*(D-d1)),hbm_speedup=2*D/(2*d1+pu*(bits/8)*(D-d1)+4),hbm_speedup_native_dim=2*d/(2*d1+pu*(bits/8)*(D-d1)+4),bytes_per_vector=2*d1+(D-d1)*bits/8+4)
            if mi==0:
                row.update(quality[b,tc,ai]);row['delta_recall']=row['baseline_recall']-row['recall_at10']
                row['quality_pass']=row['delta_recall']<=.003+1e-12
                row['go']=row['quality_pass'] and pp<.15 and row['flops_speedup_ideal']>=2.2
            else:
                tau=args.dedup_tau[mi-1];pred=predictions[ai,mi-1,:b,:tc].any(-1);truthq=exact_max[:b]>=tau
                tp=int((pred&truthq).sum());positives=int(truthq.sum());predicted=int(pred.sum())
                row.update(exact_positive_queries=positives,predicted_positive_queries=predicted,duplicate_recall=tp/positives if positives else None,duplicate_precision=tp/predicted if predicted else None,false_positives=int((pred&~truthq).sum()),false_negatives=int((~pred&truthq).sum()))
            new.append(row)
        dump(checkpoint,new);rows+=new;save_csv(out/'ALL_POINTS.csv',rows)
        dump(out/'PROGRESS.json',dict(status='running',completed_rows=len(rows),elapsed_s=time.monotonic()-start_time))
        del tail,locs,loci,predictions
    save_csv(out/'ALL_POINTS.csv',rows)
    dump(out/'PROGRESS.json',dict(status='complete',rows=len(rows),elapsed_s=time.monotonic()-start_time))
    if not args.no_report:
        report(Path(args.out_dir))

def report(out):
    rows=[]
    for ds in ['SIFT','T2I','LAION']:
        for p in sorted((out/ds).glob('d*_b*.json')):rows+=json.loads(p.read_text())
    save_csv(out/'ALL_POINTS.csv',rows)
    lines=['# STPQ Phase 0 离线可行性结果','','完整口径与边界见 `baseline/stpq/README.md`。以下为固定候选、同分区 FP16 基线的比较；不代表实测 QPS。','','|数据集|batch|top_c|D1/alpha/bits|sort|Recall / FP16|delta(百分点)|p_pair|p_union|p_skip|FLOPs ideal / gamma4|HBM|Go|','|---|---:|---:|---|---|---|---:|---:|---:|---:|---|---:|---|']
    best=[]
    for ds in ['SIFT','T2I','LAION']:
      for b in [1000,10000]:
       for tc in [32,48,64]:
        valid=[r for r in rows if r['dataset']==ds and r['batch']==b and r['top_c']==tc and r['mode']=='local_topk' and r['quality_pass']]
        if not valid:lines.append(f'|{ds}|{b}|{tc}|无已完成的达标配置|||||||||');continue
        r=max(valid,key=lambda v:(v['flops_speedup_ideal'],v['hbm_speedup']));best.append(r)
        lines.append(f"|{ds}|{b}|{tc}|{r['D1']}/{r['alpha']}/{r['tail_bits']}|{r['query_sort']}|{r['recall_at10']:.5f} / {r['baseline_recall']:.5f}|{100*r['delta_recall']:.3f}|{r['p_pair']:.4f}|{r['p_cand_union']:.4f}|{r['p_tile_skip']:.4f}|{r['flops_speedup_ideal']:.2f} / {r['flops_speedup_gamma4']:.2f}|{r['hbm_speedup']:.2f}|{r['go']}|")
    states={ds:json.loads((out/ds/'PROGRESS.json').read_text()).get('status') if (out/ds/'PROGRESS.json').exists() else 'pending' for ds in ['SIFT','T2I','LAION']}
    complete=all(v=='complete' for v in states.values())
    go=all(any(r.get('go') and r['dataset']==ds and r['batch']==10000 for r in rows) for ds in ['T2I','LAION'])
    lines+=['',f'执行状态：{states}。',f"总体门控：{'GO' if go else 'NO-GO'}。" if complete else '总体门控：PENDING，尚未完成全部数据集。','', '固定阈值与 none/pc1 的全部统计见 ALL_POINTS.csv。无正例的去重召回率留空。alpha=1 浮点上界违反次数单列，未承诺严格零漏检。','', 'Phase 0 完成后停止；Phase 1/2 需用户另行确认。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n');save_csv(out/'BEST_LOCAL_TOPK.csv',best)
    dump(out/'SUMMARY.json',dict(states=states,status='complete' if complete else 'partial',gate=('GO' if go else 'NO-GO') if complete else 'PENDING',rows=len(rows)))

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['sift','t2i','laion']);p.add_argument('--index-cache')
    p.add_argument('--batch-sizes',nargs='+',type=int,default=[1000,10000]);p.add_argument('--d1-list',nargs='+',type=int,default=[16,32,48,64,96]);p.add_argument('--alphas',nargs='+',type=float,default=[1.,.8,.65,.5,.4]);p.add_argument('--tail-bits',nargs='+',type=int,default=[4,2]);p.add_argument('--top-c',nargs='+',type=int,default=[32,48,64]);p.add_argument('--dedup-tau',nargs='+',type=float,default=[.85,.95]);p.add_argument('--query-sort',nargs='+',choices=['none','pc1'],default=['none','pc1']);p.add_argument('--pca-samples',type=int,default=100000);p.add_argument('--out-dir',default=str(ROOT/'V100/stpq/phase0_feasibility'));p.add_argument('--self-test',action='store_true');p.add_argument('--report',action='store_true')
    p.add_argument('--no-report',action='store_true',help='Leave shared aggregate reporting to the supervising queue')
    a=p.parse_args()
    if a.self_test:
        result=selftest('cuda' if torch.cuda.is_available() else 'cpu');dump(Path(a.out_dir)/'CORRECTNESS.json',result);print(result);return
    if a.report:report(Path(a.out_dir));return
    assert a.dataset
    run(a)
if __name__=='__main__':main()
