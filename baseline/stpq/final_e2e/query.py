"""Fresh complete builds and fixed-index, forward/reverse query measurements."""
import argparse
import numpy as np
import torch
from .common import *
from .partition import run as partition, audit
from baseline.stpq import cuda_v2, baselines_cuda as controls
from baseline.stpq.build_decoupled import build as build_stpq


def mode(ds,method):
    return 'rabitq' if method=='original' else ('fp16' if ds=='SIFT' or method=='fp16' else 'stpq')
def parameters(ds):return dict(LAION=(256,128,32),GIST=(160,64,16),COHERE=(192,128,32),OPENAI=(256,64,32))[ds]

@torch.no_grad()
def build(x,ds,method):
    pm='full_scann' if method=='original' else ('emeans' if method=='emeans' else 'spherical_f1')
    clean();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    z=partition(x,pm,ds);c,l=z['centers'],z['labels'];meta=z['metadata'];del z
    # Trainer resets its own peak once; retain that peak for the complete build.
    part_peak=meta.get('peak_active_bytes',0)
    if mode(ds,method)=='stpq':idx,prep=build_stpq(x,c,l,parameters(ds)[0])
    else:idx,ps=controls.build(x,c,l,mode(ds,method));idx['ds']=ds;prep={'layout_quantization_s':ps}
    torch.cuda.synchronize();total=time.perf_counter()-start
    m=dict(total_build_s=total,partition=meta,preparation=prep,
           peak_active_bytes=max(part_peak,torch.cuda.max_memory_allocated()),
           resident_bytes=resident(idx),total_resident_bytes=sum(resident(idx).values()),
           centers_sha=sha(c.cpu().numpy()),labels_sha=sha(l.cpu().numpy()))
    return idx,c,l,m

def search(idx,q,tc,ds,method,diag=False,details=False):
    md=mode(ds,method)
    if md=='stpq':
        _,r,lk=parameters(ds)
        return cuda_v2.search(idx,q,tc,r,lk,diagnose=diag,details=details)
    if md=='fp16' and ds!='SIFT':return cuda_v2.full_search(idx,q,tc)
    return controls.search(idx,q,tc)

@torch.no_grad()
def quality(idx,q,ds,method):
    from baseline.stpq.decoupled_feasibility import select
    qq=q[:64];ids,ss,extra=search(idx,qq,32,ds,method,details=True)
    check_ids(ids.cpu().numpy(),len(idx['originals']))
    if mode(ds,method)!='stpq':return dict(valid_ids=True,reference='existing verified FP16/RaBitQ kernels')
    cand=extra['candidates'];valid=cand>=0;safe=cand.clamp_min(0).long();qr=(qq@idx['p']).half()
    decoded=(idx['tail'][safe].float()*idx['scales'][safe].float().repeat_interleave(32,-1)).half()
    score=(decoded.float()*qr[:,None,idx['dh']:].float()).sum(-1)+extra['head_scores']
    score.masked_fill_(~valid,-torch.inf);orig=idx['originals'][safe].long().masked_fill(~valid,-1)
    rs,ri=select(score,orig,10)
    same=torch.equal(ri.sort(1).values,ids.sort(1).values);err=float((rs-ss).abs().max())
    assert same and err<3e-5,(same,err)
    return dict(torch_tail_ids_equal=same,max_score_error=err,queries=len(qq))

@torch.no_grad()
def main(ds,method):
    configure();dest=OUT/'query'/ds/method;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'RESULT.json').exists():return
    if ds=='SIFT' and method=='fp16':
        dump(dest/'RESULT.json',dict(status='alias',shared_result='../ours/RESULT.json',reason='Identical spherical partition and FP16 fallback; no duplicate benchmark'))
        return
    if method=='original' and DIMS[ds]>1024:
        raise RuntimeError('Pre-STPQ original full-D RaBitQ scanner supports <=1024D; 1536D q32 shared memory exceeds V100 capacity. No silent backend/algorithm change.')
    xn,qn,gt,_,_,manifest=load(ds);x=torch.from_numpy(np.array(xn,copy=True)).cuda()
    cuda_v2.extension()
    from baseline.stpq.rabitq_quantization import load_extension
    load_extension()
    if method=='original' and DIMS[ds]>512:controls.large('rabitq')
    warm,c,l,_=build(x,ds,method)
    q=torch.from_numpy(np.array(qn,copy=True)).cuda();search(warm,q[:1000],4,ds,method);del warm,c,l,q;clean()
    records=[];rows=[];audits=[];diagnostics=[]
    cp=CACHE/'query'/ds/method;cp.mkdir(parents=True,exist_ok=True)
    for trial in range(3):
        dump(dest/'PROGRESS.json',dict(status='build',trial=trial,pid=os.getpid()))
        idx,c,l,meta=build(x,ds,method);records.append(meta)
        np.savez(cp/f'trial{trial}.npz',centers=c.cpu().numpy(),labels=l.cpu().numpy())
        del c,l
        # Full FP16 performance must use exactly the first Ours partition.
        if method=='fp16' and trial==0:
            paired=np.load(CACHE/'query'/ds/'ours/trial0.npz')
            del idx;clean()
            c=torch.as_tensor(paired['centers'],device='cuda');l=torch.as_tensor(paired['labels'],device='cuda')
            idx,_=controls.build(x,c,l,'fp16');idx['ds']=ds
            meta['query_partition_source']=str(CACHE/'query'/ds/'ours/trial0.npz')
            meta['query_resident_bytes']=resident(idx);del c,l
        q=torch.from_numpy(np.array(qn,copy=True)).cuda()
        qa=quality(idx,q,ds,method);audits.append(dict(trial=trial,**qa))
        if trial==0:
            for batch in batches(ds):
                qq=q[:batch]
                for direction,grid in [('forward',TCS),('reverse',TCS[::-1])]:
                    for tc in grid:
                        dump(dest/'PROGRESS.json',dict(status='query',batch=batch,top_c=tc,direction=direction,pid=os.getpid()))
                        ts=timing(lambda:search(idx,qq,tc,ds,method))
                        ids,_,_=search(idx,qq,tc,ds,method);ni=ids.cpu().numpy();check_ids(ni,len(x))
                        rows.append(dict(dataset=ds,method=method,batch=batch,top_c=tc,direction=direction,merge_backend=("fused" if tc<=1024 else "unfused_capacity_fallback") if mode(ds,method)=="stpq" else "control",recall=recall(ni,gt[:batch]),seconds=float(np.mean(ts)),trials_s=ts))
                        dump(dest/'POINTS.json',rows)
                # Separate events from formal QPS; fused merge/rerank stays one stage.
                good=[r for r in rows if r['batch']==batch and r['recall']>=(.9 if ds=='GIST' else .95)]
                budgets={64}
                if good:
                    grouped={tc:np.mean([r['seconds'] for r in good if r['top_c']==tc]) for tc in {r['top_c'] for r in good}}
                    budgets.add(min(grouped,key=grouped.get))
                for tc in sorted(budgets):
                    refids,refs,_=search(idx,qq,tc,ds,method)
                    samples=[]
                    for _ in range(3):
                        if mode(ds,method)=='stpq':
                            di,ss,ex=search(idx,qq,tc,ds,method,diag=True);ms=ex['ms']
                        else:
                            from .diagnostics import control_stages
                            di,ss,ms=control_stages(idx,qq,tc,mode(ds,method)=='fp16' and ds!='SIFT')
                        assert torch.equal(di,refids) and torch.equal(ss,refs),'diagnostic replay mismatch'
                        samples.append(ms)
                    diagnostics.append(dict(batch=batch,top_c=tc,**{k:float(np.mean([z[k] for z in samples])) for k in samples[0]}))
                del refids,refs,di,ss
            del qq,ids
        else:
            ids,_,_=search(idx,q[:1000],64,ds,method)
            audits[-1]['representative_recall']=recall(ids.cpu().numpy(),gt[:1000])
            del ids
        del idx,q;clean()
        dump(dest/'BUILDS.json',records)
    agg=[]
    for batch in batches(ds):
        for tc in TCS:
            pair=[r for r in rows if r['batch']==batch and r['top_c']==tc];assert len(pair)==2
            sec=float(np.mean([t for r in pair for t in r['trials_s']]))
            agg.append(dict(dataset=ds,method=method,batch=batch,top_c=tc,merge_backend=pair[0]["merge_backend"],recall=float(np.mean([r['recall'] for r in pair])),seconds=sec,qps=batch/sec))
    csv_write(dest/'POINTS.csv',agg);csv_write(dest/'STAGES.csv',diagnostics)
    dump(dest/'RESULT.json',dict(status='complete',dataset=ds,method=method,manifest=manifest,builds=records,points=agg,raw=rows,audits=audits,diagnostics=diagnostics,gpu=os.getenv('CUDA_VISIBLE_DEVICES')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('method');a=p.parse_args();main(a.dataset,a.method)
