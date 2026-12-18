"""Offline replay of the archived deployment scoring formula; no kernel benchmark."""
import gc
import torch
from .common import *
from .engine import Context,gpu,topk,dot

@torch.no_grad()
def run(ds):
    ctx=Context(ds,'deployment_replay');dims,bits,active=FROZEN[ds]
    rep=ctx.materialize(config(dims,bits,active,'deployment'))
    head,qh,bh,_=ctx.width_head(rep,sum(dims[:active]));_,ids=ctx.select_candidates(head,qh,bh)
    if ds=='GIST':
        out,sv=ctx.final_scores(rep,ids,bh,mode='direct_total')
        mode='FP32 head correction + direct beta_total'
    else:
        oo=[];vv=[];bd=(rep['bt'].float()-bh.float()).half()
        for st in range(0,len(ids),32):
            ii=gpu(ids[st:st+32]).long();safe=ii.clamp_min(0);row=ctx.inverse[safe].clamp_min(0);n,r=ii.shape
            score=(ctx.q[st:st+n,None,:]*ctx.c[ctx.labels[safe]]).sum(2)
            score+=(qh[st:st+n,None,:].float()*head[row].float()).sum(2)
            for qr,part in zip(rep['qr'][active:],rep['reps'][active:]):
                qs=qr[st:st+n,None,:].expand(-1,r,-1).reshape(n*r,-1)
                score+=dot(qs,part,row.flatten()).reshape(n,r)
            score+=bh[row].float()+bd[row].float()
            sv,si=topk(score.masked_fill(ii<0,-torch.inf),ii,10);oo.append(si.cpu().numpy());vv.append(sv.cpu().numpy())
        out,sv=np.concatenate(oo),np.concatenate(vv);mode='FP16 query/head Stage1 score + FP32 tail + FP16 beta_delta'
    rec=ctx.recall_metrics(ids,out,sv,ctx.dest/'PER_QUERY.csv')
    # Exact archived reference is read below; no parameter selection depends on it.
    report=ROOT/('V100/stpq/p1b_laion_sc_gpu/REPORT.md' if ds=='LAION' else 'V100/stpq/p1a_tri_tier_gpu/REPORT.md')
    dump(ctx.dest/'RESULT.json',dict(dataset=ds,mode=mode,**rec,source=str(report.relative_to(ROOT)),source_sha256=sha(report),
        note='Offline FP32 reduction replay; archived CUDA has different reduction order. This is not a new CUDA measurement.'))
    ctx.complete();print(ds,mode,rec['final_recall'],flush=True)

def main():
    configure()
    for ds in DS:
        if not (OUT/'deployment_replay'/ds/'COMPLETE.json').exists():run(ds)
        gc.collect();torch.cuda.empty_cache()
    dump(OUT/'deployment_replay/COMPLETE.json',dict(status='PASS',ended=time.time()))
if __name__=='__main__':main()
