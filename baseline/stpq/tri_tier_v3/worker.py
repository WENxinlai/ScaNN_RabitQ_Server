import argparse
import gc
import json
import time
import numpy as np
import torch
from .common import *
from .build import build
from .api import search,extension

def progress(ds,stage,**kw):
    row=dict(dataset=ds,stage=stage,**kw);dump(OUT/ds/'PROGRESS.json',row);print(json.dumps(row),flush=True)

@torch.no_grad()
def score_audit(idx,q,extra,mode):
    ci=extra['candidates'].long();hs=extra['head_scores'];fs=extra['rerank_scores'];qr=extra['qr'];dh=idx['dh'];dm=idx['mid'].shape[1];df=idx['far'].shape[1]*2
    max_error=0.;sse=0.;count=0
    for st in range(0,len(q),32):
        rows=ci[st:st+32];valid=rows>=0;safe=rows.clamp_min(0);qq=qr[st:st+32,None,:]
        result=hs[st:st+32].clone()
        if mode:result-=idx['beta_head'][safe].float()
        if mode==2:result+=((qq[:,:,:dh]-qq[:,:,:dh].half().float())*idx['head'][safe].float()).sum(-1)
        result+=((idx['mid'][safe].float()-127.5)*qq[:,:,dh:dh+dm]).sum(-1)*idx['scale_mid'][safe]
        packed=idx['far'][safe];u=torch.stack((packed&15,packed>>4),dim=-1).flatten(-2).float()-7.5
        result+=(u*qq[:,:,dh+dm:]).sum(-1)*idx['scale_far'][safe]
        result+=idx['beta_aux'][safe].float();error=(result-fs[st:st+32])[valid].double()
        assert torch.isfinite(error).all();max_error=max(max_error,float(error.abs().max()));sse+=float(error.square().sum());count+=error.numel()
    assert max_error<1e-5
    return dict(max_abs_score_error=max_error,score_rmse=(sse/count)**.5,candidate_scores=count)

@torch.no_grad()
def run(ds):
    configure();extension();idx,q,gt,ref=build(ds);h,m,f,tc,r,lk=CONFIG[ds]
    modes=[];selected=None;mode_ids={};offline=ref['offline_recall']['final_recall10'];offline_hits=ref['offline_recall']['final_gt_hits'];denominator=len(q)*10
    for mode in (0,1,2):
        idx['beta_aux']=(ref['delta_sorted_cpu'] if mode==0 else ref['total_beta_sorted_cpu']).cuda()
        ids,out,extra=search(idx,q,tc,r,lk,mode,details=True)
        got=ids.cpu().numpy();hits=int(np.any(got[:,:,None]==gt[:,None,:],axis=2).sum());rec=hits/denominator
        difference=(hits-offline_hits)*100/denominator;oracle=score_audit(idx,q,extra,mode)
        assert array_sha(extra['clusters'].cpu().numpy())==ref['offline_recall']['route_sha256']
        physical=extra['candidates'].long();valid=physical>=0
        cand=idx['mapping'][idx['originals'][physical.clamp_min(0)].long()].masked_fill(~valid,-1).cpu().numpy()
        coverage=float(np.any(cand[:,:,None]==gt[:,None,:],axis=1).mean())
        row=dict(mode=mode,mode_name=['FP16 beta_delta','direct FP16 beta_total cancellation','direct cancellation + FP32 head-query correction'][mode],
            recall10=rec,offline_recall10=offline,delta_vs_offline_pp=difference,within_002pp=abs(difference)<=.02,
            stage1_coverage=coverage,candidates_sha256=array_sha(cand),top10_sha256=array_sha(got),**oracle)
        modes.append(row);mode_ids[mode]=got
        if mode==0 and row['within_002pp']:selected=0
        progress(ds,'correctness',**row)
        del ids,out,extra,physical,cand;gc.collect();torch.cuda.empty_cache()
    if selected is None:
        assert modes[2]['within_002pp'],'Permitted FP32 head correction still failed 0.02 pp gate'
        selected=2
    # Direct-vs-delta arithmetic precision audit; both use the same coarse candidates.
    bh=idx['beta_head'].cpu().float();bt=ref['total_beta_sorted_cpu'].float();bd=ref['delta_sorted_cpu'].float()
    bias_error=bh+bd-bt
    correctness=dict(status='pass',selected_mode=selected,modes=modes,
        beta_cancellation_max_abs_error=float(bias_error.abs().max()),beta_cancellation_rmse=float(bias_error.double().square().mean().sqrt()),
        delta_vs_direct_changed_query_top10_sets=int((np.sort(mode_ids[0],1)!=np.sort(mode_ids[1],1)).any(1).sum()),
        selected_mode_reason='Requested delta formula passed' if selected==0 else 'Requested delta failed; user-approved equal-storage head correction applied')
    idx['beta_aux']=(ref['delta_sorted_cpu'] if selected==0 else ref['total_beta_sorted_cpu']).cuda()
    inv=tensor_inventory(idx);assert sum(inv.values())==json.loads((OUT/ds/'INDEX_AUDIT.json').read_text())['resident_bytes']
    correctness['selected_resident_tensor_bytes']=inv;dump(OUT/ds/'CORRECTNESS.json',correctness)
    del mode_ids,ref,bh,bt,bd,bias_error;gc.collect();torch.cuda.empty_cache()
    raw=[]
    for direction,grid in (('forward',TCS),('reverse',TCS[::-1])):
        for budget in grid:
            for _ in range(2):search(idx,q,budget,r,lk,selected)
            torch.cuda.synchronize()
            times=[]
            for group in range(3):
                start=time.perf_counter()
                for _ in range(3):search(idx,q,budget,r,lk,selected)
                torch.cuda.synchronize();times.append((time.perf_counter()-start)/3)
            ids,_,_=search(idx,q,budget,r,lk,selected);rec=recall(ids.cpu().numpy(),gt)
            for group,seconds in enumerate(times):raw.append(dict(dataset=ds,method='v3',batch=len(q),top_c=budget,direction=direction,group=group,calls=3,seconds=seconds,recall=rec,mode=selected))
            write_csv(OUT/ds/'RAW.csv',raw);progress(ds,'benchmark',direction=direction,top_c=budget,recall=rec,qps=len(q)/float(np.median(times)))
            del ids
    # Separate event diagnostics, never mixed into end-to-end wall-clock samples.
    stage_raw=[]
    for beta_on in (True,False):
        for _ in range(2):search(idx,q,tc,r,lk,selected,use_beta=beta_on)
        for rep in range(9):
            _,_,ex=search(idx,q,tc,r,lk,selected,diagnose=True,use_beta=beta_on)
            stage_raw += [dict(dataset=ds,top_c=tc,R=r,local_k=lk,beta_head_enabled=beta_on,rep=rep,stage=stage,milliseconds=ms) for stage,ms in ex['ms'].items()]
    write_csv(OUT/ds/'STAGE_RAW.csv',stage_raw)
    dump(OUT/ds/'COMPLETE.json',dict(status='pass',query_points=13,raw_groups=len(raw),timed_calls=len(raw)*3,
        selected_mode=selected,correctness_pass=True,source_hashes=sources()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',choices=DATASETS);run(p.parse_args().dataset)
