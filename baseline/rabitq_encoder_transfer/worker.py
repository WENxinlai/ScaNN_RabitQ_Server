"""Four representations on one fixed partition, paired complete query timings."""
import argparse
import gc
import hashlib
import json
import statistics as st
import time
from pathlib import Path
import numpy as np
import torch
from baseline.rabitq_comparison.common import ROOT,dump,digest
from baseline.query_quantization_ablation.pipeline import build as tcr_build,query,original,backend,operands,metadata,scan,STAGES
from baseline.query_quantization_ablation.worker import measure,quality,storage,tensor_hash
from baseline.query_quantization_ablation.validate import oracle as fp16_oracle
from baseline.query_kernels.routing import prepare
from .adapter import build as cuvs_build,native
from .validate import audit_encoder,oracle
from .compile import CACHE

METHODS=['fp16','tcr','cuvs_slow','cuvs_fast']
def kind(m):return 'fp16' if m=='fp16' else 'quantized'

def fingerprint(b,raw=False):
    return {k:tensor_hash(getattr(b,k)) for k in (('raw','raw_centers','ids') if raw else ('codes','scales','norms','p','centers','ids'))}

def random_error(aux,x,c,l,q,sample):
    take=lambda t:t.cpu().numpy().astype(np.float64)
    P=take(aux['p']);xx=take(x[sample]);cc=take(c[l[sample]]);qq=take(q[:len(sample)])
    pad=lambda v:np.pad(v,((0,0),(0,len(P)-v.shape[1])))
    y=take(aux['codes'][sample])-127.5
    est=np.sum(cc*qq,1)+take(aux['scales'][sample])*take(aux['norms'][sample])*np.sum(y*(pad(qq)@P),1)
    err=est-np.sum(xx*qq,1)
    return dict(ip_rmse=float(np.sqrt(np.mean(err**2))),note='Our adapted IP estimator, FP64 arithmetic with FP32 native factors; random pairs, not ANN Recall or native cuVS L2 estimator.')

def diagnostic(bs,q,gt,v,topc,cached):
    ref=bs['tcr'];qr=operands(ref,q,'quantized')
    ci=(qr@ref.centers.T).topk(topc,dim=1).indices
    rec=dict(batch=len(q),top_c=topc,common_clusters_sha256=tensor_hash(ci),scan={},stages={})
    counts=ref.context.counts
    rec['scanned_vectors_per_query_mean']=float(counts[ci].sum(1).float().mean())
    for m in METHODS:
        b=bs[m];typ=kind(m);operand=operands(b,q,typ)
        allscores=operand@(b.raw_centers if m=='fp16' else b.centers).T
        scores=allscores.gather(1,ci)
        tasks=prepare(ci.int(),scores.float(),len(b.centers));offsets,ids=metadata(b,cached)
        bias=(operand.sum(1,keepdim=True)*127.5).half() if m!='fp16' else b.dummy
        raw,groups=measure(lambda:scan(b,typ,v,operand,offsets,ids,tasks,topc,bias))
        fs,order=raw[0].topk(10,dim=1);result=raw[1].gather(1,order),fs
        rec['scan'][m]=dict(groups_s=groups,mean_s=st.mean(groups),**quality(result,gt,len(b.ids)))
        # Allocation and stage diagnostics are outside every formal measurement.
        events=[torch.cuda.Event(enable_timing=True) for _ in range(8)];elapsed=[]
        expected=query(b,q,typ,v,topc,cached)
        for _ in range(3):
            actual=query(b,q,typ,v,topc,cached,events=events);torch.cuda.synchronize()
            assert torch.equal(actual[0],expected[0]) and torch.equal(actual[1],expected[1])
            elapsed.append([events[j].elapsed_time(events[j+1])/1000 for j in range(7)])
        rec['stages'][m]=dict(names=STAGES,groups_s=elapsed,note='Native routing; CUDA stream intervals, independent of formal QPS.')
    return rec

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['SIFT','T2I'],required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_grad_enabled(False);torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False
    if a.output.exists():raise RuntimeError('Refuse overwrite')
    r=dict(status='running',dataset=a.dataset,start_epoch=time.time(),full=[],diagnostics=[],preparations=[],validation=[])
    dump(a.output,r)
    try:
        run='20261124_quantization_sift_v1' if a.dataset=='SIFT' else '20261124_quantization_v1'
        cache=ROOT/'.cache/rabitq_comparison'/run;data=json.loads((ROOT/'V100/rabitq_comparison'/run/'DATA.json').read_text());r['input']=data
        for path,h in data['files'].items():assert digest(path)==h
        n,d=data['n'],data['d'];assert n==1000000
        xx=np.fromfile(data['base'],dtype='<f4',offset=8).reshape(n,d);qq=np.load(cache/'query_pairs.npy')
        gtfile=ROOT/f'.cache/anns_confirmed/{a.dataset}_cosine_gt.npz';z=np.load(gtfile);meta=json.loads(str(z['metadata']))
        assert hashlib.sha256(xx.tobytes()).hexdigest()==meta['base_sha256']
        assert hashlib.sha256(qq.tobytes()).hexdigest()==meta['query_sha256']
        r['gt']=dict(metadata=meta,file_sha256=digest(gtfile))
        cc=np.fromfile(cache/'centers.f32',dtype='<f4').reshape(2000,d);ll=np.fromfile(cache/'labels.u32',dtype='<u4').astype(np.int64)
        x,c,l=[torch.from_numpy(v).cuda() for v in (xx,cc,ll)];qall=torch.from_numpy(qq).cuda();gt=torch.from_numpy(z['neighbors']).cuda()
        sample=torch.from_numpy(np.fromfile(cache/'sample_ids.u32',dtype='<u4').astype(np.int64)).cuda()
        # Warm imported CUDA library, handles and native allocator before timing.
        wl=torch.arange(1024,device='cuda')%17;native(x[:1024].contiguous(),c[:17].contiguous(),wl,False)
        bs={}
        for rep in range(3):
            b=tcr_build(x,c,l)
            prep=dict(rep=rep,shared=dict(order_s=b.prep['shared_order_s'],context_s=b.prep['context_s']),
                      methods={'fp16':dict(representation_s=b.prep['fp16_representation_s']),
                               'tcr':dict(representation_s=b.prep['quantized_representation_s'])},audits={})
            for m in ('fp16','tcr'):
                prep['methods'][m]['ready_s']=prep['methods'][m]['representation_s']+sum(prep['shared'].values())
                prep['methods'][m]['fingerprint']=fingerprint(b,m=='fp16')
            if rep==0:bs.update(fp16=b,tcr=b)
            for m in ('cuvs_slow','cuvs_fast'):
                cb,aux=cuvs_build(b,x,c,m=='cuvs_fast')
                prep['methods'][m]=dict(representation_s=cb.prep['total_s'],ready_s=cb.prep['total_s']+sum(prep['shared'].values()),
                      stages=cb.prep,fingerprint=fingerprint(cb))
                prep['audits'][m]=dict(**audit_encoder(aux,x,c,l,sample),random_pair=random_error(aux,x,c,l,qall,sample))
                assert torch.isfinite(cb.scales).all() and torch.isfinite(cb.norms).all()
                assert (cb.scales>=0).all() and (cb.norms>=0).all()
                # Save sampled codes and parameters for every native draw (public t is stochastic).
                saved=CACHE/f'{a.dataset}_{m}_{rep}.npz'
                np.savez_compressed(saved,ids=sample.cpu().numpy(),p=aux['p'].cpu().numpy(),
                    codes=aux['codes'][sample].cpu().numpy(),factors=aux['factors'][sample].cpu().numpy(),
                    scales=aux['scales'][sample].cpu().numpy(),norms=aux['norms'][sample].cpu().numpy())
                prep['audits'][m]['sample_archive']=dict(path=str(saved),sha256=digest(saved))
                if rep==0:bs[m]=cb
                del cb,aux
            r['preparations'].append(prep);dump(a.output,r)
            if rep>0:del b
            gc.collect();torch.cuda.empty_cache()
            print('PREP',a.dataset,rep,{m:round(v['ready_s'],4) for m,v in prep['methods'].items()},flush=True)
        r['fixed_index_selection']='First fresh preparation for every method; no quality-based selection'
        histfile=ROOT/f'V100/index_build_optimization/20260922/{a.dataset}.json'
        hist=json.loads(histfile.read_text())['methods']['cuda_cached_fused']['measurements'];r['history_sha256']=digest(histfile)
        r['torch']=torch.__version__;r['gpu']=torch.cuda.get_device_name()
        for batch in (1000,10000):
            q=qall[:batch];g=gt[:batch];v=backend(a.dataset,batch);cached=a.dataset=='SIFT'
            r.setdefault('storage',{})[batch]={m:storage(bs[m],cached)['fp16' if m=='fp16' else 'quantized'] for m in METHODS}
            budgets=sorted({row['top_c'] for row in hist if row['batch_size']==batch});assert len(budgets)==25
            diag=([20,40,80] if batch==1000 else [20,32,96]) if a.dataset=='SIFT' else [24,48,160]
            for m in METHODS:
                ids,scores,ci=query(bs[m],q[:3],kind(m),v,diag[0],cached,details=True)
                validate=fp16_oracle if m=='fp16' else oracle
                r['validation'].append(dict(method=m,batch=batch,**validate(bs[m],q[:3],ids,scores,ci)))
            for pos,topc in enumerate(budgets):
                order=METHODS[pos%4:]+METHODS[:pos%4];rows={};results={}
                for m in order:
                    result,groups=measure(lambda:query(bs[m],q,kind(m),v,topc,cached));results[m]=result
                    rows[m]=dict(method=m,batch=batch,top_c=topc,backend=v,cached=cached,initial_groups_s=groups,
                        groups_s=list(groups),**quality(result,g,n))
                    if m!='fp16':
                        oi,os=original(bs[m],q,v,topc,cached)
                        assert torch.equal(oi,result[0]) and torch.equal(os,result[1])
                        rows[m]['production_equal']=True
                reasons=[]
                if any(max(vv['groups_s'])/min(vv['groups_s'])>1.08 for vv in rows.values()):reasons.append('variation_over_8pct')
                if any(st.mean(rows[m]['groups_s'])>st.mean(rows['fp16']['groups_s']) for m in METHODS[1:]):reasons.append('quantized_slower')
                if reasons:
                    for m in reversed(order):
                        result,groups=measure(lambda:query(bs[m],q,kind(m),v,topc,cached))
                        assert torch.equal(result[0],results[m][0]) and torch.equal(result[1],results[m][1])
                        rows[m]['groups_s']+=groups;rows[m]['recheck_reason']=reasons
                reference=query(bs['tcr'],q,'quantized',v,topc,cached,details=True)[2]
                mask=torch.zeros(batch,2000,device='cuda',dtype=torch.bool).scatter_(1,reference.long(),True)
                for m in METHODS:
                    ci=query(bs[m],q,kind(m),v,topc,cached,details=True)[2]
                    changed=(~mask.gather(1,ci.long())).sum(1)
                    rows[m].update(mean_s=st.mean(rows[m]['groups_s']),qps=batch/st.mean(rows[m]['groups_s']),
                         routing_vs_tcr=dict(replaced_clusters=int(changed.sum()),rows_changed=int((changed>0).sum()),total=batch*topc))
                    r['full'].append(rows[m])
                dump(a.output,r)
                print('FULL',a.dataset,batch,topc,[(m,round(rows[m]['qps']),round(rows[m]['recall'],5)) for m in METHODS],flush=True)
                del results,mask,reference,oi,os
            for topc in diag:
                r['diagnostics'].append(diagnostic(bs,q,g,v,topc,cached));dump(a.output,r)
                print('DIAGNOSTIC',a.dataset,batch,topc,flush=True)
        r['status']='complete'
    except BaseException as exc:r.update(status='failed',error=repr(exc));raise
    finally:r['end_epoch']=time.time();dump(a.output,r)
if __name__=='__main__':main()
