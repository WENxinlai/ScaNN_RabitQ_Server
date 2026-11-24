"""One dataset, two batch sizes, fixed index and full historical search grid."""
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
from baseline.query_kernels.routing import prepare
from .pipeline import build,query,original,backend,operands,metadata,scan,STAGES
from .validate import oracle


def tensor_hash(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def measure(fn):
    for _ in range(2): result=fn()
    torch.cuda.synchronize();groups=[];gc.disable()
    try:
        for _ in range(3):
            torch.cuda.synchronize();start=time.perf_counter()
            for _ in range(3): result=fn()
            torch.cuda.synchronize();groups.append((time.perf_counter()-start)/3)
    finally:gc.enable()
    return result,groups


def quality(result,gt,n):
    ids,scores=result
    assert ((ids>=0)&(ids<n)).all() and torch.isfinite(scores).all()
    ordered=ids.sort(1).values
    assert (ordered[:,1:]!=ordered[:,:-1]).all()
    recall=(ids[:,:,None]==gt[:,None,:]).any(2).float().mean()
    return dict(recall=float(recall),invalid_ids=0,duplicate_ids=0,
                ids_sha256=tensor_hash(ids),scores_sha256=tensor_hash(scores))


def storage(b,cached):
    size=lambda x:x.numel()*x.element_size()
    common={'sample_ids_i64':size(b.ids),'assignments_i64':size(b.assignments)}
    if cached:common['static_context']=b.context.allocated_bytes
    return {'fp16':dict(common,**{'vectors':size(b.raw),'centers':size(b.raw_centers)}),
            'quantized':dict(common,**{'codes':size(b.codes),'scales':size(b.scales),'norms':size(b.norms),
                                     'centers':size(b.centers),'rotation':size(b.p)})}


def diagnostic(b,q,gt,v,c,cached):
    # One actual quantized routing, shared exactly by both scan-only controls.
    qr=operands(b,q,'quantized');qh=operands(b,q,'fp16')
    cs,ci=(qr@b.centers.T).topk(c,dim=1)
    tasks=prepare(ci.int(),cs.float(),len(b.centers)); offsets,ids=metadata(b,cached)
    bias=(qr.sum(1,keepdim=True)*127.5).half()
    record=dict(top_c=c,batch=len(q),scan={},stages={})
    counts=b.context.counts
    visits=torch.bincount(ci.flatten(),minlength=len(counts))
    qt=32 if 'q32' in v else 64
    record['scanned_vectors_per_query_mean']=float(counts[ci].sum(1).float().mean())
    record['scanned_vector_query_pairs']=int((counts*visits).sum())
    record['code_bytes_logical']=int((counts*((visits+qt-1)//qt)).sum())*b.dim
    record['fp16_bytes_logical']=record['code_bytes_logical']*2
    record['byte_note']='Logical candidate loads before caching; not measured DRAM traffic.'
    for method,operand in [('quantized',qr),('fp16',qh)]:
        raw,groups=measure(lambda:scan(b,method,v,operand,offsets,ids,tasks,c,bias))
        scores,order=raw[0].topk(10,dim=1); result=(raw[1].gather(1,order),scores)
        record['scan'][method]=dict(groups_s=groups,mean_s=st.mean(groups),**quality(result,gt,len(b.ids)))
        # Instrumented kernel block-cycle sums cannot be interpreted as wall time.
        prof=scan(b,method,v,operand,offsets,ids,tasks,c,bias,profile=True)[2]
        record['scan'][method]['block_cycle_sums']=prof.sum(0).cpu().tolist()
        record['scan'][method]['cycle_note']='Independent diagnostic: load/conversion/prefetch, WMMA, scoring/top10/barrier, output; overlapped work, not additive wall-time shares.'
        events=[torch.cuda.Event(enable_timing=True) for _ in range(8)]
        elapsed=[]
        expected=query(b,q,method,v,c,cached)
        for _ in range(3):
            actual=query(b,q,method,v,c,cached,events=events);torch.cuda.synchronize()
            assert torch.equal(expected[0],actual[0]) and torch.equal(expected[1],actual[1])
            elapsed.append([events[j].elapsed_time(events[j+1])/1000 for j in range(7)])
        record['stages'][method]=dict(names=STAGES,groups_s=elapsed,
                    note='Independent CUDA stream intervals including host launch gaps; excluded from formal QPS.')
        # Allocation diagnostic after warming; both representations reside on GPU.
        del expected,actual,raw,result
        torch.cuda.synchronize();before=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
        result=query(b,q,method,v,c,cached);torch.cuda.synchronize()
        record['stages'][method]['query_increment_peak_bytes']=torch.cuda.max_memory_allocated()-before
        record['stages'][method]['reserved_bytes_in_paired_process']=torch.cuda.max_memory_reserved()
        del result
    return record


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['SIFT','T2I'],required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_grad_enabled(False);torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if a.output.exists():raise RuntimeError('Refuse to overwrite existing run')
    r=dict(status='running',dataset=a.dataset,full=[],diagnostics=[],prep={},validation=[],start_epoch=time.time())
    dump(a.output,r)
    try:
        run_name='20261124_quantization_sift_v1' if a.dataset=='SIFT' else '20261124_quantization_v1'
        old=ROOT/'V100/rabitq_comparison'/run_name;cache=ROOT/'.cache/rabitq_comparison'/run_name
        data=json.loads((old/'DATA.json').read_text());r['input']=data
        for path,h in data['files'].items():assert digest(path)==h,path
        n,d=data['n'],data['d'];assert n==1000000
        x=np.fromfile(data['base'],dtype='<f4',offset=8).reshape(n,d)
        q=np.load(cache/'query_pairs.npy')
        gtfile=ROOT/f'.cache/anns_confirmed/{a.dataset}_cosine_gt.npz';z=np.load(gtfile)
        meta=json.loads(str(z['metadata']));r['gt']=dict(metadata=meta,file_sha256=digest(gtfile))
        assert hashlib.sha256(x.tobytes()).hexdigest()==meta['base_sha256']
        assert hashlib.sha256(q.tobytes()).hexdigest()==meta['query_sha256']
        centers=np.fromfile(cache/'centers.f32',dtype='<f4').reshape(2000,d)
        labels=np.fromfile(cache/'labels.u32',dtype='<u4').astype(np.int64)
        x,c,l=[torch.from_numpy(v).cuda() for v in (x,centers,labels)]
        qq=torch.from_numpy(q).cuda();gt=torch.from_numpy(z['neighbors']).cuda()
        b=build(x,c,l);r['prep']=b.prep
        r['index_fingerprints']={k:tensor_hash(getattr(b,k)) for k in ('codes','scales','norms','p','ids','assignments','raw','raw_centers','centers')}
        del x,c,l;gc.collect();torch.cuda.empty_cache()
        histfile=ROOT/f'V100/index_build_optimization/20260922/{a.dataset}.json'
        hist=json.loads(histfile.read_text())['methods']['cuda_cached_fused']['measurements']
        r['history_sha256']=digest(histfile);r['torch']=torch.__version__;r['device']=torch.cuda.get_device_name()
        for batch in (1000,10000):
            q=qq[:batch];g=gt[:batch];v=backend(a.dataset,batch);cached=a.dataset=='SIFT'
            r.setdefault('storage',{})[batch]=storage(b,cached)
            budgets=sorted({row['top_c'] for row in hist if row['batch_size']==batch})
            diag=([20,40,80] if batch==1000 else [20,32,96]) if a.dataset=='SIFT' else [24,48,160]
            # Untimed independent FP16 reference on actual full index, 3 queries.
            fi,fs,fc=query(b,q[:3],'fp16',v,diag[0],cached,details=True)
            r['validation'].append(dict(batch=batch,**oracle(b,q[:3],fi,fs,fc)))
            for pos,topc in enumerate(budgets):
                methods=['fp16','quantized'] if pos%2 else ['quantized','fp16']
                rows={};results={}
                for method in methods:
                    fn=lambda:query(b,q,method,v,topc,cached)
                    result,groups=measure(fn);results[method]=result
                    rows[method]=dict(method=method,batch=batch,top_c=topc,backend=v,cached=cached,
                         initial_groups_s=groups,groups_s=list(groups),**quality(result,g,n))
                oi,os=original(b,q,v,topc,cached)
                assert torch.equal(oi,results['quantized'][0]) and torch.equal(os,results['quantized'][1])
                reason=[]
                if any(max(row['groups_s'])/min(row['groups_s'])>1.08 for row in rows.values()):reason.append('group_variation_over_8pct')
                if st.mean(rows['quantized']['groups_s'])>st.mean(rows['fp16']['groups_s']):reason.append('quantized_slower')
                if reason:
                    for method in reversed(methods):
                        result,groups=measure(lambda:query(b,q,method,v,topc,cached))
                        assert torch.equal(result[0],results[method][0]) and torch.equal(result[1],results[method][1])
                        rows[method]['groups_s']+=groups;rows[method]['recheck_reason']=reason
                # Native coarse routes may differ: report membership, not rank swaps.
                ci_q=query(b,q,'quantized',v,topc,cached,details=True)[2]
                ci_f=query(b,q,'fp16',v,topc,cached,details=True)[2]
                mask=torch.zeros(batch,2000,device='cuda',dtype=torch.bool).scatter_(1,ci_q.long(),True)
                changed=(~mask.gather(1,ci_f.long())).sum(1)
                route=dict(replaced_clusters=int(changed.sum()),rows_with_changed_membership=int((changed>0).sum()),total_query_clusters=batch*topc)
                for row in rows.values():
                    row.update(mean_s=st.mean(row['groups_s']),qps=batch/st.mean(row['groups_s']),
                               production_quantized_equal=True,routing_difference=route)
                    r['full'].append(row)
                dump(a.output,r)
                print('FULL',a.dataset,batch,topc,[(m,round(rows[m]['qps']),round(rows[m]['recall'],5)) for m in methods],flush=True)
                del oi,os,results,ci_q,ci_f,mask,changed
            for topc in diag:
                r['diagnostics'].append(diagnostic(b,q,g,v,topc,cached));dump(a.output,r)
                print('DIAGNOSTIC',a.dataset,batch,topc,flush=True)
        r['status']='complete'
    except BaseException as exc:
        r.update(status='failed',error=repr(exc));raise
    finally:
        r['end_epoch']=time.time();dump(a.output,r)


if __name__=='__main__':main()
