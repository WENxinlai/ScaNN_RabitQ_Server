"""Validated single-GPU static cross-dataset dedup; see PROTOCOL.md."""
import argparse,gc,hashlib,json,os,sys,time,traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from benchmark_cross_dataset_dedup import load_data,sha,exact_cosine_top1_gpu
from benchmark_similarity_join import OursBackend
from cross_stages import native_cluster,cross_pairwise,filter_native
ROOT=Path('/home/lwx')
THRESHOLDS={'T2I':[.5,.6,.7,.8,.9,.95,.98], 'SIFT':[.85,.9,.95,.98,.99], 'LAION':[.3,.4,.5,.6,.9,.95,.98,.99]}

def save(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(path)

def metrics(pred,truth):
    tp=int((pred&truth).sum());fp=int((pred&~truth).sum());fn=int((~pred&truth).sum());tn=int((~pred&~truth).sum())
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else None,
        recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if truth.any() else None,
        jaccard=tp/(tp+fp+fn) if tp+fp+fn else None,agreement=(tp+tn)/len(pred),
        no_gt_positives=not bool(truth.any()),removed_count=int(pred.sum()))

def build_ours(base,clusters,iters):
    a=SimpleNamespace(seed=100,clusters=clusters,kmeans_iters=iters,index_backend='cuda_batched',quantize_backend='fused',index_options={})
    return OursBackend(base,a)

def ours_search(b,q,top_c,k):
    score=[];witness=[]
    for start in range(0,len(q),1000):
        qq=q[start:start+1000]
        ids,_=b.integration.full_pipeline_search_from_raw_queries(qq,b.dim,b.p,b.centers,b.codes,b.scales,b.norms,b.ids,b.assignments,top_c=top_c,target_k=k,num_clusters=b.args.clusters)
        if bool(((ids<0)|(ids>=len(b.x))).any()):raise ValueError('Invalid candidate IDs')
        # Original FP32 vectors, not approximate/quantized scores.
        v=(b.x[ids]*qq[:,None,:]).sum(-1)
        best,pos=v.max(1);score.append(best);witness.append(ids.gather(1,pos[:,None]).squeeze(1))
    return torch.cat(score),torch.cat(witness)

def warmup(method,dim):
    rng=np.random.default_rng(100);x=rng.normal(size=(2048,dim)).astype('f4');x/=np.linalg.norm(x,axis=1,keepdims=True)
    if method=='ours':
        b=build_ours(x,16,2);b.build(); q=torch.from_numpy(x[:32]).cuda();s,w=ours_search(b,q,16,100)
    else:
        xb=torch.from_numpy(x).cuda();q=xb[:32];b,l,ql=native_cluster(xb,q,16,2,100);s,w=cross_pairwise(xb,q,l,ql,16)
    torch.cuda.synchronize()
    assert bool(torch.isfinite(s).all()) and bool((s>.999).all())
    del b,q,s,w
    gc.collect();torch.cuda.empty_cache()

def audit_gt(name,x,q,ids,scores):
    p=ROOT/'.cache/anns_confirmed'/f'{name}_cosine_gt.npz'
    if name=='LAION':p=ROOT/'.cache/anns_confirmed/LAION/run_20260914_final/gt.npz'
    out={}
    if p.exists():
        with np.load(p) as f:
            meta=json.loads(str(f['metadata']))
            assert sha(x)==meta['base_sha256'] and sha(q)==meta['query_sha256'], 'Input differs from confirmed ANNS arrays'
            out={'confirmed_anns_hash_match':True,'gt_top1_id_agreement':float(np.mean(ids==f['neighbors'][:,0])),'cached_anns_path':str(p)}
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=list(THRESHOLDS),required=True);p.add_argument('--method',choices=['ours','nemo'],required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False
    from loguru import logger
    logger.remove() # native per-cluster metrics still collected by stages
    base_n,query_n,k,iters,reps=(2048,64,16,2,1) if a.smoke else (1000000,10000,2000,100,3)
    x,q=load_data(a.dataset,base_n,query_n)
    cache=ROOT/'.cache/semantic_dedup'/f'{a.dataset}_validated_{base_n}_{query_n}_cosine.npz'
    ids,oracle=exact_cosine_top1_gpu(x,q,cache)
    oracle=np.einsum('ij,ij->i',q,x[ids],dtype=np.float32)
    bh,qh=sha(x),sha(q)
    audit={} if a.smoke else audit_gt(a.dataset,x,q,ids,oracle)
    record=dict(schema_version=2,status='running',method='Ours' if a.method=='ours' else 'NeMo cross-dataset adapter',dataset=a.dataset,
        base_shape=list(x.shape),query_shape=list(q.shape),base_sha256=bh,query_sha256=qh,gt_audit=audit,
        gt='Exhaustive cosine FP32 top1; witness score recomputed FP32',oracle_score_range=[float(oracle.min()),float(oracle.max())],
        thresholds=THRESHOLDS[a.dataset],parameters=dict(clusters=k,kmeans_iters=iters,seed=100,top_c=k if a.method=='ours' else 1,return_k=100 if a.method=='ours' else None),
        command=sys.argv,git_commit=os.popen('git rev-parse HEAD').read().strip(),source_sha256={},runs=[],
        gpu_inventory=os.popen('nvidia-smi --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv').read(),
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),timing='read+normalize+H2D+fresh build+search/exact verify+D2H+score write+native filter+retained embedding write; imports/JIT/GT/audits excluded',
        baseline_scope='native NeMo KMeans setup and Identify/Removal stages; custom cross-only pairwise and single-process orchestration; not stock self-dedup workflow')
    import nemo_curator,inspect
    from cross_stages import KMeansReadFitWriteStage,IdentifyDuplicatesStage,TextDuplicatesRemovalStage
    record['versions']=dict(nemo=nemo_curator.__version__,torch=torch.__version__,numpy=np.__version__,python=sys.version)
    files=[Path(__file__),ROOT/'baseline/benchmark_cross_dataset_dedup.py',ROOT/'baseline/nemo_adapter/cross_stages.py',ROOT/'scann_indexing.py',ROOT/'gemini_quantize.py',ROOT/'integration_copy.py',ROOT/'baseline/benchmark_similarity_join.py']
    files += [ROOT/'baseline/index_build_kernels'/n for n in ['optimized.py','ops.cu','quantize.py']]
    files += [Path(inspect.getfile(c)) for c in [KMeansReadFitWriteStage,IdentifyDuplicatesStage,TextDuplicatesRemovalStage]]
    for f in files:record['source_sha256'][str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
    save(a.output,record)
    del x,q;gc.collect()
    warmup(a.method,record['base_shape'][1])
    try:
        for rep in range(reps):
            folder=ROOT/'.cache/semantic_dedup'/a.output.parent.name/f'{a.dataset}_{a.method}_{rep}'
            folder.mkdir(parents=True,exist_ok=False)
            torch.cuda.synchronize();t0=time.perf_counter()
            x,q=load_data(a.dataset,base_n,query_n);read_s=time.perf_counter()-t0
            ts=time.perf_counter()
            if a.method=='ours':b=build_ours(x,k,iters);xb=b.x
            else:xb=torch.from_numpy(x).cuda()
            qq=torch.from_numpy(q).cuda();torch.cuda.synchronize();transfer_s=time.perf_counter()-ts
            ts=time.perf_counter()
            if a.method=='ours':b.build()
            else:b,l,ql=native_cluster(xb,qq,k,iters,100)
            torch.cuda.synchronize();build_s=time.perf_counter()-ts
            ts=time.perf_counter()
            if a.method=='ours':scores,witness=ours_search(b,qq,k,100)
            else:
                scores,witness=cross_pairwise(xb,qq,l,ql,k)
                # Same original-vector final score convention for both methods.
                valid=witness>=0
                scores[valid]=(xb[witness[valid]]*qq[valid]).sum(1)
            torch.cuda.synchronize();search_s=time.perf_counter()-ts
            ts=time.perf_counter();sn,wn=scores.cpu().numpy(),witness.cpu().numpy();torch.cuda.synchronize();d2h_s=time.perf_counter()-ts
            ts=time.perf_counter();sf=folder/'scores.parquet'
            pd.DataFrame({'id':np.arange(len(q)),'cosine_sim_score':sn,'witness':wn}).to_parquet(sf,index=False)
            score_write_s=time.perf_counter()-ts;prefix_s=time.perf_counter()-t0
            rows=[];decisions=[]
            for tau in THRESHOLDS[a.dataset]:
                ts=time.perf_counter();deleted,retained=filter_native(sf,q,tau,folder/f'tau_{tau}')
                filter_s=time.perf_counter()-ts
                rows.append(dict(threshold=tau,filter_write_s=filter_s,e2e_s=prefix_s+filter_s))
                decisions.append((deleted,retained))
            actual_wall=time.perf_counter()-t0
            # Audits/GT comparisons start after every timed stage.
            assert sha(x)==bh and sha(q)==qh
            assert np.isfinite(sn).all() and ((wn>=0)&(wn<len(x))).all()
            ref=np.einsum('ij,ij->i',q,x[wn],dtype=np.float32)
            assert np.max(np.abs(ref-sn))<2e-6
            excess=float(np.max(sn-oracle));assert excess<2e-6,(a.dataset,excess)
            for row,(deleted,retained) in zip(rows,decisions):
                tau=row['threshold'];pred=sn>=tau;truth=oracle>=tau
                assert np.array_equal(np.sort(deleted),np.flatnonzero(pred))
                assert np.array_equal(retained,np.flatnonzero(~pred))
                row.update(metrics(pred,truth))
            raw=a.output.parent/f'{a.dataset}_{a.method}_rep{rep}_scores.csv'
            pd.DataFrame({'query_id':np.arange(len(q)),'score':sn,'witness':wn,'oracle_score':oracle,'oracle_witness':ids}).to_csv(raw,index=False)
            rr=dict(repeat=rep,read_normalize_s=read_s,transfer_s=transfer_s,build_s=build_s,search_verify_s=search_s,d2h_s=d2h_s,score_write_s=score_write_s,shared_prefix_s=prefix_s,all_threshold_wall_s=actual_wall,thresholds=rows,raw_scores=str(raw),score_gt_max_excess=excess,outputs=str(folder))
            record['runs'].append(rr);save(a.output,record)
            print(a.dataset,a.method,rep,'prefix',round(prefix_s,3),'build',round(build_s,3),'search',round(search_s,3),flush=True)
            del b,xb,qq,scores,witness,x,q
            if a.method=='nemo':del l,ql
            gc.collect();torch.cuda.empty_cache()
        record['status']='complete';save(a.output,record)
    except BaseException as e:
        record.update(status='failed',error=repr(e));save(a.output,record);raise
if __name__=='__main__':main()
