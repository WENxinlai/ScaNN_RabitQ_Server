"""Confirmed LAION text-to-image cosine ANNS. Run through run_laion.sh for logging."""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
import traceback

import numpy as np
from benchmark_similarity_join import ROOT, load_base, normalize, fingerprint, write_json, OursBackend
from benchmark_anns_confirmed import Cagra, Ggnn, recall, measure
from laion_protocol import exact_topk, search_budgets, missing_targets


def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''): h.update(block)
    return h.hexdigest()


def provenance():
    files=['baseline/benchmark_laion.py','baseline/laion_protocol.py','baseline/run_laion.sh',
           'baseline/benchmark_anns_confirmed.py','baseline/benchmark_similarity_join.py',
           'integration_copy.py','scann_indexing.py','gemini_quantize.py']
    return dict(command=sys.argv,started_at_utc=datetime.now(timezone.utc).isoformat(),
                python=sys.executable,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                gpu_inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version','--format=csv'],text=True),
                git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                source_sha256={f:file_hash(ROOT/f) for f in files},
                environment={k:os.environ.get(k) for k in ['LD_LIBRARY_PATH','CUDA_HOME','TORCH_CUDA_ARCH_LIST','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','PYTHONPATH']})


def prepare(a,r):
    a.cache.mkdir(parents=True,exist_ok=True)
    if any((a.cache/f).exists() for f in ['base.npy','query.npy','gt.npz','manifest.json']):
        raise FileExistsError('Preparation requires a new cache directory; preserve earlier attempts')
    manifest=dict(dataset='LAION',direction='text_to_image',pairing='unverified',
                  source_provenance='No local download/embedding/GT generation metadata found',
                  excludes_self=False,normalization='float16 -> float32 -> row L2, NumPy',files={})
    arrays=[]
    for label,name,n in [('base','img_emb_0.npy',1000000),('query','text_emb_0.npy',10000)]:
        path=ROOT/'LAION'/name
        original=np.load(path,mmap_mode='r',allow_pickle=False)
        raw=load_base(path,n)
        info=dict(path=str(path),source_shape=list(original.shape),source_dtype=str(original.dtype),
                  selected_rows=[0,n],file_sha256=file_hash(path),selected_fp32_sha256=fingerprint(raw),
                  nonfinite_elements=int((~np.isfinite(raw)).sum()),zero_rows=int((np.linalg.norm(raw,axis=1)==0).sum()))
        data=normalize(raw); del raw
        info['normalized_sha256']=fingerprint(data)
        manifest['files'][label]=info
        np.save(a.cache/f'{label}.npy',data,allow_pickle=False)
        arrays.append(data)
        print(f'{label} prepared: {info}',flush=True)
    x,q=arrays
    assert x.shape==(1000000,512) and q.shape==(10000,512)
    write_json(a.cache/'manifest.json',manifest)
    r['data_manifest']=manifest; write_json(a.output,r)
    import torch
    torch.set_num_threads(8); torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    xb=torch.from_numpy(x).cuda(); qq=torch.from_numpy(q).cuda()
    torch.cuda.synchronize(); start=time.perf_counter()
    ids,scores=exact_topk(xb,qq)
    torch.cuda.synchronize()
    meta=dict(task='independent_query_anns',metric='cosine_normalized_ip',k=10,excludes_self=False,
              tf32=False,torch=torch.__version__,base_shape=list(x.shape),query_shape=list(q.shape),
              base_sha256=fingerprint(x),query_sha256=fingerprint(q),query_tile=128,base_tile=65536,
              gt_s=time.perf_counter()-start,provenance=provenance())
    sample=np.linspace(0,len(q)-1,32,dtype=np.int64)
    exact64,scores64=exact_topk(xb.double(),qq[sample].double())
    meta['fp64_check']=recall(ids[sample],exact64,len(x))
    meta['fp64_query_ids']=sample.tolist()
    meta['fp64_mismatch_rows']=sample[np.any(np.sort(ids[sample],axis=1)!=np.sort(exact64,axis=1),axis=1)].tolist()
    meta['fp64_top10_ids']=exact64.tolist(); meta['fp64_top10_scores']=scores64.tolist()
    legacy=np.load(ROOT/'LAION/knn_ground_truth0.npy',allow_pickle=False)
    meta['legacy_agreement']={str(b):recall(legacy[:b,:10],ids[:b],len(x)) for b in [1000,10000]}
    meta['legacy_file_sha256']=file_hash(ROOT/'LAION/knn_ground_truth0.npy')
    meta['neighbors_sha256']=fingerprint(ids)
    # Preserve GT and diagnostics even if the numerical cross-check needs attention.
    np.savez(a.cache/'gt.npz',neighbors=ids,scores=scores,metadata=json.dumps(meta))
    write_json(a.cache/'gt.json',meta)
    r['ground_truth']=meta; write_json(a.output,r)
    if meta['fp64_check']['recall_at_10']!=1:
        raise RuntimeError('FP64 mismatch: preserved GT needs boundary-score review before benchmarks')


def load_prepared(a):
    manifest=json.loads((a.cache/'manifest.json').read_text())
    x=np.load(a.cache/'base.npy',allow_pickle=False); q=np.load(a.cache/'query.npy',allow_pickle=False)
    with np.load(a.cache/'gt.npz',allow_pickle=False) as f:
        gt=f['neighbors']; meta=json.loads(str(f['metadata']))
    assert x.shape==(1000000,512) and q.shape==(10000,512) and gt.shape==(10000,10)
    for label,data in [('base',x),('query',q)]:
        assert fingerprint(data)==manifest['files'][label]['normalized_sha256']==meta[f'{label}_sha256']
    assert meta['fp64_check']['recall_at_10']==1 and meta['tf32'] is False and meta['excludes_self'] is False
    assert meta['neighbors_sha256']==fingerprint(gt)
    return x,q,gt,meta,manifest


def make_backend(a,x,q):
    backend=OursBackend(x,a) if a.algorithm=='ours' else Cagra(x,q) if a.algorithm=='cagra' else Ggnn(x,q)
    if a.algorithm=='cagra':
        ip=backend.module.IndexParams(**backend.params)
        actual={k:getattr(ip,k) for k in backend.params}
        for k in ['metric','graph_degree','intermediate_graph_degree','nn_descent_niter']:
            assert actual[k]==backend.params[k], (k,actual[k])
        builder_names={int(backend.module.IndexParams(build_algo=name).build_algo):name
                       for name in ['ivf_pq','nn_descent','iterative_cagra_search']}
        assert builder_names[int(actual['build_algo'])]=='nn_descent'
        backend.detail['builder_enum_names']=builder_names
        backend.detail['build_params_api_readback']=actual
        backend.detail['search_api']='algo=auto, min_iterations=0; requested budgets round-trip checked; actual iteration count not exposed'
    else:
        backend.detail['distance_api']='Euclidean' if a.algorithm=='ggnn' else 'quantized inner product'
    if a.algorithm=='ggnn':
        backend.version['ggnn_actual_source_commit']=subprocess.check_output(
            ['git','-C',str(ROOT/'.cache/similarity_join/ggnn-src'),'rev-parse','HEAD'],text=True).strip()
    module=backend.integration.module if a.algorithm=='ours' else backend.module if a.algorithm=='cagra' else backend.g
    module_path=Path(module.__file__)
    backend.version['module_path']=str(module_path)
    backend.version['module_sha256']=file_hash(module_path)
    return backend


def release(backend,method):
    if method!='ours': backend.release(); return
    for name in ['p','centers','codes','scales','norms','ids','assignments']: delattr(backend,name)
    gc.collect(); backend.sync()


def smoke(a,r):
    # Separate process, small validation index; never counted as a formal build.
    a.clusters=32; a.kmeans_iters=2
    x=normalize(load_base(ROOT/'LAION/img_emb_0.npy',8192))
    q=normalize(load_base(ROOT/'LAION/text_emb_0.npy',32))
    backend=make_backend(a,x,q); backend.build(); backend.sync()
    r.update(versions=backend.version,gpu=backend.device,build_details=backend.detail,checks=[])
    if a.algorithm=='ours':
        t=backend.torch
        for c in [1,8,32]:
            ids,values=backend.integration.full_pipeline_search_from_raw_queries(
                queries=t.from_numpy(q).cuda(),target_dim=backend.dim,rotation_matrix_half=backend.p,
                cluster_centers_rotated=backend.centers,codes_reordered=backend.codes,scales_reordered=backend.scales,
                norms_reordered=backend.norms,original_indices_reordered=backend.ids,
                primary_assignments=backend.assignments,top_c=c,target_k=10,num_clusters=a.clusters)
            backend.sync(); ids=ids.cpu().numpy()
            v=recall(ids,ids,len(x)); assert v['valid']; r['checks'].append(dict(top_c=c,**v))
            if c==a.clusters:
                rotated=t.from_numpy(q).cuda().half() @ backend.p
                coarse=(rotated @ backend.centers.T).float()
                bias=(rotated.sum(dim=1,keepdim=True)*127.5).half().float()
                ref=coarse[:,backend.assignments[backend.ids]] + backend.scales.float()[None,:] * (rotated.float() @ backend.codes.float().T-bias) * backend.norms.float()[None,:]
                ref_values,positions=ref.topk(10,dim=1)
                ref_ids=backend.ids[positions].cpu().numpy()
                score_error=float((values-ref_values).abs().max().item())
                r['quantized_reference_check']=dict(max_sorted_score_error=score_error,
                    top10_agreement=recall(ids,ref_ids,len(x)),tolerance=2e-4)
                assert score_error < 2e-4, r['quantized_reference_check']

    else:
        params=([dict(itopk_size=s,max_iterations=8,search_width=w) for s in [32,256,512,1024] for w in [1,2,4]]
                if a.algorithm=='cagra' else [dict(tau_query=t,max_iterations=i) for t,i in [(0.,1),(.6,400),(2.,8000)]])
        for p in params:
            ids=backend.search_fn(len(q),p)(); backend.sync(); ids=backend.host(ids)
            v=recall(ids,ids,len(x)); assert v['valid']; r['checks'].append(dict(params=p,**v))
    # Recall here is deliberately not an accuracy metric: only shape/ID validity.
    r['note']='Small API/512D ID validation only; not formal accuracy or performance data'


def benchmark(a,r):
    x,q,gt,meta,manifest=load_prepared(a)
    r.update(task='independent_query_anns',metric='cosine',base_shape=list(x.shape),query_shape=list(q.shape),
             base_sha256=meta['base_sha256'],query_sha256=meta['query_sha256'],ground_truth=meta,data_manifest=manifest,
             builds=[],measurements=[],timing=dict(warmups=2,groups=3,repeats_per_group=3,
                 statistic='arithmetic_mean',build_repeats=3,query_index='last independent build',output='GPU top10',
                 excludes=['file_IO','normalization','initial_H2D','D2H','recall','JIT','build_from_query_timing']))
    write_json(a.output,r)
    backend=make_backend(a,x,q)
    r.update(versions=backend.version,gpu=backend.device)
    for rep in range(3):
        backend.sync(); start=time.perf_counter(); backend.build(); backend.sync()
        r['builds'].append(dict(seconds=time.perf_counter()-start,details=dict(backend.detail)))
        write_json(a.output,r)
        print(f'{a.algorithm} build {rep+1}/3: {r["builds"][-1]["seconds"]:.6f}s',flush=True)
        if rep<2: release(backend,a.algorithm)
    r['build_mean_s']=statistics.mean(b['seconds'] for b in r['builds'])
    r['build_stdev_s']=statistics.stdev(b['seconds'] for b in r['builds'])
    write_json(a.output,r)
    if a.algorithm=='ours':
        t=backend.torch; qq=t.from_numpy(q).cuda(); gg=t.from_numpy(gt).cuda(); backend.sync()
    for batch in [1000,10000]:
        rows=[]
        if a.algorithm=='ours':
            stage_by_topc={}
            def budgets():
                for params,stage in search_budgets('ours',rows):
                    stage_by_topc[params['top_c']]=stage
                    yield params['top_c']
            folder=a.output.parent/(a.output.stem+f'_manual_batch{batch}')
            if folder.exists(): raise FileExistsError(folder)
            def save(data):
                i=len(data['topc'])-1; topc=data['topc'][i]
                row=dict(batch_size=batch,params=dict(top_c=topc),stage=stage_by_topc[topc],
                         recall_at_10=data['recall@10'][i],qps=data['qps'][i],seconds=data['avg_time_e2e_s'][i],
                         preprocess_s=data['avg_time_query_preprocess_s'][i],pipeline_s=data['avg_time_search_pipeline_s'][i],
                         preprocess_group_seconds=data['query_preprocess_group_times_s'][i],
                         pipeline_group_seconds=data['search_pipeline_group_times_s'][i],
                         **data['output_validation'][i],source=str(folder/'Ours.json'))
                rows.append(row); r['measurements'].append(row); write_json(a.output,r)
                if not row['valid']: raise RuntimeError('Invalid Ours output; saved diagnostic point')
            backend.integration.benchmark_qps_recall_cuda_manual(
                qq[:batch],backend.dim,backend.p,backend.centers,backend.codes,backend.scales,backend.norms,
                backend.ids,backend.assignments,gg[:batch],target_k=10,num_clusters=a.clusters,
                bench_topc=budgets(),M=3,N=3,output_dir=str(folder),result_callback=save)
        else:
            for params,stage in search_budgets(a.algorithm,rows):
                r['active_setting']=dict(batch_size=batch,params=params,stage=stage)
                write_json(a.output,r)
                fn=backend.search_fn(batch,params)
                try:
                    ids,groups=measure(fn,backend.sync); ids=backend.host(ids)
                except Exception as error:
                    if not any(token in str(error).lower() for token in ['out_of_memory','out of memory','bad_alloc']):
                        raise
                    failure=dict(r['active_setting'],error=repr(error),status='resource_limit',
                                 note='No QPS assigned; normal API allocation limit retained')
                    r.setdefault('failed_settings',[]).append(failure)
                    write_json(a.output,r)
                    print(f'Resource limit: {failure}',flush=True)
                    gc.collect(); backend.sync()
                    if not rows: raise
                    # Confirm the same index still produces valid results after allocator failure.
                    probe=backend.search_fn(batch,rows[-1]['params'])()
                    backend.sync(); probe=backend.host(probe)
                    failure['recovery_check']=recall(probe,gt[:batch],len(x))
                    if not failure['recovery_check']['valid']: raise RuntimeError('Index invalid after allocation failure')
                    write_json(a.output,r)
                    continue
                quality=recall(ids,gt[:batch],len(x))
                row=dict(batch_size=batch,params=params,stage=stage,seconds=statistics.mean(groups),
                         group_seconds=groups,qps=batch/statistics.mean(groups),
                         output_sha256=fingerprint(np.ascontiguousarray(ids)),**quality)
                rows.append(row); r['measurements'].append(row); write_json(a.output,r)
                print(f'{a.algorithm} B={batch} {params} recall={quality["recall_at_10"]:.5f} qps={row["qps"]:.0f}',flush=True)
                if not row['valid']: raise RuntimeError('Invalid graph output; saved diagnostic point')
        r.setdefault('coverage',{})[str(batch)]=dict(missing_near_targets=missing_targets(rows),
                min_recall=min(p['recall_at_10'] for p in rows),max_recall=max(p['recall_at_10'] for p in rows))
        write_json(a.output,r)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['prepare','smoke','benchmark'],required=True)
    p.add_argument('--algorithm',choices=['ours','cagra','ggnn'],default='ours')
    p.add_argument('--cache',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); a.clusters=2000; a.kmeans_iters=100; a.seed=100
    a.output.parent.mkdir(parents=True,exist_ok=True)
    # Exclusive reservation prevents accidental clobbering, including failed runs.
    with a.output.open('x') as f: json.dump(dict(status='starting',command=sys.argv),f)
    r=dict(status='running',protocol='LAION_user_confirmed_2026_09_14',mode=a.mode,algorithm=a.algorithm)
    def interrupted(signum,frame): raise InterruptedError(f'Signal {signum}')
    signal.signal(signal.SIGTERM,interrupted); signal.signal(signal.SIGINT,interrupted)
    try:
        r.update(provenance()); write_json(a.output,r)
        {'prepare':prepare,'smoke':smoke,'benchmark':benchmark}[a.mode](a,r)
        r['status']='complete'
    except BaseException as e:
        r.update(status='interrupted' if isinstance(e,(InterruptedError,KeyboardInterrupt)) else 'failed',
                 error=repr(e),traceback=traceback.format_exc())
        raise
    finally:
        r['finished_at_utc']=datetime.now(timezone.utc).isoformat(); write_json(a.output,r)


if __name__=='__main__': main()
