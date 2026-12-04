"""Approved SIFT-only fresh builds and fixed-index query ablation."""
import argparse
import gc
import hashlib
import json
import statistics as st
import time
from pathlib import Path
import numpy as np
import torch
from baseline.rabitq_comparison.common import ROOT, dump, digest
from . import codec, cuda_codec, partition, query

RUN = ROOT/'V100/emeans_avq/20261204_sift_v1'
CACHE = ROOT/'.cache/emeans_avq/20261204_sift_v1'
METHODS = ('fp16', 'pq', 'avq', 'avq_predecoded')


def fingerprint(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def setup():
    torch.set_num_threads(8); torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    CACHE.mkdir(parents=True, exist_ok=True)
    # Compile/initialize outside timing, including existing FP16/routing kernels.
    cuda_codec.extension(); query.extension()
    from baseline.query_kernels.routing import extension as routing_ext
    from baseline.query_quantization_ablation.kernel import extension as fp16_ext
    routing_ext(); fp16_ext('layout')
    partition.load_emeans()  # External module imports are outside build timing.
    torch.cuda.synchronize()


def data():
    prior = json.loads((ROOT/'V100/rabitq_comparison/20261124_quantization_sift_v1/DATA.json').read_text())
    path = Path(prior['base'])
    assert digest(path) == prior['files'][str(path)]
    x = np.fromfile(path, dtype='<f4', offset=8).reshape(1_000_000, 128)
    qp = ROOT/'.cache/rabitq_comparison/20261124_quantization_sift_v1/query_pairs.npy'
    q = np.load(qp)
    gtpath = ROOT/'.cache/anns_confirmed/SIFT_cosine_gt.npz'
    z = np.load(gtpath); meta = json.loads(str(z['metadata']))
    assert hashlib.sha256(x.tobytes()).hexdigest() == meta['base_sha256']
    assert hashlib.sha256(q.tobytes()).hexdigest() == meta['query_sha256']
    record = dict(base=str(path), query=str(qp), gt=str(gtpath), metadata=meta,
                  base_file_sha256=digest(path), query_file_sha256=digest(qp), gt_file_sha256=digest(gtpath))
    return torch.from_numpy(x).cuda(), torch.from_numpy(q).cuda(), torch.from_numpy(z['neighbors']).cuda(), record


def measured(fn):
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter(); value = fn(); torch.cuda.synchronize()
    record = dict(seconds=time.perf_counter()-start, before_active_bytes=before,
                  end_active_bytes=torch.cuda.memory_allocated(),
                  peak_active_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved())
    return value, record


def storage(idx):
    result = {}; seen = set()
    for name, t in vars(idx).items():
        if isinstance(t, torch.Tensor):
            key = t.untyped_storage().data_ptr()
            if key not in seen:
                result[name] = t.untyped_storage().nbytes(); seen.add(key)
    return result


def build(rep, path):
    setup(); x, q, gt, inputs = data(); del q, gt
    result = dict(status='running', repeat=rep, stages={}, methods={}, input=inputs,
                  torch=torch.__version__, device=torch.cuda.get_device_name(), start_epoch=time.time())
    dump(path, result)
    save = CACHE/f'build_{rep}'; save.mkdir(parents=True, exist_ok=True)
    try:
        output, result['stages']['coarse'] = measured(lambda: partition.fit(x))
        centers, labels, meta = output; del output
        result['emeans'] = meta
        result['partition_hashes'] = dict(centers=fingerprint(centers), labels=fingerprint(labels))
        count = torch.bincount(labels, minlength=2000)
        result['cluster_sizes'] = dict(min=int(count.min()), max=int(count.max()),
            empty=int((count==0).sum()), mean=float(count.float().mean()))
        torch.save(dict(centers=centers.cpu(), labels=labels.cpu()), save/'partition.pt')
        print('COARSE', rep, result['stages']['coarse']['seconds'], flush=True); dump(path, result)
        idx, stage = measured(lambda: query.prepare_index(x, centers, labels))
        result['methods']['fp16'] = dict(layout=stage, storage=storage(idx),
            total_seconds=result['stages']['coarse']['seconds']+stage['seconds'],
            peak_active_bytes=max(stage['peak_active_bytes'],result['stages']['coarse']['peak_active_bytes']))
        del idx
        residuals, result['stages']['residual'] = measured(lambda: x-centers.half().float()[labels])
        books, result['stages']['codebook'] = measured(lambda: codec.train_codebooks(residuals))
        result['codebook_hash'] = fingerprint(books)
        torch.save(books.cpu(),save/'codebooks.pt')
        print('CODEBOOK', rep, result['stages']['codebook']['seconds'], flush=True); dump(path,result)
        common_seconds = sum(s['seconds'] for s in result['stages'].values())
        common_peak = max(s['peak_active_bytes'] for s in result['stages'].values())
        for name in ('pq','avq'):
            codes, enc = measured(lambda: cuda_codec.encode(x,residuals,books,avq=name=='avq'))
            idx, layout = measured(lambda: query.prepare_index(x,centers,labels,codes=codes,books=books))
            result['methods'][name] = dict(encoding=enc,layout=layout,storage=storage(idx),
                total_seconds=common_seconds+enc['seconds']+layout['seconds'],
                peak_active_bytes=max(common_peak,enc['peak_active_bytes'],layout['peak_active_bytes']),
                codes_hash=fingerprint(codes))
            torch.save(codes.cpu(),save/f'{name}.pt'); del idx
            print('ENCODE', rep, name, enc['seconds'], flush=True); dump(path,result)
            if name=='avq':
                idx, layout = measured(lambda: query.prepare_index(x,centers,labels,codes=codes,books=books,predecode=True))
                result['methods']['avq_predecoded'] = dict(encoding=enc,layout=layout,storage=storage(idx),
                    total_seconds=common_seconds+enc['seconds']+layout['seconds'],
                    peak_active_bytes=max(common_peak,enc['peak_active_bytes'],layout['peak_active_bytes']))
                del idx
            del codes
        result.update(status='complete', cache=str(save))
    except BaseException as e:
        result.update(status='failed',error=repr(e)); raise
    finally:
        result['end_epoch']=time.time(); dump(path,result)


def measure_query(fn):
    for _ in range(2): value=fn()
    torch.cuda.synchronize(); groups=[]; gc.disable()
    try:
        for _ in range(3):
            torch.cuda.synchronize(); start=time.perf_counter()
            for _ in range(3): value=fn()
            torch.cuda.synchronize(); groups.append((time.perf_counter()-start)/3)
    finally:
        gc.enable()
    return value,groups


def quality(value,gt):
    ids,scores=value
    assert bool(((ids>=0)&(ids<1_000_000)).all()) and bool(torch.isfinite(scores).all())
    sorted_ids=ids.sort(1).values; assert bool((sorted_ids[:,1:]!=sorted_ids[:,:-1]).all())
    return dict(recall=float((ids[:,:,None]==gt[:,None,:10]).any(2).float().mean()),
                ids_sha256=fingerprint(ids), scores_sha256=fingerprint(scores))


def quality_audit(x,centers,labels,books,pq,avq,q):
    gen=torch.Generator(device=x.device).manual_seed(100)
    sample=torch.randperm(len(x),device=x.device,generator=gen)[:10000]
    xx=x[sample]; r=xx-centers.half().float()[labels[sample]]
    eta=codec.threshold_eta(xx,.2); values={}
    unit=xx.double()/xx.double().norm(dim=1,keepdim=True)
    for name,c in [('pq',pq[sample]),('avq',avq[sample])]:
        error=r.double()-codec.decode(c,books).double()
        obj=codec.objective(xx,r,c,books,eta)
        values[name]=dict(objective_mean=float(obj.mean()),
            reconstruction_mse=float(error.square().mean()),
            parallel_squared_mean=float((error*unit).sum(1).square().mean()),
            random_pair_ip_rmse=float((error*q.double()).sum(1).square().mean().sqrt()))
        if name=='pq': before=obj
        else: assert bool((obj<=before+1e-11).all())
    # Audit actual million-trained codebooks against independent slow encoding.
    small=sample[:128]; rr=x[small]-centers.half().float()[labels[small]]
    for name,c,flag in [('pq',pq,False),('avq',avq,True)]:
        ref,_=codec.encode(x[small],rr,books,avq=flag)
        assert torch.equal(ref,c[small]), f'{name}: full build sample differs from reference'
    values.update(sample_hash=fingerprint(sample),sample_size=len(sample),
        changed_vector_fraction=float((pq[sample]!=avq[sample]).any(1).float().mean()),
        changed_code_fraction=float((pq[sample]!=avq[sample]).float().mean()),
        sample_encoder_exact=True,objective_nonincreasing=True)
    return values


def queries(path):
    setup(); x,qq,gt,inputs=data(); save=CACHE/'build_0'
    part=torch.load(save/'partition.pt',weights_only=True,map_location='cuda')
    centers,labels=part['centers'],part['labels']
    books=torch.load(save/'codebooks.pt',weights_only=True,map_location='cuda')
    pq=torch.load(save/'pq.pt',weights_only=True,map_location='cuda')
    avq=torch.load(save/'avq.pt',weights_only=True,map_location='cuda')
    result=dict(status='running',input=inputs,full=[],memory=[],start_epoch=time.time(),
                partition_hashes=dict(centers=fingerprint(centers),labels=fingerprint(labels)))
    dump(path,result)
    try:
        result['encoding_audit']=quality_audit(x,centers,labels,books,pq,avq,qq)
        indexes={
            'fp16':query.prepare_index(x,centers,labels),
            'pq':query.prepare_index(x,centers,labels,codes=pq,books=books),
            'avq':query.prepare_index(x,centers,labels,codes=avq,books=books),
            'avq_predecoded':query.prepare_index(x,centers,labels,codes=avq,books=books,predecode=True)}
        result['storage']={name:storage(idx) for name,idx in indexes.items()}
        histpath=ROOT/'V100/index_build_optimization/20260922/SIFT.json'
        hist=json.loads(histpath.read_text())['methods']['cuda_cached_fused']['measurements']
        result['history_sha256']=digest(histpath)
        counts=torch.bincount(labels,minlength=len(centers))
        gtlabels=labels[gt.long()[:,:10]]
        del x,pq,avq,books,part; gc.collect(); torch.cuda.empty_cache()
        for batch in (1000,10000):
            q,g=qq[:batch],gt[:batch,:10]
            budgets=sorted({row['top_c'] for row in hist if row['batch_size']==batch})
            assert len(budgets)==25
            for pos,top_c in enumerate(budgets):
                order=list(METHODS) if pos%2 else list(reversed(METHODS))
                outputs={}; rows={}
                for name in order:
                    val,times=measure_query(lambda:query.search(indexes[name],q,top_c))
                    outputs[name]=val
                    rows[name]=dict(method=name,batch=batch,top_c=top_c,groups_s=times,
                                    initial_groups_s=list(times),**quality(val,g))
                assert all(torch.equal(a,b) for a,b in zip(outputs['avq'],outputs['avq_predecoded']))
                if any(max(row['groups_s'])/min(row['groups_s'])>1.08 for row in rows.values()):
                    for name in reversed(order):
                        val,times=measure_query(lambda:query.search(indexes[name],q,top_c))
                        assert all(torch.equal(a,b) for a,b in zip(val,outputs[name]))
                        rows[name]['groups_s']+=times
                        rows[name]['recheck']='timing_group_variation_over_8pct'
                # Same router/candidate set for all methods; GT coverage is quality ceiling.
                route=(q@centers.T).topk(top_c,dim=1).indices
                mask=torch.zeros(batch,len(centers),dtype=torch.bool,device='cuda').scatter_(1,route,True)
                coverage=float(mask.gather(1,gtlabels[:batch]).float().mean())
                scanned=counts[route].sum(1).float()
                for row in rows.values():
                    row.update(mean_s=st.mean(row['groups_s']),qps=batch/st.mean(row['groups_s']),
                        candidate_coverage=coverage,scanned_mean=float(scanned.mean()),
                        scanned_p95=float(torch.quantile(scanned,.95)),
                        avq_decode_ids_scores_exact=True)
                    result['full'].append(row)
                dump(path,result)
                print('QUERY',batch,top_c,[(m,round(rows[m]['qps']),round(rows[m]['recall'],6)) for m in METHODS],flush=True)
                del outputs,val,route,mask,scanned
            # Incremental allocator peak: all four resident indices are present.
            # Add this delta to individual storage for a logical per-route estimate.
            for name in METHODS:
                torch.cuda.synchronize();before=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
                val=query.search(indexes[name],q,max(budgets));torch.cuda.synchronize()
                result['memory'].append(dict(method=name,batch=batch,top_c=max(budgets),
                    added_peak_bytes=torch.cuda.max_memory_allocated()-before,
                    note='Incremental allocator peak in paired process; individual resident index stored separately.'))
                del val
        result['status']='complete'
    except BaseException as e:
        result.update(status='failed',error=repr(e));raise
    finally:
        result['end_epoch']=time.time();dump(path,result)


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['build','query'],required=True)
    p.add_argument('--repeat',type=int,default=0);a=p.parse_args()
    path=RUN/(f'build_{a.repeat}.json' if a.phase=='build' else 'query.json')
    if path.exists(): raise RuntimeError(f'Refuse overwrite: {path}')
    build(a.repeat,path) if a.phase=='build' else queries(path)


if __name__=='__main__':main()
