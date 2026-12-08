import argparse
import gc
import os
import time
import numpy as np
import torch
from .common import *
from .codec import build,Estimator,assign,pq
from baseline.stpq.fixed_cuvs_partition.native import Native


def gpu(a):return torch.from_numpy(np.array(a)).cuda()


def ground_truth(ds):
    configure();base,queries,oldgt=inputs(ds);_,_,hashes=partition(ds)
    x=gpu(base);q=gpu(queries);ids=[];scores=[]
    for s in range(0,len(q),128):
        qq=q[s:s+128];best=torch.full((len(qq),100),-torch.inf,device='cuda');bi=torch.zeros_like(best,dtype=torch.long)
        for st in range(0,len(x),65536):
            score=qq@x[st:st+65536].T;v,i=score.topk(100,dim=1)
            vals=torch.cat([best,v],1);ii=torch.cat([bi,i+st],1)
            best,at=vals.topk(100,dim=1);bi=ii.gather(1,at)
        ids.append(bi.cpu().numpy());scores.append(best.cpu().numpy())
        print('GT',ds,s+len(qq),'/',len(q),flush=True)
    ids=np.concatenate(ids);scores=np.concatenate(scores)
    # Existing GT10 can differ at exact/numerical ties; report overlap, audit membership scores.
    overlap=float(np.any(np.asarray(oldgt)[:,:10,None]==ids[:,:10][:,None,:],axis=2).mean())
    rng=np.random.default_rng(100);qi=rng.integers(len(q),size=100000,dtype=np.int64);di=rng.integers(len(x),size=100000,dtype=np.int64)
    audit=[]
    for j in np.linspace(0,len(q)-1,8,dtype=int):
        exact=(x.double()@q[j].double()).topk(100)
        got=torch.from_numpy(ids[j]).cuda();sv=(x[got].double()*q[j].double()).sum(1)
        excess=max(0.,exact.values[-1].item()-sv.min().item())
        assert excess<2e-6,excess
        audit.append(dict(query=int(j),fp64_boundary_excess=excess))
    path=CACHE/ds;path.mkdir(parents=True,exist_ok=True)
    np.savez(path/'pairs.npz',gt=ids,gt_scores=scores,random_query=qi,random_db=di)
    dump(OUT/'ground_truth'/ds/'RESULT.json',dict(status='complete',dataset=ds,shape=list(ids.shape),
         algorithm='exhaustive FP32 GEMM + Top100 merge, TF32 off; 8 query full-db FP64 checks',
         legacy_top10_overlap=overlap,fp64_checks=audit,pairs_file=str(path/'pairs.npz'),pairs_file_sha=file_sha(path/'pairs.npz'),
         pair_hashes={k:array_sha(v) for k,v in dict(gt=ids,random_query=qi,random_db=di).items()},**hashes))


def quality(ds,method,rep,idx,mapping,zeros,c,l,x,q,dest):
    pairs=np.load(CACHE/ds/'pairs.npz');ref=json.loads((OUT/'ground_truth'/ds/'RESULT.json').read_text())
    assert file_sha(CACHE/ds/'pairs.npz')==ref['pairs_file_sha']
    est=Estimator(idx,mapping,zeros,c,l,len(x),x.shape[1],method);rows=[];metrics={}
    groups=[('random',pairs['random_query'],pairs['random_db']),
            ('neighbor',np.repeat(np.arange(len(q)),100),pairs['gt'].reshape(-1))]
    for kind,qi,di in groups:
        ss=0.;hs=0.;count=0
        for st in range(0,len(qi),2048):
            a=torch.from_numpy(qi[st:st+2048].copy()).cuda();b=torch.from_numpy(di[st:st+2048].copy()).cuda()
            truth=(q[a]*x[b]).sum(1);pred,head=est.score(q[a],b)
            assert torch.isfinite(pred).all()
            err=(pred.double()-truth.double()).square().sum().item()
            h=None if head is None else (head.double()-truth.double()).square().sum().item()
            rows.append(dict(dataset=ds,method=NAMES[method],trial=rep,pair_kind=kind,start=st,count=len(a),squared_error_sum=err,head_squared_error_sum=h))
            ss+=err;hs+=h or 0;count+=len(a)
        metrics[kind+'_rmse']=(ss/count)**.5
        if method=='ours':metrics[kind+'_head_rmse']=(hs/count)**.5
    csv_write(dest/f'ERROR_BLOCKS_{rep}.csv',rows)
    return metrics


def benchmark(ds,method):
    configure();base,queries,_=inputs(ds);cc,ll,hashes=partition(ds)
    x=gpu(base);c=gpu(cc);l=gpu(ll).long();dest=OUT/'runs'/ds/method;dest.mkdir(parents=True,exist_ok=True)
    dump(dest/'INPUTS.json',dict(dataset=ds,method=NAMES[method],base_shape=list(x.shape),**hashes))
    trials=[];windows=[];inventory=[]
    # Warm-up is a full fresh quantization, discarded before all formal builds.
    idx,mapping,zeros,_=build(x,c,l,method,CONFIG[ds][1])
    if isinstance(idx,Native):idx.close()
    del idx,mapping,zeros;clean()
    for rep in range(3):
        torch.cuda.reset_peak_memory_stats();active_before=torch.cuda.memory_allocated()
        start=time.monotonic();idx,mapping,zeros,times=build(x,c,l,method,CONFIG[ds][1]);end=time.monotonic()
        active_peak=torch.cuda.max_memory_allocated()
        window=dict(trial=rep,start_monotonic=start,end_monotonic=end,pid=os.getpid())
        windows.append(window);dump(dest/'WINDOWS.json',windows)
        if isinstance(idx,Native):
            assert torch.equal(idx.labels().long(),l[mapping])
            inv=idx.inventory()
        else:inv=[dict(name=k,bytes=v,kind='index') for k,v in tensor_inventory(idx).items()]
        inv+=[dict(name='physical_to_original',bytes=mapping.numel()*mapping.element_size(),kind='index'),
              dict(name='zero_ids',bytes=zeros.numel()*zeros.element_size(),kind='index')]
        inventory.extend(dict(dataset=ds,method=NAMES[method],trial=rep,**r) for r in inv)
        resident=sum(r['bytes'] for r in inv if r['kind']=='index')/2**20
        workspace=sum(r['bytes'] for r in inv if r['kind']!='index')/2**20
        q=gpu(queries)
        metrics=quality(ds,method,rep,idx,mapping,zeros,c,l,x,q,dest)
        trials.append(dict(dataset=ds,method=NAMES[method],method_key=method,**times,**metrics,
             resident_mib=resident,retained_workspace_mib=workspace,torch_active_peak_mib=active_peak/2**20,
             torch_active_before_mib=active_before/2**20,zero_rows=len(zeros),**window))
        csv_write(dest/'TRIALS.csv',trials);csv_write(dest/'INVENTORY.csv',inventory)
        print('trial complete',ds,method,rep,times,metrics,flush=True)
        if isinstance(idx,Native):idx.close()
        del idx,mapping,zeros,q;clean()
    dump(dest/'RESULT.json',dict(status='complete',dataset=ds,method=NAMES[method],trials=3,**hashes))


def smoke():
    configure();rows=[]
    for d,dh in [(512,256),(768,192),(960,160)]:
        torch.manual_seed(100);x=torch.nn.functional.normalize(torch.randn(1024,d,device='cuda'),dim=1)
        c=x[:8].clone();l=torch.arange(len(x),device='cuda')%8
        # Nonempty clusters, realistic normalized residuals, includes exact zero residuals.
        for method in METHODS:
            if method=='pq':
                idx,times=pq(x,c,l,rounds=2,train_size=512);mapping=torch.arange(len(x),device='cuda');zeros=mapping[:0]
            else:idx,mapping,zeros,times=build(x,c,l,method,dh)
            est=Estimator(idx,mapping,zeros,c,l,len(x),d,method)
            db=torch.arange(100,device='cuda');q=x[db];score,head=est.score(q,db)
            assert torch.isfinite(score).all(),(method,score)
            if isinstance(idx,Native):
                error=(score-q.square().sum(1)).abs().max().item()
                assert error<3e-5,(method,error)
                assert torch.equal(idx.labels().long(),l)
            elif method=='pq':
                zz=(x[:13]-c[l[:13]]).reshape(13,d//4,4).transpose(0,1)
                b=idx['books'];brute=(zz[:,:,None,:]-b[:,None,:,:]).square().sum(3).argmin(2)
                assert torch.equal(assign(zz,b),brute)
                error=0.
            elif method=='fp16':
                exact=(q*x[db].half().float()).sum(1);error=(score-exact).abs().max().item();assert error==0
            else:
                row=est.order[db];tail=(idx['tail'][row].float()*idx['scales'][row].float().repeat_interleave(32,1)).half().float()
                reconstruction=torch.cat([idx['head'][row].float(),tail],1)@idx['p'].T+c[l[db]]
                error=(score-(q*reconstruction).sum(1)).abs().max().item();assert error<2e-6,error
            rows.append(dict(dimension=d,method=NAMES[method],max_check_error=error))
            if isinstance(idx,Native):idx.close()
            del est,idx;clean()
    dump(OUT/'setup/CORRECTNESS.json',dict(status='pass',checks=rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('job',choices=['smoke','gt','benchmark']);p.add_argument('dataset',nargs='?');p.add_argument('method',nargs='?');a=p.parse_args()
    with torch.no_grad():
        if a.job=='smoke':smoke()
        elif a.job=='gt':ground_truth(a.dataset)
        else:benchmark(a.dataset,a.method)
