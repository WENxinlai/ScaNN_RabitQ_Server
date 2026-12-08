import argparse
import os
import time
import numpy as np
import torch
from .common import *
from .native import Native
from . import ours

def load(ds):
    src=input_dir(ds)
    arrays=[np.load(src/(n+'.npy'),mmap_mode='r') for n in ['base','query','gt']]
    return torch.from_numpy(np.array(arrays[0],copy=True)).cuda(),torch.from_numpy(np.array(arrays[1],copy=True)).cuda(),arrays[2]

def verify_ids(ids,n):
    assert ((ids>=0)&(ids<n)).all(),'invalid ids'
    assert (torch.diff(ids.sort(1).values,dim=1)>0).all(),'duplicate ids'

@torch.no_grad()
def partition(ds):
    dest=OUT/'partition'/ds;cp=CACHE/ds;cp.mkdir(parents=True,exist_ok=True)
    src=input_dir(ds);manifest=json.loads((src/'MANIFEST.json').read_text())
    for name in ['base','query','gt']:
        a=np.load(src/(name+'.npy'),mmap_mode='r')
        assert array_sha(a)==manifest[name+'_sha256'],name+' input hash changed'
    x,q,gt=load(ds)
    assert x.shape==(990448 if ds=='LAION' else 1000000,CONFIG[ds][0])
    native=Native(x,2000,True,export=True)
    c=native.export_centers;l=native.export_labels
    assert torch.isfinite(c).all()
    actual=native.labels();assert torch.equal(l.long(),actual.long()),'export vs native cluster membership'
    sample=torch.linspace(0,len(x)-1,2048,device='cuda').long()
    dist=x[sample].double().square().sum(1)[:,None]+c.double().square().sum(1)[None]-2*x[sample].double()@c.double().T
    assigned=dist.gather(1,l.long()[sample][:,None])[:,0];delta=assigned-dist.min(1).values
    assert float(delta.max())<1e-5,'native labels not L2-nearest within FP32 tolerance'
    ca,la=c.cpu().numpy(),l.cpu().numpy()
    np.savez(cp/'partition.npz',centers=ca,labels=la)
    result=dict(status='complete',dataset=ds,centers_sha=array_sha(ca),labels_sha=array_sha(la),native_labels_identical=True,
        assignment_fp64_max_excess=float(delta.max()),zero_base_rows=int((x.square().sum(1)==0).sum()),
        config=dict(n_lists=2000,kmeans_n_iters=20,max_train_points_per_cluster=256,training_rows=512000,sampling_seed=137,metric='L2Expanded',source='native build; centers captured before temporary destruction'),input_manifest=manifest,
        partition_file=str(cp/'partition.npz'))
    native.close();dump(dest/'RESULT.json',result)

def make(x,c,l,method,dh):
    clean();start=time.perf_counter()
    nz=x.square().sum(1)>0;mapping=torch.where(nz)[0];zeros=torch.where(~nz)[0][:10]
    xx=x[mapping] if len(zeros) else x
    ll=l[mapping] if len(zeros) else l
    if method.startswith('rabitq'):
        native=Native(xx,len(c),method=='rabitq_fast',c,ll.to(torch.uint32))
        torch.cuda.synchronize()
        meta=dict(total_s=time.perf_counter()-start,encode_s=native.encode_seconds)
        index=native
    else:
        index,meta=ours.build(xx,c,ll,dh,method=='fp16')
        torch.cuda.synchronize();meta['representation_preparation_s']=meta['total_s'];meta['total_s']=time.perf_counter()-start
    meta.update(physical_rows=len(xx),logical_rows=len(x),zero_rows=len(x)-len(xx))
    return index,mapping,zeros,meta

def call(index,mp,z,q,tc,method,r,lk):
    if method.startswith('rabitq'):
        ids,dist,_=index.search(q,tc);scores=1-dist*.5
    else:ids,scores,_=ours.search(index,q,tc,r,lk,method=='fp16')
    return ours.merge_zero(ids,scores,mp,z,q)

def close(index):
    if isinstance(index,Native):index.close()

@torch.no_grad()
def quality(index,q,method,r,lk):
    # Check the frozen CUDA scoring against an independent dense FP32 evaluation.
    qq=q[:8];tc=min(32,len(index['centers']))
    ids,scores,extra=ours.search(index,qq,tc,r,lk,method=='fp16',True)
    if method=='fp16':
        expected=[]
        for j,cl in enumerate(extra['clusters']):
            positions=torch.cat([torch.arange(int(index['offsets'][c]),int(index['offsets'][c+1]),device='cuda') for c in cl])
            ss=index['vectors'][positions].float()@qq[j].half().float()
            expected.append(index['originals'][positions[ss.topk(10).indices]])
        expected=torch.stack(expected)
        assert torch.equal(ids.sort(1).values,expected.sort(1).values),'FP16 dense mismatch'
        return dict(dense_fp16_ids_equal=True,queries=len(qq))
    ci=extra['candidates'];safe=ci.clamp_min(0).long();qr=extra['rotated_query']
    decoded=(index['tail'][safe].float()*index['scales'][safe].float().repeat_interleave(32,-1)).half()
    ss=(decoded.float()*qr[:,None,index['dh']:].float()).sum(-1)+extra['head_scores']
    ss=ss.masked_fill(ci<0,-torch.inf);at=ss.topk(10,dim=1).indices
    expected=index['originals'][safe].gather(1,at)
    assert torch.equal(ids.sort(1).values,expected.sort(1).values),'STPQ independent rerank mismatch'
    return dict(dense_tail_ids_equal=True,max_score_error=float((ss.gather(1,at)-scores).abs().max()),queries=len(qq))

@torch.no_grad()
def benchmark(ds,method):
    configure();dest=OUT/'runs'/ds/method;dest.mkdir(parents=True,exist_ok=True)
    x,q,gt=load(ds);part=np.load(CACHE/ds/'partition.npz')
    c=torch.from_numpy(part['centers']).cuda();l=torch.from_numpy(part['labels'].astype(np.int64)).cuda()
    dim,dh,r,lk=CONFIG[ds]
    if not method.startswith('rabitq'):
        ours.cuda_v2.extension();ours.decoupled.extension()
    warm,mp,z,_=make(x,c,l,method,dh)
    call(warm,mp,z,q[:16],4,method,r,lk);torch.cuda.synchronize();close(warm);del warm,mp,z;clean()
    builds=[];raw=[];audits=[];points=[];routing=[]
    if (dest/'RAW.csv').exists():
        with (dest/'RAW.csv').open() as f:raw=list(csv.DictReader(f))
        assert len(raw)==len(batches(ds))*len(TCS)*6,'partial queries require explicit recovery'
        for row in raw:
            for key in ['batch','top_c','group','calls']:row[key]=int(row[key])
            for key in ['seconds','recall']:row[key]=float(row[key])
        builds=json.loads((dest/'BUILDS.json').read_text())
        assert method.startswith('rabitq') and len(builds)==1,'only complete-query native assertion recovery is enabled'
        routing=json.loads((dest/'ROUTING_AUDIT.json').read_text())
    for trial in range(len(builds),3):
        dump(dest/'PROGRESS.json',dict(status='preparation',trial=trial,pid=os.getpid()))
        idx,mp,z,meta=make(x,c,l,method,dh)
        if isinstance(idx,Native):
            actual=idx.labels().long();expected=l[mp]
            assert torch.equal(actual,expected),'fixed labels changed'
            inv=idx.inventory();meta['native_inventory']=inv
            meta['index_bytes']=sum(v['bytes'] for v in inv if v['kind']=='index')+mp.numel()*8+z.numel()*8
            meta['retained_build_workspace_bytes']=sum(v['bytes'] for v in inv if v['kind']!='index')
            del actual,expected
        else:
            inv=tensor_inventory({**idx,'original_id_mapping':mp,'zero_ids':z})
            meta['tensor_inventory']=inv;meta['index_bytes']=sum(inv.values());meta['retained_build_workspace_bytes']=0
            if trial==0:audits.append(quality(idx,q,method,r,lk))
        meta['total_retained_bytes']=meta['index_bytes']+meta['retained_build_workspace_bytes']
        builds.append(meta);dump(dest/'BUILDS.json',builds)
        if trial==0:
            if isinstance(idx,Native):
                # Full query population; diagnostics are outside formal timing.
                for tc in TCS:
                    _,_,native_route=idx.search(q,tc,True)
                    ref,_=ours.route(c,c.square().sum(1),q,tc)
                    diff=(native_route.sort(1).values!=ref.sort(1).values)
                    row=dict(top_c=tc,different_query_sets=int(diff.any(1).sum()),total_queries=len(q))
                    if row['different_query_sets']:
                        # Classify numerical boundary differences without silently changing labels or kernels.
                        ip=q@c.T;score=2*ip-c.square().sum(1)
                        native_s=score.gather(1,native_route.long());ref_s=score.gather(1,ref)
                        row['max_boundary_score_gap']=float((native_s.min(1).values-ref_s.min(1).values).abs().max())
                        assert row['max_boundary_score_gap']<1e-4,row
                    routing.append(row)
                dump(dest/'ROUTING_AUDIT.json',routing)
                del native_route,ref
            for batch in batches(ds):
                qq=q[:batch]
                for direction,grid in [('forward',TCS),('reverse',TCS[::-1])]:
                    for tc in grid:
                        dump(dest/'PROGRESS.json',dict(status='query',trial=trial,batch=batch,top_c=tc,direction=direction,pid=os.getpid()))
                        ts=timing(lambda:call(idx,mp,z,qq,tc,method,r,lk))
                        ids=call(idx,mp,z,qq,tc,method,r,lk);verify_ids(ids,len(x))
                        rec=recall(ids.cpu().numpy(),gt[:batch])
                        for group,seconds in enumerate(ts):raw.append(dict(dataset=ds,method=method,batch=batch,top_c=tc,direction=direction,group=group,calls=3,seconds=seconds,recall=rec))
                        csv_write(dest/'RAW.csv',raw)
                        print(ds,method,batch,direction,tc,rec,batch/np.mean(ts),flush=True)
        close(idx);del idx,mp,z;clean()
    for batch in batches(ds):
        for tc in TCS:
            rr=[z for z in raw if z['batch']==batch and z['top_c']==tc];assert len(rr)==6
            sec=float(np.mean([z['seconds'] for z in rr]));recs=[z['recall'] for z in rr]
            points.append(dict(dataset=ds,method=method,batch=batch,top_c=tc,recall=float(np.mean(recs)),recall_min=min(recs),recall_max=max(recs),seconds=sec,qps=batch/sec))
    result=dict(status='complete',dataset=ds,method=method,builds=builds,points=points,quality=audits,routing=routing,
        centers_sha=array_sha(part['centers']),labels_sha=array_sha(part['labels']),query_index_trial=0)
    dump(dest/'RESULT.json',result);csv_write(dest/'POINTS.csv',points)

@torch.no_grad()
def smoke():
    configure();ours.cuda_v2.extension();ours.decoupled.extension();checks=[]
    for ds,(d,dh,r,lk) in CONFIG.items():
        x=torch.nn.functional.normalize(torch.randn(8192,d,device='cuda'),dim=1);x[-10:]=0
        q=x[:16].clone();native=Native(x,32,True,export=True)
        c=native.export_centers.clone();l=native.export_labels.long()
        assert torch.equal(native.labels().long(),l)
        ids,dist,cl=native.search(q,32,True)
        rebuild=Native(x,32,True,c,l.to(torch.uint32))
        ri,rd,_=rebuild.search(q,32)
        # Native L2 sees ten identical zero vectors: tied zero IDs may differ
        # with atomic within-cluster ordering. Compare all nonzero neighbors.
        a=ids.masked_fill(ids>=len(x)-10,-1).sort(1).values
        b=ri.masked_fill(ri>=len(x)-10,-1).sort(1).values
        assert torch.equal(a,b),('native/rebuilt nonzero ids',ids.cpu().tolist(),ri.cpu().tolist())
        assert torch.allclose(dist,rd,atol=1e-6,rtol=1e-6),'native/rebuilt distances'
        native.close();rebuild.close();del native,rebuild
        for method in METHODS:
            idx,mp,z,meta=make(x,c,l,method,dh)
            if isinstance(idx,Native):assert torch.equal(idx.labels().long(),l[mp]);qa={'labels_identical':True}
            else:qa=quality(idx,q,method,r,lk)
            for tc in [4,16,32]:
                out=call(idx,mp,z,q,tc,method,r,lk);verify_ids(out,len(x))
                assert float((out==torch.arange(16,device='cuda')[:,None]).any(1).float().mean())==1
            zero=call(idx,mp,z,torch.zeros_like(q),32,method,r,lk)
            assert torch.equal(zero,torch.arange(10,device='cuda')[None].expand(len(q),-1))
            checks.append(dict(dataset=ds,method=method,zero_query_pass=True,**qa));close(idx);del idx,mp,z;clean()
    dump(OUT/'setup/CORRECTNESS.json',dict(status='pass',checks=checks,native_partition_rebuild_nonzero_ids_and_distances=True,tied_identical_zero_ids_permitted=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('job',choices=['smoke','partition','benchmark']);p.add_argument('dataset',nargs='?');p.add_argument('method',nargs='?');a=p.parse_args();configure()
    if a.job=='smoke':smoke()
    elif a.job=='partition':partition(a.dataset)
    else:benchmark(a.dataset,a.method)
