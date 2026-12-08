import argparse
import numpy as np
import torch
from .common import *
from . import engine
from baseline.stpq.fixed_cuvs_partition.worker import load,make,close,verify_ids
from baseline.stpq.fixed_cuvs_partition import ours
from baseline.stpq.fixed_cuvs_partition.native import Native


def setup(ds,method):
    configure();part,hashes=verify_partition(ds)
    manifest=json.loads((input_dir(ds)/'MANIFEST.json').read_text())
    for key in ('base','query','gt'):
        assert array_sha(np.load(input_dir(ds)/(key+'.npy'),mmap_mode='r'))==manifest[key+'_sha256']
    x,q,gt=load(ds);c=torch.from_numpy(part['centers']).cuda();labels=torch.from_numpy(part['labels'].astype(np.int64)).cuda()
    if not method.startswith('rabitq'):
        engine.cuda_v2.extension();engine.decoupled.extension()
        if method=='ours':engine.qt16_ext()
    idx,mp,z,meta=make(x,c,labels,'ours' if method=='unfused' else method,CONFIG[ds][1])
    if isinstance(idx,Native):assert torch.equal(idx.labels().long(),labels[mp])
    counts=torch.bincount(labels[mp],minlength=2000).cpu().numpy()
    del x,c,labels;clean()
    return idx,mp,z,q,gt,counts,dict(**hashes,build=meta,input_hashes={k:manifest[k+'_sha256'] for k in ('base','query','gt')})


def sharing(cl,counts,qt):
    mc=np.bincount(cl.reshape(-1),minlength=len(counts));active=mc>0
    physical=active&(counts>0);tiles=(mc+qt-1)//qt
    return dict(visited_clusters=int(active.sum()),query_cluster_pairs=int(mc.sum()),
        mean_queries_per_visited_cluster=float(mc.sum()/max(active.sum(),1)),
        effective_blocks=int(tiles[physical].sum()),
        mean_queries_per_active_block=float(mc[physical].sum()/max(tiles[physical].sum(),1)),
        block_query_capacity=qt,scanned_query_vector_pairs=int(np.dot(mc,counts)),
        candidate_tile_vector_loads=int(np.dot(tiles,counts)),
        active_query_cluster_pairs=int(mc[physical].sum()))


def stages(idx,mp,z,q,tc,method,r,lk,qt):
    for _ in range(2):engine.search(idx,mp,z,q,tc,method,r,lk,qt)
    rows=[]
    for direction in ('forward','reverse'):
        for rep in range(9):
            _,ex=engine.search(idx,mp,z,q,tc,method,r,lk,qt,diag=True)
            rows.extend(dict(direction=direction,rep=rep,stage=k,milliseconds=v) for k,v in ex['stages_ms'].items())
    return rows


@torch.no_grad()
def run(ds,method):
    dest=OUT/'runs'/ds/method;dest.mkdir(parents=True,exist_ok=True)
    idx,mp,z,q,gt,counts,meta=setup(ds,method);d,dh,r,lk=CONFIG[ds]
    cases=[]
    if ds!='GIST' and method!='unfused':cases.append(('E1',[(b,FIXED[ds],32) for b in BATCHES]))
    if method!='rabitq_fast':cases.append(('E2',[(1000 if ds=='GIST' else 10000,tc,32) for tc in TCS]))
    if ds!='GIST' and method=='ours':cases.append(('E3',[(10000,FIXED[ds],qt) for qt in (16,32)]))
    raw=[];shares=[];points=[];stage_rows=[];paired=[]
    if method in ('ours','unfused'):
        # Same prepared index, independent paths; check candidate merge and outputs.
        for tc in (4,FIXED[ds],1024):
            aa,ax=engine.search(idx,mp,z,q[:33],tc,'ours',r,lk,details=True)
            bb,bx=engine.search(idx,mp,z,q[:33],tc,'unfused',r,lk,details=True)
            assert torch.equal(aa,bb),'fused/unfused top10 mismatch'
            assert torch.equal(ax['candidates'],bx['candidates']),'fused/unfused Top-R mismatch'
            paired.append(dict(top_c=tc,queries=33,fused_unfused_identical=True))
    for experiment,grid in cases:
        for direction,order in [('forward',grid),('reverse',grid[::-1])]:
            for batch,tc,qt in order:
                dump(dest/'PROGRESS.json',dict(status='running',experiment=experiment,batch=batch,top_c=tc,qt=qt,direction=direction,pid=os.getpid()))
                qq=q[:batch];fn=lambda:engine.search(idx,mp,z,qq,tc,method,r,lk,qt)[0]
                ts=timing(fn);ids=fn();verify_ids(ids,990448 if ds=='LAION' else 1000000)
                rec=recall(ids.cpu().numpy(),gt[:batch])
                for group,seconds in enumerate(ts):raw.append(dict(experiment=experiment,dataset=ds,method=method,batch=batch,top_c=tc,qt=qt,direction=direction,group=group,calls=3,seconds=seconds,recall=rec))
                csv_write(dest/'RAW.csv',raw)
                print(experiment,ds,method,batch,tc,qt,direction,rec,batch/np.mean(ts),flush=True)
        for batch,tc,qt in grid:
            rr=[a for a in raw if (a['experiment'],a['batch'],a['top_c'],a['qt'])==(experiment,batch,tc,qt)]
            sec=float(np.mean([a['seconds'] for a in rr]));rec=[a['recall'] for a in rr]
            point=dict(experiment=experiment,dataset=ds,method=method,batch=batch,top_c=tc,qt=qt,seconds=sec,qps=batch/sec,recall=float(np.mean(rec)),recall_min=min(rec),recall_max=max(rec))
            points.append(point)
            if experiment in ('E1','E3'):
                _,ex=engine.search(idx,mp,z,q[:batch],tc,method,r,lk,qt,details=True)
                blockqt=1 if method.startswith('rabitq') else qt
                shares.append(dict(experiment=experiment,dataset=ds,method=method,batch=batch,top_c=tc,qt=qt,**sharing(ex['clusters'].cpu().numpy(),counts,blockqt)))
            if experiment=='E3':
                stage_rows.extend(dict(experiment=experiment,dataset=ds,method=method,batch=batch,top_c=tc,qt=qt,**v) for v in stages(idx,mp,z,q[:batch],tc,method,r,lk,qt))
        if experiment=='E2':
            chosen=target([p for p in points if p['experiment']=='E2'],ds);assert chosen,'no threshold point'
            for v in stages(idx,mp,z,q[:chosen['batch']],chosen['top_c'],method,r,lk,32):
                stage_rows.append(dict(experiment='E2',dataset=ds,method=method,batch=chosen['batch'],top_c=chosen['top_c'],qt=32,**v))
    csv_write(dest/'POINTS.csv',points);csv_write(dest/'SHARING.csv',shares);csv_write(dest/'STAGES_RAW.csv',stage_rows)
    dump(dest/'RESULT.json',dict(status='complete',dataset=ds,method=method,points=points,sharing=shares,stages=stage_rows,paired_checks=paired,**meta))
    close(idx)


@torch.no_grad()
def smoke():
    configure();engine.cuda_v2.extension();engine.decoupled.extension();engine.qt16_ext();checks=[]
    for ds,(d,dh,r,lk) in CONFIG.items():
        n=8192;k=32
        x=torch.nn.functional.normalize(torch.randn(n,d,device='cuda'),dim=1);x[-10:]=0
        c=x[:k].clone();labels=torch.arange(n,device='cuda')%k
        idx,mp,z,_=make(x,c,labels,'ours',dh)
        q=torch.nn.functional.normalize(torch.randn(65,d,device='cuda'),dim=1);q[-1]=0
        for b in (1,16,17,32,33,65):
            for tc in (4,32):
                a,ae=engine.search(idx,mp,z,q[:b],tc,'ours',r,lk,32,details=True)
                b16,be=engine.search(idx,mp,z,q[:b],tc,'ours',r,lk,16,details=True)
                u,ue=engine.search(idx,mp,z,q[:b],tc,'unfused',r,lk,32,details=True)
                assert torch.equal(a,b16) and torch.equal(a,u),(ds,b,tc,'Top10')
                assert torch.equal(ae['candidates'],be['candidates']) and torch.equal(ae['candidates'],ue['candidates']),(ds,b,tc,'TopR')
                verify_ids(a,n)
                if b==65:assert torch.equal(a[-1],torch.arange(10,device='cuda'))
                checks.append(dict(dataset=ds,batch=b,top_c=tc,qt16_qt32_unfused_top10_topr_equal=True))
        close(idx);del idx,mp,z,x,q;clean()
    dump(OUT/'setup/CORRECTNESS.json',dict(status='pass',checks=checks))


def memory_model(ds,method,counts,ex,batch,tc):
    d,dh,r,lk=CONFIG[ds];cl=ex['clusters'].cpu().numpy()
    sh=sharing(cl,counts,1 if method.startswith('rabitq') else 32)
    pairs=sh['query_cluster_pairs'];visits=sh['scanned_query_vector_pairs']
    out=dict(dataset=ds,method=method,batch=batch,top_c=tc,**sh,dram_read_bytes=None,l2_hit_rate=None,tensor_core_activity=None)
    if method=='ours':
        # Exact source-level main payload requests, before cache/transaction effects.
        valid=int((ex['candidates']>=0).sum());dt=d-dh
        out.update(stage1_candidate_bytes=sh['candidate_tile_vector_loads']*dh*2,
            stage1_query_bytes=sh['active_query_cluster_pairs']*dh*2,
            stage1_no_block_reuse_candidate_bytes=visits*dh*2,
            stage2_valid_candidates=valid,stage2_tail_code_bytes=valid*dt,
            stage2_scale_source_load_bytes=valid*(dt//4)*2,
            stage2_query_source_load_bytes=valid*dt*2,
            stage2_scale_unique_payload_bytes=valid*(dt//32)*2,
            scope='Main head/query and tail/code/scale payload only; excludes routing/metadata/heap/IDs/allocator traffic',
            conditional_long_code_lower_bytes=None,conditional_long_code_upper_bytes=None)
        total=out['stage1_candidate_bytes']+out['stage1_query_bytes']+out['stage2_tail_code_bytes']+out['stage2_scale_source_load_bytes']+out['stage2_query_source_load_bytes']
        out['modeled_read_lower_bytes']=total;out['modeled_read_upper_bytes']=total
    else:
        dp=((d+31)//32)*32;exbits=7
        # extract_code requests one byte per dimension and an additional byte on crossing.
        code_requests=sum(1+int((i*exbits)%8+exbits>8) for i in range(dp))
        short=visits*(dp//8+12);lut=pairs*(dp//4)*16*2
        conditional=visits*(code_requests+8+4)+pairs*dp*4
        out.update(stage1_short_code_factor_bytes=short,lut_load_bytes=lut,
            long_code_source_bytes_per_candidate=code_requests,
            packed_long_code_payload_bytes_per_candidate=(dp*7+7)//8,
            conditional_long_code_lower_bytes=0,conditional_long_code_upper_bytes=visits*code_requests,
            conditional_extra_factor_id_query_upper_bytes=visits*12+pairs*dp*4,
            modeled_read_lower_bytes=short+lut,modeled_read_upper_bytes=short+lut+conditional,
            scope='Main short-code/factor/LUT plus conditional long-code/factor/ID/query payload only; excludes routing/metadata/threshold atomics and merge traffic')
    return out


@torch.no_grad()
def profile(ds,method,smoke_only=False):
    if smoke_only:
        configure();a=torch.randn((128,128),device='cuda');a@a;torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for _ in range(3):a@a
        torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStop()
        dump(OUT/'setup/NSYS_SMOKE_WORKER.json',dict(status='complete'));return
    idx,mp,z,q,gt,counts,meta=setup(ds,method)
    points=json.loads((OUT/'runs'/ds/method/'RESULT.json').read_text())['points']
    chosen=target([p for p in points if p['experiment']=='E2'],ds);assert chosen
    tc=chosen['top_c'];batch=chosen['batch'];q=q[:batch];_,_,r,lk=CONFIG[ds]
    dest=OUT/'profiles'/ds/method;dest.mkdir(parents=True,exist_ok=True)
    for _ in range(2):engine.search(idx,mp,z,q,tc,method,r,lk)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for rep in range(3):
        torch.cuda.nvtx.range_push('formal_query_'+str(rep))
        ids,_=engine.search(idx,mp,z,q,tc,method,r,lk)
        torch.cuda.synchronize();torch.cuda.nvtx.range_pop()
    torch.cuda.cudart().cudaProfilerStop()
    # Diagnostic exports happen after capture, never inflate the kernel counts.
    ids,ex=engine.search(idx,mp,z,q,tc,method,r,lk,details=True)
    mm=memory_model(ds,method,counts,ex,batch,tc)
    dump(dest/'MEMORY_MODEL.json',mm)
    dump(dest/'WORKER.json',dict(status='complete',dataset=ds,method=method,top_c=tc,batch=batch,profiled_queries=3,recall=recall(ids.cpu().numpy(),gt[:batch]),**meta))
    close(idx)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('job');p.add_argument('dataset',nargs='?');p.add_argument('method',nargs='?');a=p.parse_args()
    if a.job=='smoke':smoke()
    elif a.job=='run':run(a.dataset,a.method)
    elif a.job=='profile':profile(a.dataset,a.method)
    elif a.job=='nsys_smoke':profile(None,None,True)
    else:raise ValueError(a.job)
