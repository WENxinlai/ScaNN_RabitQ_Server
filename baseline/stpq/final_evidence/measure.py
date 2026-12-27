"""Bounded supplements only. Import archived implementations, isolate output writers."""
from .common import *
from baseline.stpq.p8_5_transfer import worker as w, stream, evaluate as ev
from baseline.stpq.p8_system import dedup as ded
from baseline.stpq.p7_auto_split import formal as f
from baseline.stpq.p6_build_profile.instrument import Peak
from baseline.stpq.p8_system.build import peak
from baseline.stpq.p5_lite.common import sync_time
import torch,gc,resource,types
run_points=types.FunctionType(ev.run_points.__code__,dict(ev.run_points.__globals__,
    OUT=OUT,CACHE=TMP,locked=locked,seal=seal),argdefs=ev.run_points.__defaults__)

def diagnosis(d,i,meta):
    oldplan=prior.locked(d+'/T2_PLAN')
    rec=next(t for t in prior.locked(d+'/BUILD_2')['rows'] if t['path']=='P')
    assert rec['state_hash']==meta['state']==sha(prior.CACHE/d/rec['state'])
    x,_=stream.stream(d,i,False)
    ctx=ev.restore(d,x,i,rec)
    assert all(w.selector.digest(a)==rec[k] for k,a in [('centers',ctx.c),('pca',ctx.p),('labels',ctx.lenc),('originals',ctx.originals)])
    shapes={k:tuple(s) for k,s in meta['shapes'].items()}
    primary=shapes['P']
    proof={}
    for s in set(shapes.values()):
        idx,_=f.make(ctx,s)
        proof['P',s]=w.fingerprint(idx)
        del idx
    assert proof['P',primary]==rec['hashes']
    if not loc(d+'/STATE').exists():seal(d+'/STATE',dict(hashes={str(s):v for (_,s),v in proof.items()},state=rec['state_hash']))
    assert locked(d+'/STATE')['hashes']=={str(s):v for (_,s),v in proof.items()}
    assert (f.OUT/d/'TEST_READ.json').exists()
    q,g=f.test(d);test=old.locked(d+'/TEST')
    assert w.selector.digest(q)==test['query'] and test['gt'] in (w.selector.digest(g),w.selector.digest(g.int()))
    pool={key(v):v for v in oldplan['grid']}
    for s in sorted(set(shapes.values())):
        work=[('P',s,c,r) for c,r in old.points(i) if (s,c,r) not in pool]
        if not work:continue
        ck=d+'/NEW_'+f.name(s)
        fresh=run_points(d,ck.split('/')[1],{'P':ctx},q,g,work,proof)
        for v in fresh['rows']:pool[key(v)]=dict(v,origin='new')
    assert len(pool)==153
    ref,ratios,_=winner(pool,i['targets'],i['meta']['cap_bytes']*6//5)
    goals=[];items=set()
    for t in i['targets']:
        row=dict(target=t)
        for k,s in [('P',primary),('ref',ref)]:
            row[k]=poolbest(pool,s,t)
            if row[k]:items.add(('P',*row[k]))
        goals.append(row)
    tag=d+'/POINTS'
    pointset=dict(goals=goals,items=sorted(items),objective={str(k):v for k,v in ratios.items()},ref=ref)
    if not loc(tag).exists():seal(tag,dict(time=time.time(),**pointset))
    assert all(locked(tag)[k]==ready(v) for k,v in pointset.items())
    run_points(d,'RETEST',{'P':ctx},q,g,sorted(items),proof,True)
    seal(d+'/DONE',dict(time=time.time(),new=len(pool)-len(oldplan['grid']),retested=len(items)))

class Workflow(ded.Workflow):
    def __init__(self,m,host,i,hw,p):
        self.x=ded.norm(host)
        self.method=m
        self.mode=i['mode'];self.L=i['L']
        if m=='N':
            self.idx,self.maps,_=w.eng.build(self.x,i,hw,p,'N')
            self.log={};self.s=None
        else:
            self.idx,self.context,self.log=w.build_one(self.x,i,p,hw,'Y',100,True)
            self.s=self.log['s']
    def evidence(self):
        if self.method=='N':
            inv={v['name']:v['bytes'] for v in self.idx.inventory() if v['kind']=='index'}
            inv['mapping']=8*len(self.x)
            return dict(index_bytes=sum(inv.values()),inventory=inv,labels=w.selector.digest(self.idx.labels().long()))
        c=self.context
        inv=w.validate(c,self.idx,self.s)
        return dict(index_bytes=sum(inv.values()) if self.idx else None,inventory=inv,
                    labels=w.selector.digest(c.lenc),centers=w.selector.digest(c.c),pca=w.selector.digest(c.p),
                    hashes=w.fingerprint(self.idx) if self.idx else None,**self.log)

def timed(wf,host,tc,r,tau):
    # End-to-end timings include host flags and host retained offsets. Events are nested.
    marks=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
    for e in marks:e.record()
    t=sync_time();marks[0].record()
    q=ded.norm(host);marks[1].record()
    if wf.method=='N':ids=w.a.native.query(wf.idx,q,*wf.maps,tc)
    else:ids=w.a.api.search(wf.idx,q,tc,r,wf.L,wf.mode)[0]
    marks[2].record()
    dots=(wf.x[ids.clamp_min(0)]*q[:,None,:]).sum(-1)
    flags=dots.masked_fill(ids<0,-torch.inf).amax(1)>=tau
    kept=torch.where(~flags)[0]
    marks[3].record();v=flags.cpu().numpy();k=kept.cpu().numpy();marks[4].record()
    end=sync_time()
    assert ids.shape==(10000,10) and np.array_equal(k,np.flatnonzero(~v))
    return v,dict(seconds=end-t,out_bytes=v.nbytes+k.nbytes,flags_hash=ah(v),ids_hash=w.selector.digest(ids),
        **{name:marks[j].elapsed_time(marks[j+1]) for j,name in enumerate(['query_upload_norm_ms','ann_ms','verify_filter_ms','output_ms'])})

def detection(d,i,hw,p,meta):
    source,s,v,q,taus,label,raw=ded.source(d)
    stamp=meta['stamp'];tau=meta['tau'];target=meta['target']
    assert sha(raw)==stamp['source_hash'] and (ah(s),ah(v),ah(q))==(stamp['base_ids'],stamp['validation_ids'],stamp['test_ids'])
    assert len(q)==10000 and len(v)>=10000 and not np.intersect1d(s,q).size
    if d=='COHERE':assert not np.intersect1d(v,q).size
    host=np.empty((len(s),source.shape[1]),dtype=source.dtype)
    for j in range(0,len(host),4096):host[j:j+4096]=source[s[j:j+4096]]
    assert host.nbytes==stamp['base_host_bytes']
    tag=d+'/POINTS'
    if not loc(tag).exists():
        w.check();t=sync_time();wf=Workflow('P',host,i,hw,p);sec=sync_time()-t
        data=wf.evidence()
        if not wf.idx:
            seal(tag,dict(status='REJECT',seconds=sec,built=data,time=time.time()))
        else:
            val=source[v[:10000]];truth=ded.exact(wf.x,val)
            grid=[]
            for tc in TCS:
                sec0,flags,_=ded.warm_window(wf,val,tc,meta['R'],tau,[(0,10000)])
                grid.append(dict(method='P',batch=len(val),C=tc,R=meta['R'],tau=tau,s=wf.s,
                    bytes=data['index_bytes'],seconds=sec0,**ded.rates(flags,truth>=tau)))
            points={k:min((v for v in rs if ded.ok(v,target)),key=lambda v:(v['seconds'],v['C'],v['R']),default=None)
                    for k,rs in [('P',grid),('N',meta['native'])]}
            seal(tag,dict(status='READY' if all(points.values()) else 'NO_ELIGIBLE',points=points,grid=grid,
                 seconds=sec,built=data,time=time.time(),validation_gt=ah(truth),validation_q=ah(val)))
            del val,truth
        wf.close();del wf;gc.collect();torch.cuda.empty_cache()
    plan=locked(tag)
    if plan['status']!='READY':
        seal(d+'/DONE',dict(status=plan['status'],time=time.time()));return
    test=source[q];truth=ded.exact(ded.norm(host),test)
    assert ah(truth)==meta['gt']
    if not loc(d+'/TEST').exists():seal(d+'/TEST',dict(gt=ah(truth),query=ah(test),positive=int((truth>=tau).sum()),
              source=stamp,point_hash=sha(loc(tag)),time=time.time()))
    yes=truth>=tau
    for j in range(6):
        k=d+f'/ROUND_{j}'
        if loc(k).exists():locked(k);continue
        rows=[]
        for method in ('NP' if j%2 else 'PN'):
            point=plan['points'][method];tc=point['C'];r=point['R']
            uid=w.check();gc.collect();torch.cuda.empty_cache()
            # Use the unmodified archived query and verification for cold and hot.
            with Peak() as meter:
                start=sync_time()
                wf=Workflow(method,host,i,hw,p)
                built=time.perf_counter()
                if wf.idx:flags,kept=wf.execute(test,tc,r,tau)
                cold=sync_time()-start
            out=dict(method=method,uuid=uid,trial=j,C=tc,R=r,L=i['L'] if r else None,
                cold_s=cold,creation_return_s=built-start,peak=peak(meter),ready=bool(wf.idx),
                host_base_bytes=host.nbytes,host_query_bytes=test.nbytes,gpu_verify_bytes=wf.x.numel()*4,
                cold_upload_bytes=host.nbytes+test.nbytes,hot_upload_bytes=test.nbytes)
            if wf.idx:
                with Peak() as hot_meter:
                    f2,online=timed(wf,test,tc,r,tau)
                out.update(hot_s=online['seconds'],hot_peak=peak(hot_meter),online=online,
                   flags_hash=ah(flags),cold_out_bytes=flags.nbytes+kept.nbytes,hot=ded.rates(f2,yes),
                   cold=ded.rates(flags,yes),cold_hot_disagreements=int((f2!=flags).sum()))
            out.update(wf.evidence())
            out['host_peak_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            rows.append(out)
            wf.close();del wf;w.check()
            if not out['ready']:break
        seal(k,dict(time=time.time(),rows=rows,plan=sha(loc(tag))))
        print(label,j,[(a['method'],a['cold_s'],a.get('hot_s'),a.get('s')) for a in rows],flush=True)
        if not all(a['ready'] for a in rows):
            seal(d+'/DONE',dict(status='REJECT',time=time.time()));return
    seal(d+'/DONE',dict(status='COMPLETE',time=time.time()))

def main(d):
    meta=locked('LOCK')
    for f,h in meta['gpu_files'].items():assert sha(CODE/f)==h
    uid=w.check()
    assert read(OUT/d/'DEVICE.json')['uuid']==uid
    w.a.prepare();w.trainer.extension()
    cfg=prior.locked(d+'/INPUT');i=cfg['input']
    assert not torch.backends.cuda.matmul.allow_tf32
    if d in DIAG:diagnosis(d,i,meta['D'][d])
    else:detection(d,i,prior.locked('MODEL'),cfg['fold'],meta['C'][d])
if __name__=='__main__':main(sys.argv[1])
