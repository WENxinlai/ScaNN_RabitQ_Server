from .backend import *
from baseline.stpq.p6_build_profile import worker as p6
from contextlib import nullcontext
NATIVE='cuVS'
def prepare(inp,v,win):
    if win not in ('A','D0'):return None
    if v==NATIVE:return p6.prepare_A(inp,'cuVS individual')
    c=init(Context(inp.x,inp.c,inp.l,inp.p),inp.ds,v)
    return dict(ctx=c,cols=stpq.parameters(c,config(inp.ds)),buffers=alloc(c) if win=='D0' else None)
def operation(inp,v,win,pre,rec=None):
    ds=inp.ds
    if v==NATIVE:
        z=p6.operation(inp,'cuVS individual','A' if win=='D0' else win,pre,rec)
        if win=='D0':
            with stage(rec,'native_finalize'):z['idx'].finish()
        return z
    if v=='V0':return p6.operation(inp,'STPQ',win,pre,rec)
    part=None
    if pre:
        c,cols=pre['ctx'],pre['cols']
    else:
        if win=='C':
            with stage(rec,'partition_zero_mapping'):
                mp,z=maps(inp.x);xx=inp.x[mp]
            with stage(rec,'native_partition'):
                centers,ll,part=native.partition(xx,profile=rec is not None)
                l=torch.zeros(len(inp.x),device='cuda',dtype=torch.long);l[mp]=ll
        else:centers,l=inp.c,inp.l
        with stage(rec,'zero_mapping_sort_offsets'):
            c=init(Context(inp.x,centers,l),ds,v)
        stpq.pca(c,rec)
        cols=stpq.parameters(c,config(ds),rec)
    o=encode(c,cols,v,pre is None,rec,pre=pre.get('buffers') if pre else None)
    idx=None if win=='A' else layout(c,v,o,cols,rec)
    return dict(ctx=c,rep=o,idx=idx,cols=cols,partition_times=part)

def check(inp,v,win,o,pre):
    w='B' if win=='D0' else win
    if win=='A' and v not in ['V0',NATIVE]:
        o['idx']=layout(o['ctx'],v,o['rep'],o['cols'])
        w='B'
    z=p6.validate(inp,'cuVS individual' if v==NATIVE else 'STPQ',w,o,pre)
    if v!=NATIVE:
        assert z['resident_bytes']==inp.meta['resident']
        if win!='C':assert torch.equal(o['ctx'].labels,inp.l)
    return z

def sample(inp,v,window,profile=False):
    release()
    rec=Recorder() if profile else None
    pre=prepare(inp,v,window)
    out=None
    try:
        with Peak() if profile else nullcontext() as peak:
            t=sync();out=operation(inp,v,window,pre,rec);elapsed=sync()-t
        row=dict(dataset=inp.ds,version=v,window=window,seconds=elapsed)
        if rec:
            mem=peak.result();mem['samples']=len(mem['samples'])
            row.update(mem=mem,stages=rec.result(),partition_times=out.get('partition_times'))
        info=check(inp,v,window,out,pre)
        row.update({k:info[k] for k in ['resident_bytes','ids_sha256','labels_sha','zero_rows']})
        if profile:row['inventory']=info['inventory']
        return row
    finally:
        if out:p6.release(out)
        elif v==NATIVE and pre:pre['idx'].close()
        pre=None
        release()

def bench(inp,phase,groups):
    path=OUT/inp.ds/(phase+'.json')
    records=read(path) if path.exists() else []
    for w,vs in groups.items():
        for trial in range(-1,5):
            for order,v in enumerate(vs[::-1] if trial%2 else vs):
                if any(z['window']==w and z['version']==v and z['trial']==trial for z in records):continue
                uuid=exclusive()
                try:
                    row=sample(inp,v,w)
                    exclusive()
                    row.update(trial=trial,order=order,uuid=uuid,status='PASS',ts=time.time())
                    records.append(row)
                    dump(path,records)
                    print(phase,w,trial,v,round(row['seconds'],6),flush=True)
                except Exception:
                    dump(path.parent/(phase+str(time.time_ns())+'.error.json'),dict(w=w,version=v,trial=trial,message=traceback.format_exc()))
                    print(traceback.format_exc(),flush=True)
                    if not torch.cuda.is_available():raise
    assert len(records)==6*sum(map(len,groups.values())),(len(records),phase)

def profile(inp,vs,w,name):
    path=OUT/inp.ds/(name+'.json')
    records=read(path) if path.exists() else []
    for v in vs:
        if any(z['version']==v for z in records):continue
        exclusive()
        row=sample(inp,v,w,True)
        records.append(row);dump(path,records)
        print(name,v,row['seconds'],flush=True)
    return records

def passed():
    assert all((OUT/d/'verify.done').exists() for d in DATASETS)
    return [v for v in POOL if all(all(read(OUT/d/'CHECKS.json')[v][key] for key in ['exact','quality']) for d in DATASETS)]
