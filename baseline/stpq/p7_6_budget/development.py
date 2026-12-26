from .selector import *
from baseline.stpq.p6_build_profile.data import maps
import gc

def limits(i):
    cap=i['meta']['cap_bytes']
    return cap,cap*6//5

def build(x,i,hw,p,way,s,stage):
    if way=='cuVS':
        valid,zeros=maps(x)
        return native.Native(x[valid]),None,None,(valid,zeros)
    c=fresh(x,i);z=None;carry={}
    if way=='auto':
        z=select(c,hw,p,*limits(i),stage,carry=carry if stage==3 else None)
        s=z['decision']['s']
    if s and carry:
        from .prefix import reuse
        idx=reuse(c,s,carry)
    else:idx=encode(c,s) if s else None
    return idx,c,z,None

def compare(a,b):
    assert a['decision']==b['decision'],(a['decision'],b['decision'])
    assert len(a['tiers'])==len(b['tiers'])
    for left,right in zip(a['tiers'],b['tiers']):
        assert left['cap']==right['cap'] and left['decision']==right['decision']
        for l,r in zip(left['history'],right['history'],strict=True):
            for key in ('keep','selection','decision','replay'):
                assert l[key]==r[key],(key,l['decision'],r['decision'])

def calibration(d,c,hw,p,stage,methods):
    dest=OUT/d/f'CAL_{stage}.json'
    records=read(dest) if dest.exists() else []
    lim=limits(c.inp)
    for j in range(6):
        for method in methods[::1 if j%2 else -1]:
            if any(r['method']==method and j==r['trial'] for r in records):continue
            uuid=check();torch.cuda.reset_peak_memory_stats()
            out=select(c,hw,p,*lim,-1 if method=='disabled' else stage,False,'V2' if method=='disabled' else method)
            row=dict(trial=j,method=method,uuid=check(),peak=torch.cuda.max_memory_allocated(),**out)
            records.append(row);dump(dest,records)
            print(d,stage,j,method,row['tier'],out['decision']['s'],round(out['seconds'],4))
    return records

def diagnostics(c,hw,p,stage,d):
    lim=limits(c.inp)
    ref=select(c,hw,p,*lim,0,True,'serial')
    now=select(c,hw,p,*lim,stage,True)
    dest=OUT/d/f'CHECK_{stage}.json'
    dump(dest,now)
    compare(ref,now)
    if stage:
        base=select(c,hw,p,*lim,0,True)
        compare(base,now)
        assert base['proof']==now['proof'],'replay tensors differ'
    if not stage:
        # Exercise exact byte boundary on a real domain and both budget exits.
        lower=min(resident(c.meta,s) for s in shapes(c.d))
        grid=lambda cap:space(c.ev,dict(c.inp,meta=dict(c.meta,cap_bytes=cap)),100,hw)
        assert not grid(lower-1) and min(x['bytes'] for x in grid(lower).values())==lower
        assert all(x['bytes']<=lower for x in grid(lower).values())
        cases=[]
        for lo,hi in [(lower-2,lower-1),(lower-1,lim[1]),(lim[1],lim[1])]:
            x=select(c,hw,p,lo,hi)
            cases.append([lo,hi,x['tier'],x['decision']])
        assert [r[2] for r in cases]==[0,2,1]
        assert cases[-1][-1]==cases[1][-1]
        dump(OUT/d/'BOUNDARY.json',dict(min_bytes=lower,cases=cases))
    if stage==2:
        from .prefix import test_reuse
        test_reuse(c,hw,p,lim,d)
    print('equivalent',stage)

def pilot(d,x,i,hw,p,stage):
    path=OUT/d/f'DEV_{stage}.json'
    rows=read(path) if path.exists() else []
    for j in range(3):
        if any(z['trial']==j for z in rows):continue
        row=dict(trial=j,uuid=check())
        for way in ['auto','cuVS'][::1 if j%2 else -1]:
            gc.collect();torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t=sync_time();idx,c,z,mp=build(x,i,hw,p,way,None,stage)
            row[way]=sync_time()-t;check()
            row[way+'_torch']=torch.cuda.max_memory_allocated()
            if way=='cuVS':idx.close()
            else:row['selection']=z
            del idx,c,z,mp
        row['ratio']=row['auto']/row['cuVS']
        rows.append(row);dump(path,rows);print(d,stage,j,row['ratio'])

def worker(stage,d):
    prepare();p=lock75(d+'/PARAMS');hw=lock75('PARAMETERS')
    c=load(d);i=c.inp;x=c.x
    methods=['V0','V1','serial','V2'] if not stage else ['V2']
    if stage==1:
        a=read(OUT/d/'CAL_0.json')
        def replay_share(r):return sum(v['replay'] for t in r['tiers'] for v in t['visits'])/r['seconds']
        if np.median([replay_share(r) for r in a if r['trial'] and r['method']=='V2'])>.25:
            methods+=['disabled']
    diagnostics(c,hw,p,stage,d)
    calibration(d,c,hw,p,stage,methods)
    del c
    pilot(d,x,i,hw,p,stage)

def verdict(stage):
    ratios={}
    for d in DATASETS:
        assert (OUT/d/f'dev{stage}.done').exists()
        r=read(OUT/d/f'DEV_{stage}.json')
        assert len(r)==3
        ratios[d]=float(np.median([z['ratio'] for z in r])) if all(z['selection']['tier'] for z in r) else 999
    print(ratios)
    return ratios
