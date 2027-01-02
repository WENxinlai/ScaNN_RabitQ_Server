"""Per-dataset checkpointed evaluator. No selector calls after the decision lock."""
from .plan import *
import time,sys

def point(r):return tuple(r[0]),r[1],r[2]
def best(data,s,g):
    pts=[x for x in data if tuple(x['s'])==tuple(s) and x['recall']>=g]
    return min(pts,key=lambda x:(x['median'],x['C'],x['R']),default=None)
def choose(z,data):
    targets=GOALS[z['dataset']]
    shapes=list(map(tuple,z['pool']))
    costs={s:[best(data,s,g) for g in targets] for s in shapes}
    upper=[min((v[j] for v in costs.values() if v[j]),default=None,key=lambda x:(x['median'],key(x))) for j in range(len(targets))]
    size={tuple(x['s']):x['bytes'] for x in z['metrics']}
    common=[s for s in shapes if all(costs[s])]
    oracle=min(common,key=lambda s:(max(x['median']/u['median'] for x,u in zip(costs[s],upper)),size[s],s),default=None)
    pts=set()
    used={tuple(x['s']) for x in z['choices'].values() if x['s']}|{tuple(z['static'])}
    if oracle:used.add(oracle)
    for x in z['choices'].values():
        for p in x.get('points',[]):pts.add((tuple(x['s']),p['C'],p['R']))
    for s in used:
        for g in targets:
            b=best(data,s,g)
            if b:pts.add(key(b))
    assert len(pts)<=12*len(targets) and pts.issubset(set(map(key,data)))
    return dict(oracle=oracle,upper=[key(x) if x else None for x in upper],points=sorted(pts))
def main(d):
    from baseline.stpq.p10a_projection_reuse import reuse as aa
    from baseline.stpq.p7_auto_split import formal as f
    plan=locked('LOCK')
    assert plan['approved'] and d in DS
    for path,digest in plan['files'].items():assert sha(ROOT/path)==digest,path
    info=plan['inputs'][d];z=state(d)
    for k,v in info['archive'].items():assert sha(P85/d/(k+'.json'))==v
    exists=lambda k:(OUT/(d+'/'+k+'.json')).is_file()
    if exists('RETEST'):locked(d+'/RETEST');return
    aa.init();w=aa.w;uid=w.check()
    seal(d+'/DEVICE',dict(uuid=uid,model=aa.torch.cuda.get_device_name(),torch=aa.torch.__version__,cuda=aa.torch.version.cuda))
    print(d,'START',time.ctime(),uid,flush=True)
    begin=time.time();aa.a.prepare()
    raw,_,_=ref.cfg(d)
    x,_=aa.archive.stream.stream(d,raw,False)
    c=aa.snapshot(d,1,x,ref.clean(raw))
    assert (f.OUT/d/'TEST_READ.json').is_file()
    q,g=f.test(d)
    assert aa.digest(q)==info['query'] and aa.digest(g)==info['gt100']
    base=ref.locked(d+'/P_1')
    def build(s):
        idx=aa.encode(c,s,True);inv=w.validate(c,idx,s)
        hashes=w.fingerprint(idx)
        if list(s)==base['s']:assert hashes==base['hashes']
        seal(d+'/INDEX_'+f.name(s),dict(hashes=hashes,inventory=inv))
        return idx
    def bench(pts,indexes,n):
        times={p:[] for p in pts}
        start=time.time()
        for _ in range(n):
            for order in [pts,pts[::-1]]:
                w.check()
                for p in order:
                    s,C,R=p
                    for _ in range(2):ids=f.query(c,indexes[s],q,C,R)
                    slot=[]
                    for _ in range(3):
                        t=f.sync_time();ids=f.query(c,indexes[s],q,C,R)
                        slot.append(f.sync_time()-t)
                    times[p].append(slot)
                w.check()
        elapsed=time.time()-start
        data=[]
        for p in pts:
            row,h=f.record(c,q,g,p,indexes,times[p])
            inv=locked(d+'/INDEX_'+f.name(p[0]))['inventory']
            data.append(dict(**row,bytes=sum(inv.values()),hit_total=int(h.sum()),source='P10-B',
                             hits_sha=f.ah(h),id_sha=aa.digest(f.query(c,indexes[p[0]],q,*p[1:]))))
        return dict(rows=data,start=start,wall_s=elapsed,uuid=w.check())
    data=reuse(d)
    for shape in info['shapes']:
        s=tuple(shape)
        if shape==base['s']:continue
        tag='DISCOVERY_'+f.name(s)
        if not exists(tag):
            idx=build(s);pts=grid(z,s)
            print(d,tag,len(pts),time.ctime(),flush=True)
            seal(d+'/'+tag,bench(pts,{s:idx},5))
            del idx
            aa.release()
        data.extend(locked(d+'/'+tag)['rows'])
    assert len(set(map(key,data)))==len(data)==info['all_points']
    plan=choose(z,data)
    seal(d+'/WINNERS',plan)
    pts=[point(k) for k in locked(d+'/WINNERS')['points']]
    print(d,'RETEST',len(pts),time.ctime(),flush=True)
    indices={s:build(s) for s in sorted({k[0] for k in pts})}
    result=bench(pts,indices,6)
    seal(d+'/RETEST',dict(**result,worker_start=begin,end=time.time(),torch_reserved=aa.torch.cuda.max_memory_reserved()))
    print(d,'DONE',time.ctime(),flush=True)
if __name__=='__main__':main(sys.argv[1])
