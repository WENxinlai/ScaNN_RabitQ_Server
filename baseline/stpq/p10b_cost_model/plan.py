"""Bind existing discovery logs to the frozen P10-A seed-100 representation."""
from .core import *
from baseline.stpq.p9_5_single_budget import common as ref

def key(r):return tuple(r['s']),r['C'],r['R']
def grid(z,s):return [(tuple(s),c,r) for c in z['C'] for r in z['R'] if c*z['L']>=r]
def state(d):return next(r for r in locked('DECISIONS') if r['dataset']==d and r['seed']==100)
def reuse(d):
    p=ref.locked(d+'/P_1');h=ref.hist(d,1)
    for k in ['s','centers','labels','pca','originals','mapping','offsets','inventory','hashes','state_hash','bytes']:
        assert p[k]==h[k],k
    z=state(d);assert p['s']==z['choices']['CM-11']['s']
    plan=ref.old.locked(d+'/T1_PLAN')
    dest=[]
    for r in plan['grid']:
        if r['s']!=p['s']:continue
        origin='CONTROL_Y' if r['origin']=='control_Y' else r['origin']
        source=ref.old.locked(d+'/'+origin)
        x,=[x for x in source['rows'] if key(x)==key(r)]
        assert x['L']==z['L'] and x['batch']==z['batch'] and x['bytes']==p['bytes']
        assert np.shape(x['raw'])==(10,3) and np.median(np.mean(x['raw'],1))==r['median']
        assert r['recall']==x['hit_total']/(10*x['batch'])
        dest.append(dict(r,source='P8.5/'+d+'/'+origin))
    assert sorted(map(key,dest))==sorted(grid(z,p['s']))
    return dest
def lock():
    data={}
    for d in DS:
        z=state(d);raw=ref.cfg(d)[0];q=ref.locked(d+'/QUERY_DONE')
        prior=reuse(d)
        hashes=read(P7/'EXPERIMENT_LOCK.json')['formal'][d]
        assert q['q']==hashes['query_hash'] and z['batch']==hashes['nquery']
        shapes=z['pool']+[z['static']]
        assert len(set(map(tuple,shapes)))==len(shapes)
        n=sum(len(grid(z,s)) for s in shapes)
        sources={x['source'].split('/')[-1] for x in prior}|{'T1_PLAN'}
        data[d]=dict(archive={k:sha(P85/d/(k+'.json')) for k in sorted(sources)},
                     base=raw['base_hash'],state=z['state'],query=q['q'],gt100=q['gt'],gt10=hashes['gt_hash'],
                     all_points=n,reuse=len(prior),new=n-len(prior),shapes=shapes)
    print([(d,x['new']) for d,x in data.items()])
    assert sum(x['all_points'] for x in data.values())==564
    files=[CODE/n for n in ('core.py','selection.py','plan.py','measure.py','job.sh')]+[OUT/n for n in ('MODELS.json','DECISIONS.json','PROTOCOL.md')]
    seal('LOCK',dict(reference='06786949c5ccf929d2d642b7755249b155402cf3',approved=True,inputs=data,
                    files={str(p.relative_to(ROOT)):sha(p) for p in files},goals=GOALS,independent_max=72))
if __name__=='__main__':lock()
