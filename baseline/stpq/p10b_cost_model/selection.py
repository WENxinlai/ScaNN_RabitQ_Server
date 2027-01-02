"""Offline final-score substitution. No formal-query files or measured QPS."""
from .core import *
from baseline.stpq.p9_5_single_budget import common as ref
from baseline.stpq.p7_5_auto_split.rules import score,pool

POLICIES=['Min-Error','Min-Scan','Min-Compute','CM-11','CM-5','CM-1']
def select(i,grid,replay,models,name):
    def cost(x):
        if name=='Min-Scan':return x['scans']
        if name=='Min-Compute':return x['scans']*x['h']
        return predict(x['x'],models.get(name,models['CM-11']))
    scored=score(i,None,[dict(x,cost=cost(x)) for x in replay],'F')
    if name=='Min-Error' and scored:
        winner=min(scored,key=lambda s:(grid[s]['E'],grid[s]['bytes'],s))
        scored={winner:scored[winner]}
    pick=ref.smq.choose(grid,scored,0)
    s=pick['s']
    if not s:return pick
    points=[]
    for g,(v,C,R) in zip(i['targets'],pick['proxy']):
        x,=[x for x in replay if (x['s'],x['C'],x['R'])==(s,C,R)]
        points.append(dict(target=g,C=C,R=R,L=i['L'],proxy=v,pre=x['pred'],F=x['F'],
                           M=x['scans'],pred_s=predict(x['x'],models.get(name,models['CM-11']))))
    return dict(s=s,points=points,J=None if name=='Min-Error' else pick['J'])

def state(d,j,models):
    raw,fold,hw=ref.cfg(d);i=ref.clean(raw)
    assert i['targets']==GOALS[d] and fold['epsilon']==0
    o=ref.locked(f'{d}/EQ_{j}');p=ref.locked(f'{d}/P_{j}')
    a=read(A4/d/f'verify_{j}.json')['checks']
    snap=ref.CACHE/d/f'P_{j}.npz'
    assert sha(snap)==p['state_hash']
    assert ref.hashobj(o['new']['history'])==o['old_history_sha']==a['full']['history_sha']
    assert a['A2']['hashes']==p['hashes'] and a['A2']['valid'] and a['full']['valid']
    with np.load(snap) as data:grid=ref.smq.space(data['ev'],i['meta'],8,hw)
    for v,w in zip(o['new']['history'],o['new']['visits'],strict=True):
        assert [list(s) for s in pool(grid,fold['eta'],fold['limit'],w['window'],'B')]==v['keep']
    rep=[]
    for x in v['replay']:
        s=tuple(x['s'])
        z=features(s,i['batch'],x['C'],x['R'],i['L'],x['scans'],x['reuse'])
        assert grid[s]['E']==x['E'] and grid[s]['bytes']==x['bytes']
        assert predict(z,models['CM-11'])==x['cost']
        rep.append(dict(x,s=s,x=z))
    assert rep and sorted(set(x['s'] for x in rep))==sorted(map(tuple,v['selection']))
    assert json.loads(packed(ref.smq.choose(grid,score(i,hw,rep,'F'),0)))==v['decision']
    choices={k:select(i,grid,rep,models,k) for k in POLICIES}
    assert list(choices['CM-11']['s'])==p['s']
    static=min(grid,key=lambda s:(grid[s]['E'],grid[s]['bytes'],s))
    return dict(dataset=d,seed=p['seed'],state=p['state_hash'],history_sha=o['old_history_sha'],
                batch=i['batch'],L=i['L'],R=i['R'],C=raw['C'],fold=fold,legal=len(grid),
                keep=v['keep'],pool=v['selection'],eligible=v['decision']['eligible'],
                replay=rep,choices=choices,static=static,
                metrics=[grid[s] for s in sorted({static}|{x['s'] for x in rep})])
def main():
    models=locked('MODELS')
    data=[state(d,j,models) for d in DS for j in range(1,6)]
    out=[]
    for z in data:
        def cr(x):return [(r['C'],r['R']) for r in x['points']]
        refpick=z['choices']['CM-11']
        for k,x in z['choices'].items():
            out.append(dict(dataset=z['dataset'],seed=z['seed'],policy=k,legal=z['legal'],
                       kept=len(z['keep']),replayed=len(z['pool']),eligible=z['eligible'],s=x['s'],CR=cr(x),
                       same_shape=int(x['s']==refpick['s']),same_CR=sum(p==q for p,q in zip(cr(x),cr(refpick))),
                       n=len(cr(x)),same_tuple=sum(p==q and x['s']==refpick['s'] for p,q in zip(cr(x),cr(refpick)))))
            if z['seed']==100:print(z['dataset'],k,x['s'],cr(x))
    seal('DECISIONS',data);write('SELECTION_STABILITY',out)
if __name__=='__main__':main()
