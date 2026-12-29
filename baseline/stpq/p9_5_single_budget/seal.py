"""Seal algorithm outputs from every base worker before opening any test set."""
from .common import *
def seal_all():
    lock=locked('LOCK')
    assert lock['code']==sourcefiles()
    items={};decisions=[]
    for d in DATASETS:
        locked(d+'/BASE_DONE')
        names=([f'{m}_{j}' for m in (['N','P','B2','G'] if d=='DBPEDIA' else ['N','P','B2'])
                for j in range(6)]+[f'EQ_{j}' for j in range(1,6)] if d in CORE else ['H_8','H_9.75'])
        for name in names:
            key=d+'/'+name
            rec=locked(key)
            items[key]=sha(path(key))
            if name.startswith('N_'):continue
            z=rec.get('log',rec.get('new'))
            v=z['decision']
            s=v['s']
            decisions.append(dict(dataset=d,key=name,budget=z['budget'],shape=s,bits=v.get('bits'),
                bytes=v.get('bytes'),reason=z['reason'],eta=.95 if name.startswith('G_') else lock['inputs'][d]['fold']['eta'],
                J=v.get('J'),predicted=v.get('proxy'),windows=len(z['visits']),
                replayed=sum(x['n_replayed'] for x in z['visits']),decision_sha=hashobj(v)))
    write('DECISIONS',decisions)
    if not ready('SELECTOR_LOCK'):
        seal('SELECTOR_LOCK',dict(experiment=sha(path('LOCK')),records=items,decisions=sha(OUT/'DECISIONS.csv'),time=time.time()))
    check()
def check():
    sel=locked('SELECTOR_LOCK')
    assert sel['experiment']==sha(path('LOCK')) and sel['decisions']==sha(OUT/'DECISIONS.csv')
    assert all(sha(path(k))==v for k,v in sel['records'].items())
    assert locked('LOCK')['code']==sourcefiles()
if __name__=='__main__':seal_all()
