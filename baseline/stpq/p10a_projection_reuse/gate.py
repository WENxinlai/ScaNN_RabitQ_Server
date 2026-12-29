from .common import *
def gate():
    plan=locked('PLAN')
    rows=[locked(d+f'/verify_{j}')['checks'] for d in DSETS for j in range(1,6)]
    ok={m:all(x[m]['valid'] for x in rows) for m in rows[0]}
    assert ok['A0']
    paths={'A0':['A0',False],'N':None}
    for k in ['A1','A1B']:
        if ok.get(plan[k]):paths[k]=[plan[k],False]
    if plan['encoder'] and ok['A2']:paths['A2']=['A0',True]
    method=next((m for m in [plan['method'],plan['A1'],plan['A1B'],'A0'] if ok.get(m)),None)
    enc='A2' in paths
    assert method is not None
    paths['A4']=[method,enc]
    obj=dict(plan=sha(path('PLAN')),passed=ok,paths=paths,
             code={k:sha(CODE/(k+'.py')) for k in ['combo','verify','reuse','dev','probe','bench','query','dedup','gate']},
             states={d+f'/verify_{j}':sha(path(d+f'/verify_{j}')) for d in DSETS for j in range(1,6)})
    if not done('FROZEN'):seal('FROZEN',dict(obj,time=time.time()))
    else:assert dict(locked('FROZEN'),time=None)==dict(obj,time=None)
    print(ok,paths)

def frozen():
    f=locked('FROZEN')
    for k,v in f['code'].items():assert sha(CODE/(k+'.py'))==v,k
    assert f['plan']==sha(path('PLAN'))
    for k,v in f['states'].items():assert sha(path(k))==v
    return f['paths']
def ids_ok():
    frozen()
    checks=[locked(d+f'/IDS_{j}') for d in DSETS for j in range(1,6)]
    assert sum(len(r['points']) for r in checks)==30
    assert all(r['fields'] and all(t['same'] for t in r['points']) for r in checks)
if __name__=='__main__':gate()
