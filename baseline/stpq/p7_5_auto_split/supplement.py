"""Separate diagnostic controls. No expansion of the sealed official pool."""
from .formal75 import *
from collections import Counter
def plan():
    sel=lock75('SELECTOR_LOCK')
    traces=table(OUT/'PROXY_ABLATIONS.csv')
    selected={};n=0;all0=[]
    for d in DATASETS:
        fixed={tuple(s) for s in sel['reference'][d]}
        counts=Counter(ast.literal_eval(x['s']) for x in traces if x['dataset']==d and x['s'])
        missing=sorted((s for s in counts if s not in fixed),key=lambda s:(-counts[s],s))
        selected[d]=missing[:2]
        i=lock75(d+'/INPUT')
        n+=len(selected[d])*sum(t*i['L']>=r for t in TCS for r in i['R'])
        for s in missing:all0.append(dict(dataset=d,s=s,occurrences=counts[s],included=s in selected[d]))
    assert n<=534
    csv_write(OUT/'SUPPLEMENT_PLAN.csv',all0)
    seal('SUPPLEMENT',dict(time=time.time(),selection=sha(OUT/'SELECTOR_LOCK.json'),proxy=sha(OUT/'PROXY_ABLATIONS.csv'),
        protocol='Post-lock diagnostic only. Top two missing shapes per partition by occurrence among pre-existing base ablations, lexicographic ties. No formal scores used. No reference or acceptance changes.',selected=selected,n=n,code=sha(Path(__file__))))
def run(d):
    plan=lock75('SUPPLEMENT')
    assert sha(Path(__file__))==plan['code']
    if not plan['selected'][d]:return
    assert (OUT/d/'formal75.done').exists()
    prepare();c=load(d,False);q,g=testing(d)
    for s in plan['selected'][d]:
        grid(c,q,g,s,OUT/d/'diagnostics')
def analyze():
    plan=lock75('SUPPLEMENT')
    records=[];cost=[]
    for d in DATASETS:
        idx=lock75(d+'/INPUT')
        p0=getpool(d);curves={}
        for s in plan['selected'][d]:
            v=read(OUT/d/'diagnostics'/(f.name(s)+'.json'))
            cost.append(dict(dataset=d,s=s,seconds=v['timing_s'],points=len(v['points'])))
            for x in v['points']:curves[p.key(x)]=x
        for row in table(OUT/'ABLATION_STATUS.csv'):
            if row['dataset']!=d:continue
            r=dict(row)
            if row['status']=='UNMEASURED' and ast.literal_eval(row['s']) in [tuple(v) for v in plan['selected'][d]]:
                s=ast.literal_eval(row['s']);goals=idx['targets']
                ref=reference(p0,goals,idx['meta']['cap_bytes']*int(row['budget'])//100)[0]
                q=[curves[k]['qps'] if (k:=best(curves,s,g)) else None for g in goals]
                r.update(status='DIAGNOSTIC' if all(q) else 'UNREACHABLE',qps=q)
                if all(q) and ref:r['grid_ret']=min(speed/p0[best(p0,ref,g)]['qps'] for g,speed in zip(goals,q))
            records.append(r)
    csv_write(OUT/'ABLATION_EXTENDED.csv',records);csv_write(OUT/'SUPPLEMENT_COST.csv',cost)
if __name__=='__main__':
    if sys.argv[1]=='plan':plan()
    elif sys.argv[1]=='analyze':analyze()
    else:run(sys.argv[1])
