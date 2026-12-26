from .results import *
def ties():
    from baseline.stpq.equal_bit_offline.common import verified_inputs
    lock75('SELECTOR_LOCK')
    assert (OUT/'GIST/TEST_READ.json').exists()
    (x,q,_),_,_,pairs,meta=verified_inputs('GIST')
    rows=[]
    for j,(u,v) in enumerate(pairs['gt'][:,9:11]):
        a,b=x[u].astype(float),x[v].astype(float)
        gap=q[j].astype(float)@(a-b)
        if abs(gap)<1e-6:
            rows.append(dict(query=j,id10=int(u),id11=int(v),fp64_gap=gap,identical=bool(np.array_equal(a,b))))
    dump(OUT/'GIST_TIES.json',dict(queries=len(q),top100=ah(pairs['gt']),strict=True,near_boundary=rows))
def cross_budget():
    out=[]
    for d in DATASETS:
        ret=lock75(d+'/RETEST')['requests']
        obs={p.key(x):x for x in read(OUT/d/'PAIRED.json')['points']}
        for g in TARGETS[d]:
            low,high=[next(z for z in ret if z['budget']==pct and z['target']==g) for pct in [100,120]]
            def point(request,name):
                k=request['points'][name]
                return obs[(tuple(k[0]),*k[1:])] if k else None
            top=point(high,'reference')
            for method in ['A','B','reference','p7']:
                a=point(low,method);b=point(high,method)
                row=dict(dataset=d,target=g,method=method,small=low['choices'][method],large=high['choices'][method])
                if a and b and min(a['recall'],b['recall'])>=g:
                    row['saved_mib']=(b['bytes']-a['bytes'])/2**20
                    row['rel_to_large']=a['qps']/b['qps']
                if a and top and min(a['recall'],top['recall'])>=g:
                    row.update(p.paired(np.mean(top['raw'],1),np.mean(a['raw'],1)))
                out.append(row)
    csv_write(OUT/'SAME_DENOMINATOR.csv',out)
if __name__=='__main__':ties();cross_budget()
