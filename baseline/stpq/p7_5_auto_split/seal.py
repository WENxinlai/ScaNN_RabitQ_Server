from .rules import *
def main():
    base=lock75();p=lock75('FOLDS');source=p7.locked('SELECTOR_LOCK')
    decisions={};refs={};total=0;rows=[]
    for ds in DATASETS:
        root=OUT/ds
        assert all((root/(k+'.done')).is_file() for k in ('control','select75','gpu'))
        a=lock75(ds+'/DECISIONS');decisions[ds]=a
        i=lock75(ds+'/INPUT');assert i==base['inputs'][ds]
        trial=read(root/'CALIBRATION.json')
        assert len(trial)==48
        refs[ds]=[tuple(x) for x in source['reference'][ds]]
        for budget in [100,120]:
            for method in ('A','B','full','p7'):
                x=a['choices'][str(budget)][method]
                z=[y for y in trial if y['trial'] and y['method']==method and y['budget']==budget]
                assert len(z)==5 and all(v['decision']['s']==x['s'] for v in z)
                s=tuple(x['s'] or [])
                if s:
                    sz=resident(i['meta'],s);assert sz<=i['meta']['cap_bytes']*budget//100
                    if method in ('A','B') and s not in refs[ds]:refs[ds].append(s)
                rows.append(dict(dataset=ds,budget=budget,method=method,main=a['main']==method,s=s,bytes=sz if s else None,
                    avg_bits=config(s)['average_bits'] if s else None,**stats([y['seconds'] for y in z]),peak=max(y['torch_peak'] for y in z)))
        total+=len(refs[ds])*sum(tc*i['L']>=r for tc in TCS for r in i['R'])+len(TCS)
    assert total<=2571+1068
    csv_write(OUT/'DECISIONS.csv',rows)
    seal('SELECTOR_LOCK',dict(time=time.time(),total=total,reference=refs,decisions=decisions,
        folds=sha(OUT/'FOLDS.json'),initial=sha(OUT/'EXPERIMENT_LOCK.json'),code={k.name:sha(k) for k in [CODE/(f+'.py') for f in ('rules','train','gpu','select75','common','control','rebuild','seal')]}))
    print(total)
if __name__=='__main__':main()
