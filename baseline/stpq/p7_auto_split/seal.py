from .common import *
def main():
    info=locked();chosen={};rows=[];total=0;refs={}
    for ds in DATASETS:
        f=OUT/ds
        assert all((f/(k+'.done')).exists() for k in ['probe','joint','diagnostics'])
        refs[ds]=info['reference'][ds].copy()
        inp=locked(ds+'/BASE')
        alltrials=read(f/'JOINT.json')
        chosen[ds]={}
        for pct in [100,120]:
            z=[t for t in alltrials if t['budget']==pct and t['trial']]
            assert len(z)==5 and all(t['joint']==z[0]['joint'] for t in z)
            x=z[0];dec=x['joint']
            if dec['s']:
                assert resident(inp['meta'],dec['s'])<=inp['meta']['cap_bytes']*pct//100
                if dec['s'] not in refs[ds]:refs[ds].append(dec['s'])
            chosen[ds][pct]=dec
            for method in ['spectral','traffic','gpu','joint']:
                o=x[method] if method!='spectral' else dict(s=x[method],points=[])
                rows.append(dict(dataset=ds,budget=pct,method=method,shape=o['s'],work=[(a['C'],a['R']) for a in o['points']],pred=[a.get('F',a['pred']) for a in o['points']],maxC=x['visits'][-1]['maxC'],seconds=np.median([t['seconds'] for t in z]) if method=='joint' else None))
            for y in read(f/f'SENS_{pct}.json')['cases']:
                rows.append(dict(dataset=ds,budget=pct,method=y['case'],shape=y['joint']['s'],work=[(a['C'],a['R']) for a in y['joint']['points']],pred=[a['F'] for a in y['joint']['points']],heldout=[a['F'] if a else None for a in y['heldout']],seconds=y['seconds'],maxC=y['visits'][-1]['maxC']))
            for y in read(f/'PROBE.json')[:4]:
                rows.append(dict(dataset=ds,budget=pct,method=y['method'],shape=(y['picks'][str(pct)] or {}).get('dims'),seconds=np.median([t['seconds'] for t in read(f/'PROBE.json')[4:] if t['method']==y['method']])))
        total+=len(TCS)+len(refs[ds])*sum(t*LK[ds]>=r for t in TCS for r in RS[ds])
    csv_write(OUT/'FIRST_ROUND.csv',rows)
    assert info['lower']<=total<=info['upper']
    seal('SELECTOR_LOCK',dict(time=time.time(),algorithm='joint replay / training-free',choices=chosen,reference=refs,points=total,profile=sha(OUT/'DEVICE_MODEL.json'),first=sha(OUT/'FIRST_ROUND.csv'),code={f.name:sha(f) for f in CODE.glob('*.py')},initial=sha(OUT/'EXPERIMENT_LOCK.json')))
    print(total)
if __name__=='__main__':main()
