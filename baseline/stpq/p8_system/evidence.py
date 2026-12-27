"""Read-only historical diagnosis. Never import from the selector."""
from .common import *
from baseline.stpq.p7_auto_split.common import table

def audit():
    assert revision('branch','--show-current')=='main'
    assert revision('rev-parse',PARENT)==PARENT
    for rev in ('317b16b7','c670b825','1080895c','cb82b6ff'):
        subprocess.run(['git','merge-base','--is-ancestor',rev,PARENT],check=True)
    a=previous.lock75()
    assert previous.lock75('IMPLEMENTATION')['stage']==2
    b=previous.lock75('SELECTOR_LOCK')
    assert sha(previous.p7.CACHE/'encoder.so')==a['p7_encoder']
    assert read(P76/'AUDIT.json')['execution']=='PASS'
    runs=table(P76/'REBUILD_75.csv')
    main=table(P76/'MAIN.csv')
    build=table(P76/'BUILD_SUMMARY.csv')
    assert (len(runs),len(main),len(build))==(75,15,7)
    hist=[];inputs=[];deep=[]
    for d in DATASETS:
        i=a['inputs'][d];m=i['meta'];cap=m['cap_bytes']
        assert i['targets']==TARGETS[d] and i['R']==RS[d] and i['L']==LK[d] and i['C']==TCS
        assert previous.lock75(d+'/INPUT')==i
        for k in ['partition','pca']:
            assert sha(i[k])==i[k+'_sha256']
        assert Path(i['base']).is_file()
        s=b['decisions'][d]['V2']['s']
        assert all(resident(m,s)==int(r['bytes']) for r in main if r['dataset']==d)
        inputs.append(dict(dataset=d,n=m['n'],nonzero=m['nonzero_n'],D=m['d'],queries=i['batch'],
            targets=i['targets'],R=i['R'],L=i['L'],points=len(points(i)),B0=cap,Bmax=6*cap//5,
            old_shape=s,eta=previous.lock75(d+'/PARAMS')['eta'],base_sha=i['base_hash'],
            query_sha=a['formal'][d]['query_hash'],GT_sha=a['formal'][d]['gt_hash']))
        for j in range(1,6):
            state=previous.CACHE/d/f'state_{j}.npz'
            trial=previous.lock75(f'{d}/BUILD_{j}')
            row=next(z for z in trial['paths'] if z['way']=='auto')
            z=row['selection'];decision=z['decision']
            valid=state.is_file() and sha(state)==row.get('state_hash')
            if valid:
                with np.load(state) as f:
                    assert ah(f['centers'])==row['centers'] and ah(f['p'])==row['pca']
                    assert len(f['labels'])==m['n'] and len(f['ev'])==m['d']
            rr=[x for x in runs if x['dataset']==d and int(x['trial'])==j]
            hist.append(dict(dataset=d,trial=j,tier=z['tier'],shape=decision['s'],
                state_verified=valid,state_sha=row.get('state_hash'),shadow=risk(z),
                eligible=decision.get('eligible'),J_margin=decision.get('margin'),
                predicted_CR=[p[1:] for p in decision.get('proxy',[])],
                windows=[(v['window'],v['maxC'],v['n_replayed']) for t in z['tiers'] for v in t['visits']],
                peak_recall=max(float(x['max_recall']) for x in rr),
                missed=[x['target'] for x in rr if x['passed']!='True']))
            for x in rr:
                if d=='DEEP256' and x['target']=='0.97':
                    import ast
                    h=ast.literal_eval(x['s'])[0];rh=ast.literal_eval(x['ref'])[0]
                    deep.append(dict(**x,hC=h*int(x['C']),ref_hC=rh*int(x['ref_C']),
                        hM=h*float(x['chosen_scans']),ref_hM=rh*float(x['ref_scans'])))
    assert sum(x['points'] for x in inputs)==267
    for name,rows in [('INPUTS',inputs),('HISTORICAL_STATES',hist),('P76_DEEP',deep)]:
        dst=OUT/(name+'.csv')
        if not dst.exists():csv_write(dst,rows)
    print('states verified',sum(r['state_verified'] for r in hist),'of',len(hist))
    print('datasets',[(x['dataset'],x['points'],x['old_shape']) for x in inputs])
    print('prior false passes', [x for x in hist if x['missed']])

if __name__=='__main__':audit()
