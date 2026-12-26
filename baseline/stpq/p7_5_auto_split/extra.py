"""Post-lock diagnostics on deployment, independent of the decisions."""
from .results import *
from .rules import *
def observations():
    hist=[];drift=[];scope=[];tuning=[];uncertain=[];costs=[]
    for d in DATASETS:
        pool=getpool(d)
        g=lock75(d+'/INPUT')['targets']
        idx=lock75(d+'/INPUT')
        pairfile=OUT/d/'PAIRED.json'
        if not pairfile.exists():continue
        for j in range(0,6):
            tmp=readfresh(d,j) if j else pool
            for (s,tc,r),x in tmp.items():
                if s and j==0 and r==128 and tc in [64,96,128,256] and d=='COHERE' and s[0] in (160,192):
                    hist.append(dict(s=s,bytes=x['bytes'],bits=config(s)['average_bits'],C=tc,R=r,recall=x['recall'],scans=x['scans'],qps=x['qps'],U=x['U'],A=x['A'],S=x['S'],rerank=x['rerank_loss']))
            if j:
                r=next(y for y in lock75(d+'/BUILD_'+str(j))['paths'] if y['way']=='auto')
                b=read(OUT/d/'DECISIONS.json')
                z=r['p7']['points']
                for point in z:
                    frozen=next((a for a in p7.locked('SELECTOR_LOCK')['choices'][d]['120']['points'] if a['target']==point['target']),{})
                    drift.append(dict(dataset=d,trial=j,target=point['target'],p7_s=r['p7']['s'],new=r['s'],frozen=b['choices']['120'][b['main']]['s'],old_frozen=frozen.get('s'),old_c=point['C'],old_r=point['R'],p7_unchanged=frozen.get('s')==r['p7']['s'],predicted=point['F'],calibration_s=r['selection']['seconds']))
        for path in [*sorted((OUT/d/'new').glob('*.json')),*sorted((OUT/d).glob('fresh_*/*.json')),pairfile]:
            a=read(path)
            tuning.append(dict(dataset=d,scope=path.parent.name,file=path.name,points=len(a['points']),measurement_wall_s=a['timing_s'],end=a['time']))
        for z in read(pairfile)['points']:
            if not z['s']:
                rep=z['repeat_hits']
                uncertain.append(dict(dataset=d,C=z['C'],repeats=rep,change=max(rep)-min(rep),crosses=[x for x in g if min(rep)<x*10*idx['batch']<=max(rep)]))
        for bucket in [100,120]:
            by=read(OUT/d/'CALIBRATION.json')
            for m in ('A','B','p7','full'):
                k=[a for a in by if a['budget']==bucket and a['method']==m and a['trial']==1][0]
                s=k['decision']['s']
                for goal in g:
                    chosen=best(pool,s,goal) if s else None
                    scope.append(dict(dataset=d,budget=bucket,method=m,s=s,target=goal,known=bool(s and any(key[0]==tuple(s) for key in pool)),C=chosen[1] if chosen else None,R=chosen[2] if chosen else None,qps=pool[chosen]['qps'] if chosen else None))
        for r in table(OUT/d/'CONTROL.csv') if (OUT/d/'CONTROL.csv').exists() else []:costs.append(dict(dataset=d,**r))
    for k,arr in dict(COHERE_CONTROL=hist,DRIFT=drift,SWEEP_COST=tuning,NATIVE_REPEATS=uncertain,WIDTH_SCOPE=scope,CONTROL_SUMMARY=costs).items():
        if arr:csv_write(OUT/(k+'.csv'),arr)
if __name__=='__main__':observations()
