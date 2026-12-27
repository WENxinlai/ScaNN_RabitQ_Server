"""Read-only analysis of archived aggregate tables. No test vectors."""
from .core import *
def history():
    files=[P8/(k+'.csv') for k in ['MAIN','GRID','BUILD_SUMMARY','REBUILD_75','PARTITION_COST','ROUTES']]
    old=ROOT/'V100/partition_opt/e2e/ALL_POINTS.csv'
    files.extend([old,ROOT/'draw/draw_partition_quality_presentation.py',P8/'REPORT.md',P8/'METHOD.md',P8/'AUDIT.json'])
    csv_write(OUT/'REUSE.csv',[dict(source=str(k.relative_to(ROOT)),sha256=sha(k),rows=len(readcsv(k)) if k.suffix=='.csv' else None) for k in files])
    grid=readcsv(P8/'GRID.csv')
    summary=[];comparisons=[];traces=[]
    assert len(grid)==892
    for d in DATASETS:
        f=next(x for x in old8.locked(d+'/BUILD_1')['rows'] if x['path']=='F')
        for level,tier in enumerate(f['selection']['tiers'],1):
            for step in tier['visits']:
                traces.append(dict(dataset=d,tier=level,window=step['window'],limit=step['maxC'],
                     h_scanned=[v[0] for v in step['scans']],n_replayed=step['n_replayed'],s=tier['decision']['s']))
        for g in TARGETS[d]:
            rep=next(x for x in readcsv(P8/'MAIN.csv') if x['dataset']==d and float(x['target'])==g)
            comparisons.append({k:v for k,v in rep.items() if k in ['dataset','target'] or k.startswith(('SQ_','FS_','FQ_'))})
            for method in ['Q','S','F','N','route_Q','route_F']:
                route=method.startswith('route')
                rows=[r for r in (readcsv(P8/'ROUTES.csv') if route else grid)
                      if r['dataset']==d and r['path']==method[-1]]
                metric='U' if route else 'recall'
                ok=[x for x in rows if float(x[metric])>=g]
                a=min(ok,key=lambda x:(float(x['scans']),int(x['C'])),default={}) if method!='N' else {}
                b=max(ok,key=lambda x:float(x['qps']),default={}) if not route else {}
                maximum=max(float(x[metric]) for x in rows)
                summary.append(dict(dataset=d,target=g,path=method,max_recall=maximum,
                    C_at_max=min(int(x['C']) for x in rows if float(x[metric])==maximum),
                    min_M=a.get('scans'),C_min_M=a.get('C'),R_min_M=a.get('R'),
                    fast_M=b.get('scans'),fast_C=b.get('C'),fast_R=b.get('R'),fast_qps=b.get('qps'),fast_recall=b.get(metric)))
    csv_write(OUT/'P8_ACCESS.csv',summary)
    csv_write(OUT/'P8_PAIRED.csv',comparisons)
    csv_write(OUT/'P8_WINDOWS.csv',traces)
    # Summary rows are retained even when no measured point reaches the goal.
if __name__=='__main__':history()
