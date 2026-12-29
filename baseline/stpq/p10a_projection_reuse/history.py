"""Read archived metadata only. No torch, new measurements or query data."""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
RUNS=ROOT/'V100/stpq'
OUT=RUNS/'p10a_projection_reuse/run_20261229_01'
P95=RUNS/'p9_5_single_budget/run_20261229_01'
P76=RUNS/'p7_6_budget/run_20261226_01'
SETS=('DEEP256','DBPEDIA','COHERE','GIST')
CACHE=Path('/tmp/lwx_p95_20261229_01')

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()

def read(p):
    return json.loads(p.read_text())

def put(name,rows):
    path=OUT/name
    with path.with_suffix('.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    path.with_suffix('.tmp').replace(path)

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    archived={key:digest for digest,key in (line.split('  ',1) for line in (P95/'SHA256SUMS').read_text().splitlines())}
    checked={}
    def load(k):
        p=P95/k
        assert sha(p)==archived[k],k
        checked[k]=archived[k]
        return read(p)
    lock=load('LOCK.json')
    for k,h in lock['code'].items():
        assert sha(ROOT/k)==h,k
    with (P95/'BUILD_TRIALS.csv').open() as f:
        trials={(r['dataset'],r['path'],int(r['j'])):r for r in csv.DictReader(f)}
    assert sha(P95/'BUILD_TRIALS.csv')==archived['BUILD_TRIALS.csv']
    visits=[]; summaries=[]; old=[]; states=[]
    for d in SETS:
        prev=P76/d/'REUSE.json'
        obj=read(prev)
        old.append(dict(dataset=d,source=str(prev.relative_to(ROOT)),sha256=sha(prev),shape=obj['s'],
            eligible=obj['eligible'],same_ids=obj['results'][0][0]==obj['results'][1][0],
            same_candidates=obj['results'][0][1]==obj['results'][1][1],**obj['diff']))
        for path in ('B2','P'):
            for j in range(1,6):
                src=f'{d}/{path}_{j}.json'
                a=load(src)
                row=trials[d,path,j]
                D=sum(a['s'])
                if path=='P':
                    f=CACHE/d/a['state']
                    assert sha(f)==a['state_hash']
                    t=load(f'{d}/EQ_{j}.json')
                    q=load(f'{d}/QUERY_{j}.json')
                    assert a['hashes']==t['fields']
                    assert all(v['old_rebuilt']==v['new_snapshot']==v['fresh'] for v in q['ids'])
                    states.append(dict(dataset=d,seed=a['seed'],state=str(f),sha256=a['state_hash'],
                        labels=a['labels'],centers=a['centers'],pca=a['pca'],mapping=a['mapping'],
                        targets=len(q['ids']),ids_sha=t['old_ids'],gt_sha=t['old_gt'],source=src))
                log=a['log'];vs=log['visits']
                assert float(row['seconds'])==a['seconds']
                assert abs(float(row['project_s'])-sum(v['project'] for v in vs))<1e-9
                # At fixed C this implementation repeats deterministic topk on the same
                # scores. Counts alone do not prove that routed row identities match.
                assert len({v['maxC'] for v in vs})==1
                ranges=[v['projection_ranges'] for v in vs]
                assert all(rr==[[0,v['h'],v['projected_rows']]] for rr,v in zip(ranges,vs))
                assert len({v['projected_rows'] for v in vs})==1
                n=vs[0]['projected_rows']
                work=0;largest=0
                for k,v in enumerate(vs,1):
                    h=v['h']
                    visits.append(dict(dataset=d,source=src,window=path,trial=j,seed=a['seed'],
                        D=D,visit=k,width=h,C=v['maxC'],rows=n,row_tiles=math.ceil(n/32768),
                        project_ms=1000*v['project'],base_gemm_flops=2*n*D*h,
                        duplicate_columns_if_same_rows=min(h,largest),route_resets=v['route_resets'],
                        scan_pairs=v['pairs'],replay_rows=v['encoded']))
                    work+=h;largest=max(largest,h)
                summaries.append(dict(dataset=d,window=path,trial=j,seed=a['seed'],D=D,
                    width_sequence='/'.join(str(v['h']) for v in vs),visits=len(vs),total_row_projections=n*len(vs),
                    repeated_row_fraction_if_same_rows=1-1/len(vs),base_gemm_gflops=2*n*D*work/1e9,
                    repeated_gemm_fraction_if_same_rows=1-largest/work,fp32_residual_MiB=4*n*D/2**20,
                    projection_ms=1000*float(row['project_s']),calibration_ms=log['seconds']*1000,
                    encoding_ms=1000*float(row['encoding_s']),wall_ms=1000*a['seconds']))
    assert len(states)==20 and sum(x['targets'] for x in states)==30
    put('HISTORICAL_VISITS.csv',visits)
    put('HISTORICAL_WORK.csv',summaries)
    put('HISTORICAL_REUSE.csv',old)
    put('SNAPSHOTS.csv',states)
    for d in SETS:
        for mode in ('P','B2'):
            rows=[x for x in summaries if (x['dataset'],x['window'])==(d,mode)]
            metrics=('projection_ms','calibration_ms','encoding_ms','wall_ms')
            print(d,mode,rows[0]['width_sequence'],*[round(statistics.median(x[k] for x in rows),3) for k in metrics])
    print(len(checked),'archived JSON files checked')
if __name__=='__main__':main()
