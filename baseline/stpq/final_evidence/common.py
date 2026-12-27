"""SpectraDedup evidence pack. Historical outputs are strictly read-only."""
import os,sys,time,subprocess,csv,json,re,hashlib
from pathlib import Path
from baseline.stpq.p5_lite.common import ROOT,DATASETS,TARGETS,LK,TCS,RS,read,dump,sha,ah,csv_write,np,resident,config,PY
from baseline.stpq.p8_5_transfer import core as prior
from baseline.stpq.p8_system import common as old
from baseline.stpq.p8_system.tables import matched,dist,time_ci,passes
RUN=os.environ.get('EVIDENCE_RUN','run_20261227_01')
assert re.fullmatch('run_[0-9]{8}_[0-9]+',RUN)
CODE=Path(__file__).resolve().parent
OUT=ROOT/'V100/stpq/final_evidence'/RUN
TMP=Path('/tmp/lwx_final_evidence_'+RUN[4:])
Y=prior.OUT
X=old.OUT
G=old.P76
W=ROOT/'V100/stpq/why_faster_than_cuvs'
REVS={'P85':'17b04a4fe80ae72f538da1f2b57ca53ce10c98c0','P8':'4c7eea309e91d266a03604428c54aaf2d24854cd','P76':'8a07a459fa81bd9c6f643e424b466f5d647bc0b7'}
WORK={'COHERE':(.925,.95,32),'LAION_S100':(.90,.99,128)}
DIAG=['DEEP256','GIST']
def rows(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def table(k,rs):
    if rs:csv_write(OUT/(k+'.csv'),rs)
def loc(k):return OUT/(k+'.json')
def seal(k,v):
    p=loc(k)
    if p.exists():raise FileExistsError(p)
    dump(p,v);p.with_suffix('.sha256').write_text(sha(p)+'\n')
    return v
def locked(k):
    p=loc(k)
    assert sha(p)==p.with_suffix('.sha256').read_text().strip(),k
    return read(p)
def rel(p):return str(Path(p).relative_to(ROOT))
def key(v):return (tuple(v['s']),v['C'],v['R'])
def ready(p):
    return json.loads(json.dumps(p,default=lambda v:v.tolist()))
def poolbest(pool,s,g):
    ok=[k for k,v in pool.items() if k[0]==tuple(s or []) and v['recall']>=g]
    return min(ok,key=lambda k:(-pool[k]['qps'],k[1],k[2]),default=None)
def winner(pool,goals,cap):
    shapes=sorted({k[0] for k,v in pool.items() if k[0] and v['bytes']<=cap})
    scores={s:[poolbest(pool,s,g) for g in goals] for s in shapes}
    best=[max((pool[z[i]]['qps'] for z in scores.values() if z[i]),default=None) for i in range(len(goals))]
    ratios={s:min(pool[k]['qps']/b for k,b in zip(z,best)) for s,z in scores.items() if all(z)}
    pick=min(ratios,key=lambda s:(-ratios[s],pool[scores[s][0]]['bytes'],s),default=None)
    return pick,ratios,scores
def verify_sources():
    assert old.revision('branch','--show-current')=='main'
    for name,r,c in [('P85',Y,prior.CODE),('P8',X,old.CODE),('P76',G,ROOT/'baseline/stpq/p7_6_budget')]:
        subprocess.run(['git','diff','--quiet',REVS[name],'--',str(c),str(r)],check=True)
        assert read(r/'AUDIT.json')['execution']=='PASS'
    for p,h in read(Y/'AUDIT.json')['artifacts'].items():assert sha(Y/p)==h,p
    for p,h in read(Y/'AUDIT.json')['code'].items():assert sha(prior.CODE/p)==h,p
    for p,h in old.locked('EXPERIMENT_LOCK')['inherited'].items():assert sha(ROOT/p)==h,p
    assert prior.locked('DECISION_LOCK')['mode']=='Y' and prior.locked('DECISION_LOCK')['review']
    assert prior.locked('LOCK')['seeds']==list(range(100,105))
    return True
