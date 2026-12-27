"""Isolated checkpoint namespace. Never redirect writers into P8."""
from baseline.stpq.p8_system import common as old8
from baseline.stpq.p5_lite.common import *
import subprocess,sys,shutil,re
CODE=Path(__file__).resolve().parent
RUN=os.getenv("P85_RUN","run_20261227_01")
assert re.fullmatch(r'run_[0-9]{8}_[0-9]+',RUN)
OUT=ROOT/'V100/stpq/p8_5_transfer'/RUN
CACHE=Path('/tmp/lwx_p85_'+RUN[4:])
P8=old8.OUT
SEEDS=[100,101,102,103,104]
PARENT='4c7eea309e91d266a03604428c54aaf2d24854cd'
def readcsv(path):
    with path.open() as f:return list(csv.DictReader(f))
def path(k):return OUT/(k+'.json')
def seal(k,obj):
    p=path(k)
    if p.exists():raise FileExistsError(p)
    dump(p,obj)
    p.with_suffix('.sha256').write_text(sha(p)+'\n')
    return obj
def locked(k):
    p=path(k)
    if sha(p)!=p.with_suffix('.sha256').read_text().strip():raise ValueError(p)
    return read(p)
def init():
    if path('LOCK').exists():return locked('LOCK')
    assert old8.revision('branch','--show-current')=='main'
    assert not subprocess.call(['git','diff','--quiet',PARENT,'--',str(old8.CODE),str(P8)])
    a=old8.locked('EXPERIMENT_LOCK')
    assert read(P8/'AUDIT.json')['execution']=='PASS'
    for k,h in a['inherited'].items():
        assert sha(ROOT/k)==h,k
    entry={}
    for d in DATASETS:
        x=old8.locked(d+'/INPUT');i=x['input']
        assert i['targets']==TARGETS[d] and i['C']==TCS and i['R']==RS[d] and i['L']==LK[d]
        assert Path(i['base']).exists()
        seal(d+'/INPUT',x)
        entry[d]=dict(config=sha(path(d+'/INPUT')),test=old8.locked(d+'/TEST'),n=len(old8.points(i)))
    assert sum(x['n'] for x in entry.values())==267
    seal('MODEL',old8.locked('MODEL'))
    return seal('LOCK',dict(time=time.time(),approved=True,parent=PARENT,head=old8.revision('rev-parse','HEAD'),
         inputs=entry,manifest=readcsv(P8/'INPUTS.csv'),inherited=sha(P8/'EXPERIMENT_LOCK.json'),
         model=sha(path('MODEL')),seeds=SEEDS,secondary_seed=2026,train=[None,512000],protocol=sha(OUT/'PROTOCOL.md'),
         limits=dict(partitions=42,rerank=18,control=42,route=182,builds=105,warmups=21,
                     full=801,limited=540,extension=576,native=91,paired=165),
         codes={s.name:sha(s) for s in CODE.iterdir() if s.suffix in ('.py','.sh')}))
def decide():
    if path('DECISION_LOCK').exists():return locked('DECISION_LOCK')
    rows={d:locked(d+'/DEV') for d in DATASETS}
    priority=DATASETS[:4]
    times={k:np.mean([np.median(rows[d][k]['parts']) for d in priority]) for k in 'XY'}
    def ok(d):
        x,y=(rows[d][k]['log'] for k in 'XY')
        i=locked(d+'/INPUT')['input']
        return not x['decision']['s'] or (y['tier']==1 and y['decision']['bytes']<=i['meta']['cap_bytes']
                and len(y['decision']['proxy'])==len(i['targets']))
    passed={d:bool(ok(d)) for d in priority}
    mode='Y' if all(passed.values()) and times['Y']<times['X'] else 'X'
    reviews=[r[mode]['review'] for r in rows.values()]
    changes=sum(r['change'] for r in reviews)
    assert all(not x[mode]['review']['change'] or x[mode]['log']['tier']==2 for x in rows.values())
    return seal('DECISION_LOCK',dict(time=time.time(),mode=mode,review=bool(changes),changes=changes,eligible=passed,
             seconds=times,source={d:sha(path(d+'/DEV')) for d in rows},protocol=sha(path('LOCK'))))
def index_lock():
    if path('INDEX_LOCK').exists():return locked('INDEX_LOCK')
    decisions={}
    for d in DATASETS:
        trials=[]
        for j in range(1,6):
            k=d+f'/BUILD_{j}';rec=locked(k)
            row=next(x for x in rec['rows'] if x['path']=='P')
            assert sha(CACHE/d/row['state'])==row['state_hash']
            trials.append(dict(seed=rec['seed'],digest=sha(path(k)),P=row['s'],B=row['single']['s'],
                reference=old8.locked('CONTROLS')[d],state=row['state_hash'],hashes=row.get('hashes')))
        decisions[d]=trials
    seal('INDEX_LOCK',dict(time=time.time(),version=sha(path('DECISION_LOCK')),decisions=decisions))
if __name__=='__main__':{'init':init,'decide':decide,'index':index_lock}[sys.argv[1]]()
