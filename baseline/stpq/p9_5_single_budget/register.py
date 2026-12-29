from .common import *
from baseline.stpq.p7_5_auto_split.rules import space
from baseline.stpq.p5_lite.common import resident
from fractions import Fraction
import subprocess
def setup():
    assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='main'
    for c in ['17b04a4fe80ae72f538da1f2b57ca53ce10c98c0','4e6cca0bc88cf844ab0fa9683ff605ab54158152','f21d024b']:
        subprocess.run(['git','merge-base','--is-ancestor',c,'HEAD'],check=True)
    assert read(P9/'AUDIT.json')['complete']
    hw=smq.model()
    assert all(hw[k]==old.locked('MODEL')[k] for k in hw)
    rows=[]; inputs={};tests=[]
    for d in DATASETS:
        rec=old.locked(d+'/INPUT');i=rec['input'];meta=i['meta'];D=meta['d']
        inputs[d]=dict(input=sha(old.path(d+'/INPUT')),base=i['base_hash'],fold=rec['fold'],
            test=old.old8.locked(d+'/TEST'),states=[])
        for j in range(1,6 if d in CORE else 2):
            z=hist(d,j)
            state=old.CACHE/d/z['state']
            assert sha(state)==z['state_hash']
            inputs[d]['states'].append(z['state_hash'])
        with np.load(old.CACHE/d/'P_1.npz') as a:ev=a['ev']
        for b in [6,7,7.5,8,9.75,10]:
            grid=smq.space(ev,clean(i)['meta'],b,hw)
            other=[(h,m,D-h-m) for m in range(32,D,32) for h in range(32,257,32)
                   if D-h-m>=32 and Fraction(4*D+12*h+4*m,D)<=Fraction(str(b))]
            assert sorted(other)==list(grid)
            if b==8:assert all(t>=2*h for h,m,t in grid)
            tests.append(dict(dataset=d,budget=b,count=len(grid),max_h=max((s[0] for s in grid),default=None)))
        for pct,b in [(100,8)]+([] if d in CORE else [(120,9.75)]):
            ref=space(ev,i,pct,hw)
            new=smq.space(ev,clean(i)['meta'],b,hw)
            diff=dict(old_only=sorted(ref.keys()-new.keys()),new_only=sorted(new.keys()-ref.keys()))
            record=dict(dataset=d,pct=pct,B_avg=b,old_count=len(ref),new_count=len(new),**diff,
                same_order=list(ref)==list(new),same_stats=ref==new,old_sha=hashobj(list(ref)),new_sha=hashobj(list(new)))
            rows.append(record)
            if not ready(d+'/SPACE_'+str(pct)):
                seal(d+'/SPACE_'+str(pct),dict(old=list(ref.values()),new=list(new.values())))
    assert not list(smq.legal(256,5)) and not list(smq.legal(64,16))
    for D in [256,512,768,960,1536]:
        for s in smq.legal(D,16):
            h,m,t=s; b=Fraction(16*h+8*m+4*t,D)
            assert (t>=2*h)==(b<=8)
            assert s in smq.legal(D,b) and s not in smq.legal(D,b-Fraction(1,10**18))
    for invalid in [0,-1,'NaN','inf',True]:
        try:smq.budget(invalid)
        except (ValueError,TypeError):continue
        raise AssertionError(invalid)
    write('CANDIDATE_SPACE',rows);write('BUDGET_TESTS',tests)
    print([(x['dataset'],x['new_count'],x['same_order'],x['same_stats']) for x in rows])
    pt=table(old.OUT/'REQUESTS_75.csv')
    points=[{k:x[k] for k in ['dataset','seed','target','P_C','P_R','N_C']} for x in pt if x['dataset'] in CORE]
    assert len(points)==30
    lock=dict(protocol=sha(OUT/'PROTOCOL.md'),code=sourcefiles(),git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        inputs=inputs,query_points=points,requests=sha(old.OUT/'REQUESTS_75.csv'),cohere=sha(FE/'COHERE/POINTS.json'),
        p9=sha(P9/'SHA256SUMS'),laion=[[32,128],[48,128],[96,256]],seeds=list(range(100,105)),
        candidates=sha(OUT/'CANDIDATE_SPACE.csv'),confirmed=True)
    if not ready('LOCK'):seal('LOCK',lock)
    else:assert all(locked('LOCK')[k]==v for k,v in lock.items() if k!='git')
if __name__=='__main__':setup()
