"""CPU-only checks on the recorded timings, independent of the selector."""
from .common import *
from statistics import median
from collections import defaultdict
from .summarize import resample

def main():
    grid=defaultdict(dict)
    for r in table(OUT/'RAW_TRIALS.csv'):
        d,m,b,j=r['dataset'],r['method'],r['window'],int(r['j'])
        if j and r['valid']=='True':
            assert j not in grid[d,m,b]
            grid[d,m,b][j]=float(r['seconds'])*1000
    assert len(grid)==48
    for r in table(OUT/'ABLATION.csv'):
        d,m,b=r['dataset'],r['method'],r['window']
        t=grid[d,m,b]
        assert sorted(t)==[1,2,3,4,5,6]
        assert abs(median(t.values())-float(r['ms_median']))<1e-9
        for c in ['A0','N']:
            paired=[t[j]/grid[d,c,b][j] for j in range(1,7)]
            assert abs(median(paired)-float(r['vs_'+c+'_median']))<1e-9
            assert float(r['vs_'+c+'_lo'])<=median(paired)<=float(r['vs_'+c+'_hi'])
    q=table(OUT/'QUERY_REGRESSION.csv')
    trials=table(OUT/'QUERY_TRIALS.csv')
    assert len(q)==6 and len(trials)==144
    for r in q:
        for name,prefix in [('A4',''),('N','N_')]:
            t=[s for s in trials if s['method']==name and s['dataset']==r['dataset']
               and s['C']==r[prefix+'C'] and (name=='N' or r['R']==s['R'])]
            assert len(t)==12
            v=median(sum(float(z[c]) for c in ['t1','t2','t3'])/3 for z in t)
            assert abs(int(r['batch'])/v-float(r[prefix+'qps']))<1e-6
        assert r['id_match']=='True'
    assert np.shape(resample(6))==(2000,6)
    assert len(table(OUT/'DEDUP_TRIALS.csv'))==28
    assert len(table(OUT/'CORRECTNESS.csv'))==20 and len(table(OUT/'ID_POINTS.csv'))==30
    print('Checks passed for 48 build series, 144 ANN slots, 28 workflow observations and 30 ID points')
if __name__=='__main__':main()
