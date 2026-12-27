from .common import *
def register():
    verify_sources()
    if loc('LOCK').exists():return locked('LOCK')
    c={};dct={}
    for d,(tau,target,r) in WORK.items():
        p=old.locked(d+'/DEDUP_PLAN'); prior_run=old.locked(d+'/DEDUP')
        assert p['stamp']==prior_run['stamp']
        grid=[v for v in p['grid'] if v.get('tau')==tau and v['batch']==10000 and v['method']=='N']
        assert sorted(z['C'] for z in grid)==TCS
        pick=next(a for a in p['requests'] if (a['tau'],a['target'],a['batch'])==(tau,target,10000))
        assert pick['points']['F']['R']==r
        c[d]=dict(stamp=p['stamp'],gt=prior_run['gt_hash'],R=r,L=32,target=target,tau=tau,native=grid)
    for d in DIAG:
        z=prior.locked('INDEX_LOCK')['decisions'][d][1]
        plan=prior.locked(d+'/T2_PLAN')
        assert z['seed']==101 and not plan['expanded']
        assert sha(prior.CACHE/d/'P_2.npz')==z['state']
        assert min(int(v['seed']) for v in rows(Y/'REQUESTS_75.csv') if v['dataset']==d and v['joint']=='False')==101
        dct[d]=dict(state=z['state'],shapes=plan['shapes'],source=sha(Y/d/'T2_PLAN.json'),
                    reuse=plan['count'],new=153-plan['count'],L=LK[d],R=RS[d],targets=TARGETS[d])
    assert sum(v['new'] for v in dct.values())==281
    return seal('LOCK',dict(start=time.time(),approved=['C','D'],revisions=REVS,C=c,D=dct,top_c=TCS,
        ann=prior.locked('LOCK')['manifest'],protocol=sha(OUT/'PROTOCOL.md'),
        version=prior.locked('DECISION_LOCK'),P85_lock=sha(Y/'LOCK.json'),P8_lock=sha(X/'EXPERIMENT_LOCK.json'),
        gpu_files={f:sha(CODE/f) for f in ['common.py','measure.py','register.py','runner.py','run.sh']},
        limits=dict(devices=2,discovery_C=52,formal_cold=20,formal_hot=20,full_D=306,new_D=281,retest_D=6)))
if __name__=='__main__':register()
