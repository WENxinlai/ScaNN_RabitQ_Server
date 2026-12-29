"""Separate base-only stage, including diagnostic projections outside timings."""
from .combo import *
from .dev import checklog,verify_encoding
from .probe import controls
def run(d):
    plan=locked('PLAN')
    assert sha(CODE/'combo.py')==locked('COMBO_LOCK')['sha']
    x,i,p,hw=setup(d)
    options=list(dict.fromkeys(u for u in ['A0',plan['method'],plan['A1'],plan['A1B']] if u))
    for j in range(1,6):
        key=d+f'/verify_{j}'
        if j!=1 and done(key):continue
        c=snapshot(d,j,x,i)
        old=ref.locked(d+f'/P_{j}')
        if not done(key):
            checks={}
            for m in options:
                if j==1 and done(d+'/dev_'+m):checks[m]=locked(d+'/dev_'+m)
                else:
                    release()
                    log=select(c,p,hw,m,audit=True)
                    checks[m]=checklog(d,j,log,checks.get('A0'))
                    del log
            if j==1 and done(d+'/dev_A2'):checks['A2']=locked(d+'/dev_A2')
            else:
                release();checks['A2']=verify_encoding(c,old['s'],old['hashes'])
            w.check()
            seal(key,dict(sha=old['state_hash'],checks=checks,seed=j+99))
            print(key,{m:x['valid'] for m,x in checks.items()},flush=True)
        if j==1:
            c.probe_width=old['log']['visits'][-1]['h']
            k=d+'/controls'
            if not done(k):
                release();seal(k,controls(c,old['s']))
            for m in ['instrument',plan['method']]:
                k=d+'/events_'+m
                if done(k):continue
                release()
                with w.Peak() as meter:
                    v=select(c,p,hw,m,profile=True)
                seal(k,dict(events=v['events'],visits=v['visits'],decision=v['decision'],seconds=v['seconds'],
                       peak=archive.peak(meter),work=v['work']))
        del c
    w.check()
    for key in ("controls","events_instrument","events_"+plan["method"]):locked(d+"/"+key)
if __name__=='__main__':run(sys.argv[1])
