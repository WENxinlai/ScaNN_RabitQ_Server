from .reuse import *
from statistics import median
methods=['A0','full','bounded','cross','maximum','increment','adaptive']

def checklog(d,j,log,base=None):
    old=ref.locked(f'{d}/EQ_{j}')
    checks=dict(pseudo_gt=log['times']['gt']==old['old_gt'],ids=log['times']['ids']==old['old_ids'],
         decision=hashobj(log['decision'])==hashobj(old['previous']),
         history=hashobj(log['history'])==old['old_history_sha'],
         proof=hashobj(log['proof'])==old['new']['replay_proof_sha'],
         raw=not any(k.get('fp32_diff',0) for k in log['work']))
    if base is not None:
        for name in ('projection','layers','candidates'):
            checks[name]=[x[name] for x in log['traces']]==[x[name] for x in base['traces']]
    return dict(checks=checks,valid=all(checks.values()),work=log['work'],traces=log['traces'],
               decision=log['decision'],history_sha=hashobj(log['history']),proof_sha=hashobj(log['proof']))

def verify_encoding(c,s,expected):
    q,cols=context(c,s)
    cr=torch.empty(len(c.mapping),device='cuda')
    shared=project_all(q,cols,cr)
    stats=[]
    for x,col in zip(shared,cols):
        raw=v.project(q,col)
        count=0
        for p,r in zip(x.split(8192),raw.split(8192)):
            count+=int((p.view(torch.int32)!=r.view(torch.int32)).sum())
        stats.append(count)
        del raw
    del shared,cr
    idx=encode(c,s,True)
    actual=w.fingerprint(idx)
    return dict(valid=not any(stats) and actual==expected,raw_diffs=stats,hashes=actual)

def main(d):
    assert d in DSETS[:2]
    x,i,fold,hw=setup(d)
    c=snapshot(d,1,x,i);s=ref.locked(d+'/P_1')['s']
    def rec(key,fn):
        key=d+'/dev_'+key
        if done(key):return locked(key)
        release()
        try:
            r=fn()
        except torch.cuda.OutOfMemoryError as e:
            r=dict(valid=False,oom=str(e))
        print(key,r.get('valid'),r.get('checks'),flush=True)
        return seal(key,r)
    checks={}
    for m in methods+['instrument']:
        checks[m]=rec(m,lambda:checklog(d,1,select(c,fold,hw,m,True),checks.get('A0')))
        if m=='A0':assert checks[m]['valid']
    checks['A2']=rec('A2',lambda:verify_encoding(c,s,ref.locked(d+'/P_1')['hashes']))
    def trial(m):
        with w.Peak() as meter:
            start=sync_time()
            if m=='A2' or m=='encode0':
                idx=encode(c,s,m=='A2');log=None
            else:
                log=select(c,fold,hw,m)
            sec=sync_time()-start
        pk=archive.peak(meter)
        if log is not None:
            return dict(seconds=sec,peak=pk,work=log.get('work'),s=log['decision']['s'],
                 project=sum(x['project'] for x in log['visits']),ready=bool(log['decision']['s']))
        return dict(seconds=sec,peak=pk,s=s,ready=bool(idx))
    order=[m for m in methods if not checks[m].get('oom')]+['encode0','A2']
    for j in range(7):
        for m in order[::1 if j%2==0 else -1]:
            k=d+f'/pilot_{j}_{m}'
            if done(k):continue
            release()
            r=trial(m)
            w.check();seal(k,r)
            print(k,'%.4f'%r['seconds'],flush=True)
    summary={}
    for m in order:
        rows=[locked(d+f'/pilot_{j}_{m}') for j in range(1,7)]
        summary[m]=dict(valid=checks[m]['valid'] if m in checks else True,
                        seconds=median(x['seconds'] for x in rows),peak=max(x['peak']['nvml_peak_mib'] for x in rows))
    if not done(d+'/DEV'):seal(d+'/DEV',summary)
    print(summary)
if __name__=='__main__':main(sys.argv[1])
