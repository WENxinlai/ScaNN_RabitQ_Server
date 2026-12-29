"""Tenth pilot. Preserve the initial GEMM. Only after width expansion,
evaluate one complete wider GEMM, never splicing columns from the first."""
from . import reuse as impl
from .reuse import *
from .dev import checklog
from statistics import median

@lru_cache(None)
def local():
    src=inspect.getsource(impl.extend)
    changes=[
        ("method=='full' or", "method=='hybrid' and not old_h or method=='full' or"),
        ("method=='adaptive' and old_h>0","method in ('adaptive','hybrid') and old_h>0"),
        ("save_proj=method in","save_proj=(method=='hybrid' and old_h>0) or method in"),
        ("if z.audit and method in ('maximum','increment','adaptive')","if z.audit and method in ('maximum','increment','adaptive','hybrid')")]
    for old,repl in changes:
        assert src.count(old)==1
        src=src.replace(old,repl)
    env=vars(impl).copy()
    exec(src,env)
    fn=FunctionType(prefix.incremental.__code__,dict(vars(prefix),extend=env['extend']))
    return FunctionType(impl.select.__code__,dict(vars(impl),scan=fn),argdefs=impl.select.__defaults__)

def select(c,fold,hw,method='A0',audit=False,profile=False):
    fn=local() if method=='hybrid' else impl.select
    return fn(c,fold,hw,method,audit,profile)

def main(d):
    assert d in DSETS[:2]
    assert locked('COMBO_LOCK')['sha']==sha(__file__)
    x,i,p,hw=setup(d)
    c=snapshot(d,1,x,i)
    key=d+'/dev_hybrid'
    if not done(key):
        log=select(c,p,hw,'hybrid',True)
        meta=checklog(d,1,log,locked(d+'/dev_A0'))
        seal(key,meta);print(meta['checks'])
    for j in range(7):
        k=d+f'/pilot_{j}_hybrid'
        if done(k):continue
        release()
        with w.Peak() as meter:
            t=sync_time()
            log=select(c,p,hw,'hybrid');sec=sync_time()-t
        w.check()
        seal(k,dict(seconds=sec,peak=archive.peak(meter),work=log['work'],s=log['decision']['s'],
             project=sum(v['project'] for v in log['visits'])))
        print(k,sec)
if __name__=='__main__':main(sys.argv[1])
