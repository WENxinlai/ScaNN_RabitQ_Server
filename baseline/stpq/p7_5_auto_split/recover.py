"""Versioned recovery of incomplete trial 1. No query was opened."""
from .common import *
def recover():
    sel=lock75('SELECTOR_LOCK')
    assert not list(OUT.glob('*/TEST_READ.json'))
    issues=[]
    for d in DATASETS:
        src=CACHE/d/'state_1.npz'
        if not src.exists():continue
        assert not (OUT/d/'BUILD_1.json').exists()
        assert not (CACHE/d/'aborted.npz').exists()
        src.rename(CACHE/d/'aborted.npz')
        logs=list((OUT/'logs').glob('rebuild_'+d+'_*.log'))
        assert len(logs)==1
        issues.append(dict(dataset=d,trace=logs[0].read_text().split('Traceback')[-1],sha=sha(CACHE/d/'aborted.npz')))
        for ext in ('.json','.sha256'):
            (OUT/d/('BUILD_0'+ext)).rename(OUT/d/('ABORTED_WARMUP'+ext))
    seal('RECOVERY',dict(time=time.time(),formal_exposure=False,issues=issues,reason='Selector input guard denied reopening a just-written NPZ for hashing. Hash serialized bytes before writing. Repeat warmup and full pairs.',old=sel['code']['rebuild.py'],new=sha(CODE/'rebuild.py')))
    sel['code']['rebuild.py']=sha(CODE/'rebuild.py')
    seal('SELECTOR_LOCK_V2',dict(**sel,previous=sha(OUT/'SELECTOR_LOCK.json'),recovery=sha(OUT/'RECOVERY.json'),resealed=time.time()))
if __name__=='__main__':recover()
