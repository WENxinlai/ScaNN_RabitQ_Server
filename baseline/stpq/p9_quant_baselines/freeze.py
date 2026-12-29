from common import *
import subprocess
from baseline.stpq.p8_5_transfer import core as p
def git(where,*args):
    return subprocess.check_output(['git','-C',str(where),*args],text=True).strip()
srcs={k:git(tmp/k,'rev-parse','HEAD') for k in ['SAQ','RESQ']}
lock={}
for d,b in zip(ds,[[128,192],[128,320],[512,256],[512,256]]):
    i=p.locked(d+'/INPUT')['input']
    r=next(x for x in p.locked(d+'/BUILD_1')['rows'] if x['path']=='P')
    assert p.sha(p.CACHE/d/r['state'])==r['state_hash']
    lock[d]=dict(**{k:r[k] for k in ('s','bytes','centers','labels','originals','state_hash','pca','hashes')},
                 base_hash=i['base_hash'],meta=i['meta'],input=p.sha(p.path(d+'/INPUT')),mrq=b,test=p.old8.locked(d+'/TEST'))
assert not (out/'LOCK.json').exists()
save('LOCK.json',inputs=lock,p85=p.sha(p.path('DECISION_LOCK')),versions=srcs,git=git(ROOT,'rev-parse','HEAD'),protocol=p.sha(out/'PROTOCOL.md'))
(out/'LOCK.sha256').write_text(p.sha(out/'LOCK.json')+'\n')
