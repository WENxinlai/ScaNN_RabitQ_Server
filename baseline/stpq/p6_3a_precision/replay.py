"""Re-lock an identical, fresh replication on a descendant commit."""
from .common import *
import shutil

def main():
    assert RUN!='run_20261223_01'
    parent=OUT.parent/'run_20261223_01'
    obj=read(parent/'EXPERIMENT_LOCK.json')
    assert sha(parent/'EXPERIMENT_LOCK.json')==(parent/'EXPERIMENT_LOCK.sha256').read_text().strip()
    subprocess.check_call(['git','merge-base','--is-ancestor',obj['head'],'HEAD'])
    for p,h in obj['code'].items():
        if sha(p)!=h:assert Path(p).name=='worker.py' and ah(np.frombuffer(Path(p).read_bytes()+b'\n',dtype=np.uint8))==h
    CACHE.mkdir(parents=True,exist_ok=False)
    OUT.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(parent/'PROTOCOL.md',OUT/'PROTOCOL.md')
    sources=[]
    for path in [P6,P2,P4,ROOT/'baseline/stpq',ROOT/'baseline/query_kernels']:
        sources.extend(p for p in path.rglob('*') if p.is_file() and '__pycache__' not in p.parts and CODE not in p.parents)
    dump(CACHE/'protected.json',{str(p):sha(p) for p in sources})
    obj.update(replicates=sha(parent/'EXPERIMENT_LOCK.json'),head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        code={str(p):sha(p) for p in CODE.glob('*.py')},tracked=subprocess.check_output(['git','status','--short','-uno'],text=True),
        protected=sha(CACHE/'protected.json'),start=time.time(),free=shutil.disk_usage(ROOT).free)
    dump(OUT/'EXPERIMENT_LOCK.json',obj)
    (OUT/'EXPERIMENT_LOCK.sha256').write_text(sha(OUT/'EXPERIMENT_LOCK.json')+'\n')
if __name__=='__main__':main()
