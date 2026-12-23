"""Create a new immutable protocol for replication, never reuse result files."""
from .common import *
def main():
    initial=OUT.parent/'run_20261223_01'
    assert OUT!=initial and not (OUT/'EXPERIMENT_LOCK.json').exists()
    a=read(initial/'EXPERIMENT_LOCK.json')
    assert sha(initial/'EXPERIMENT_LOCK.json')==(initial/'EXPERIMENT_LOCK.sha256').read_text().strip()
    subprocess.check_call(['git','merge-base','--is-ancestor',a['head'],'HEAD'])
    for f,h in read(initial/'AUDIT.json')['code'].items():assert sha(CODE/f)==h
    (OUT/'logs').mkdir(parents=True,exist_ok=True)
    shutil.copyfile(initial/'PROTOCOL.md',OUT/'PROTOCOL.md')
    protected=read(P6/'PREFLIGHT.json')['protected']
    for p in [PREV,P6,ROOT/'baseline/stpq/p6_build_profile',ROOT/'baseline/stpq/p6_3a_precision',ROOT/'baseline/stpq/p4_mode_a']:
        protected.update({str(f):sha(f) for f in p.rglob('*') if f.is_file() and '__pycache__' not in f.parts})
    dump(CACHE/'protected.json',protected)
    a.update(start=time.time(),replication_of=sha(initial/'EXPERIMENT_LOCK.json'),head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        tracked=subprocess.check_output(['git','status','--short','-uno'],text=True),protected=sha(CACHE/'protected.json'),
        initial_code={p.name:sha(p) for p in CODE.iterdir() if p.is_file()})
    seal('EXPERIMENT_LOCK',a)
if __name__=='__main__':main()
