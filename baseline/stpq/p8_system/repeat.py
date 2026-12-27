"""Re-register the identical approved protocol after the P8 delivery commit."""
from .common import *
from .evidence import audit

def main():
    assert RUN!='run_20261226_01'
    src=OUT.parent/'run_20261226_01'
    audit()
    def copy_input(name):
        f=src/(name+'.json')
        assert sha(f)==f.with_suffix('.sha256').read_text().strip()
        obj=read(f)
        if not (OUT/(name+'.json')).exists():seal(name,obj)
        else:assert locked(name)==obj
    subprocess.run(['git','merge-base','--is-ancestor',PARENT,'HEAD'],check=True)
    for doc in ('PROTOCOL.md','INPUT_DIFFERENCES.md'):
        if not (OUT/doc).exists():(OUT/doc).write_bytes((src/doc).read_bytes())
    file=src/'EXPERIMENT_LOCK.json'
    assert sha(file)==file.with_suffix('.sha256').read_text().strip()
    reg=read(file)
    assert sha(OUT/'PROTOCOL.md')==reg['protocol']
    for k,v in reg['inherited'].items():assert sha(ROOT/k)==v
    for k in ['MODEL','CONTROLS']+[d+'/INPUT' for d in DATASETS]:copy_input(k)
    for k,v in reg['implementation'].items():assert sha(CODE/k)==v
    seal('EXPERIMENT_LOCK',dict(reg,time=time.time(),replay_of=sha(file),git_start=revision('rev-parse','HEAD')))
if __name__=='__main__':main()
