"""Five-dataset view: symlink results to source records, never mix raw runs."""
import json,os,subprocess,sys
from .common import ROOT,dump

def main():
    out=ROOT/'V100/e2e_final/five_dataset_summary';sources={}
    for scope in ['stage2_local','stage2_text']:
        src=ROOT/'V100/e2e_final'/scope
        for kind in ['partition','query']:
            for result in (src/kind).glob('*/*/RESULT.json'):
                target=out/result.relative_to(src);target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists():target.symlink_to(result)
                assert target.resolve()==result.resolve()
                sources[str(target.relative_to(out))]=str(result)
    correction=ROOT/'V100/e2e_final/stage2_local/setup/CAGRA_MEMORY_CORRECTION.json'
    target=out/'setup/CAGRA_MEMORY_CORRECTION.json';target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():target.symlink_to(correction)
    dump(out/'SOURCES.json',sources)
    env=os.environ.copy();env['FINAL_E2E_SCOPE']='five_dataset_summary'
    subprocess.run([sys.executable,'-m','baseline.stpq.final_e2e.report'],env=env,cwd=ROOT,check=True)
if __name__=='__main__':main()
