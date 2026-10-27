"""Run confirmed LAION/SIFT allocation measurements in isolated serial workers."""
import argparse
import json
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[3]


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',gpu=a.gpu,runs=[])
    def save(): (a.output/'STATUS.json').write_text(json.dumps(state,indent=2)+'\n')
    save()
    try:
        for ds in ['SIFT','LAION']:
            for method in ['ours','cagra']:
                prefix=ROOT/'.conda/envs'/('TCR' if method=='ours' else 'cuvs_env')
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,PYTHONPATH=str(ROOT),OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',
                    CUDA_HOME=str(prefix),TORCH_CUDA_ARCH_LIST='7.0',MAX_JOBS='4',
                    PATH=str(prefix/'bin')+':'+os.environ['PATH'],LD_LIBRARY_PATH=str(prefix/'lib')+':'+os.environ.get('LD_LIBRARY_PATH',''))
                for rep in range(3):
                    name=f'{ds}_{method}_{rep}';state['current']=name;save();print('START',name,flush=True)
                    cmd=[str(prefix/'bin/python'),'-m','baseline.similarity_join_analysis.memory.extend',
                         '--dataset',ds,'--method',method,'--output',str(a.output/f'{name}.json')]
                    with (a.output/f'{name}.log').open('x') as log:
                        subprocess.run(cmd,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
                    r=json.loads((a.output/f'{name}.json').read_text());assert r['status']=='completed'
                    state['runs'].append(dict(name=name,eligible=r['eligible_for_equal_quality_comparison']));save();print('DONE',name,flush=True)
        state.update(status='completed',current=None);save()
    except Exception as exc:
        state.update(status='failed',error=repr(exc));save();raise


if __name__=='__main__':main()
