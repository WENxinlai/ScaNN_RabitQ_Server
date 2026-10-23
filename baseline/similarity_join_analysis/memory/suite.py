"""Serial approved T2I suite: isolated memory repeats, then uninstrumented timing."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',gpu=a.gpu,authorization='User confirmed T2I Ours/CAGRA memory protocol 2026-10-23',runs=[])
    def save(): (a.output/'STATUS.json').write_text(json.dumps(state,indent=2)+'\n')
    save()
    try:
        for method in ['ours','cagra']:
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,PYTHONPATH=str(ROOT),
                     OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',TORCH_CUDA_ARCH_LIST='7.0',MAX_JOBS='4',
                     ADVANTAGE_MEMORY_APPROVED='T2I_OURS_CAGRA_V1')
            prefix=ROOT/'.conda/envs'/('TCR' if method=='ours' else 'cuvs_env')
            env.update(CUDA_HOME=str(prefix),PATH=str(prefix/'bin')+':'+env['PATH'],
                       LD_LIBRARY_PATH=str(prefix/'lib')+':'+env.get('LD_LIBRARY_PATH',''))
            for mode,rep in [('memory',0),('memory',1),('memory',2),('timing',0)]:
                name=f'{method}_{mode}_{rep}'
                cmd=[str(prefix/'bin/python'),'-m','baseline.similarity_join_analysis.memory.run',
                     '--method',method,'--mode',mode,'--output',str(a.output/f'{name}.json')]
                state['current']=name;save();print('START',name,flush=True)
                with (a.output/f'{name}.log').open('x') as log:
                    subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                result=json.loads((a.output/f'{name}.json').read_text())
                assert result['status']=='completed'
                state['runs'].append(dict(name=name,eligible=result['eligible_for_equal_quality_comparison']))
                save();print('DONE',name,flush=True)
        state.update(status='completed',current=None);save()
    except Exception as exc:
        state.update(status='failed',error=repr(exc));save();raise


if __name__=='__main__': main()
