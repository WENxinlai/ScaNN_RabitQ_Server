"""Resume the same confirmed grid when the original GPU is free; preserve attempts."""
import argparse,json,os,subprocess,time
from pathlib import Path
from common import ROOT,sha,write
PY=ROOT/'.conda/envs/TCR/bin/python'
p=argparse.ArgumentParser();p.add_argument('--gpu',required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--resume-from',type=Path,required=True);p.add_argument('--hours',type=float,default=12);p.add_argument('--sync-git',action='store_true');a=p.parse_args();a.root=a.root.resolve();a.cache=a.cache.resolve();previous=a.resume_from.resolve();deadline=time.monotonic()+a.hours*3600
state=dict(status='running',gpu=a.gpu,pid=os.getpid(),attempts=[],last_run=str(previous));write(a.root/'QUEUE_STATUS.json',state)
branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
try:
 for number in range(3,100):
  remaining=int(deadline-time.monotonic())
  if remaining<=0:raise RuntimeError('Exclusive GPU wait deadline reached')
  out=a.root/f'formal_{number:03d}'
  if out.exists():continue
  state['current_run']=str(out);write(a.root/'QUEUE_STATUS.json',state)
  with (a.root/f'SUITE_{number:03d}.log').open('x') as f:
   code=subprocess.call([str(PY),str(ROOT/'baseline/hitcher_adapter/suite.py'),'--gpu',a.gpu,'--cache',str(a.cache),'--output',str(out),'--approved','--resume-from',str(previous),'--wait-seconds',str(remaining)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
  result=json.loads((out/'STATUS.json').read_text()) if (out/'STATUS.json').exists() else {}
  state['attempts'].append(dict(path=str(out),exit_code=code,status=result.get('status'),error=result.get('error')));write(a.root/'QUEUE_STATUS.json',state)
  if code==0 and result.get('status')=='complete':
   with (a.root/'PLOT.log').open('w') as f:subprocess.run([str(PY),str(ROOT/'draw/draw_hitcher_1m.py'),'--run',str(out)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
   write(a.root/'RESULT_POINTER.json',dict(status='complete',run=str(out),report=str(out/'REPORT.md'),figure=str(out/'QPS_RECALL_OURS_HITCHER.png')))
   state.update(status='complete',last_run=str(out));write(a.root/'QUEUE_STATUS.json',state)
   if a.sync_git:
    assert subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()==branch,'Branch changed: skip automatic commit'
    assert not subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).strip(),'Other staged work: skip automatic commit'
    subprocess.run(['git','add','--',str(a.root.relative_to(ROOT))],cwd=ROOT,check=True)
    subprocess.run(['git','diff','--cached','--check','--','.',':(exclude)*.log',':(exclude)*.patch'],cwd=ROOT,check=True)
    subprocess.run(['git','commit','-m','Archive completed T2I Hitcher/Ours host-to-host grid','-m','Validate all output IDs and scores; retain raw trials, timing medians/IQR, source hashes, exclusive-GPU monitoring, and measured-only comparison figure.'],cwd=ROOT,check=True)
    pushed=subprocess.run(['git','push'],cwd=ROOT)
    write(a.cache/'GIT_SYNC.json',dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),pushed=pushed.returncode==0))
   break
  error=result.get('error','')
  if 'GPU competition' not in error and 'GPU occupied' not in error:raise RuntimeError(f'Non-resource failure: {out}, {error}')
  previous=out;state['last_run']=str(out)
 else:raise RuntimeError('Retry limit reached')
except BaseException as e:
 state.update(status='needs_attention',error=repr(e));write(a.root/'QUEUE_STATUS.json',state);raise
