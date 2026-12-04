"""Detached serial preparation/quality sequence on one GPU per new dataset."""
import argparse,os,subprocess,sys
from decoupled_v2 import ROOT,OUT,dump
p=argparse.ArgumentParser();p.add_argument('--dataset',required=True,choices=['GIST','DEEP']);a=p.parse_args()
out=OUT/(a.dataset+'_ID');out.mkdir(parents=True,exist_ok=True)
state=dict(status='running',pid=os.getpid(),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),commands=[])
for script,args in [('prepare_decoupled_id.py',['--dataset',a.dataset]),('decoupled_v2.py',['--job',a.dataset+'_ID'])]:
 cmd=[sys.executable,'-u',str(ROOT/'baseline/stpq'/script),*args];state['stage']=script;dump(out/'QUEUE.json',state)
 rc=subprocess.call(cmd,cwd=ROOT);state['commands'].append(dict(command=cmd,returncode=rc))
 if rc:state['status']='failed';dump(out/'QUEUE.json',state);sys.exit(rc)
state['status']='complete';dump(out/'QUEUE.json',state)
