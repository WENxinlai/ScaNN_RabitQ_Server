"""Detached per-GPU offline workers; aggregate only after every worker exits."""
import fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from decoupled_feasibility import ROOT,report,dump

def main():
    out=ROOT/'V100/stpq/decoupled_feasibility';out.mkdir(parents=True,exist_ok=True)
    lock=(out/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    names=['scann_indexing.py','gemini_quantize.py','integration_copy.py']
    hashes=lambda:{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names}
    state=dict(status='running',pid=os.getpid(),production_before=hashes(),workers={})
    processes={};logs=[]
    for ds,gpu in [('SIFT',4),('T2I',5),('LAION',6)]:
        assert not (out/ds/'PROGRESS.json').exists(),f'{ds} already exists; inspect before resume'
        status=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        mem,util=map(int,status.strip().split(','));assert mem<1024 and util<5,(gpu,status)
        log=(out/f'{ds.lower()}.log').open('a');logs.append(log)
        cmd=[sys.executable,'-u',str(ROOT/'baseline/stpq/decoupled_feasibility.py'),'--dataset',ds.lower()]
        p=subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='8',MKL_NUM_THREADS='8'),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        processes[ds]=p;state['workers'][ds]=dict(pid=p.pid,gpu=gpu,command=cmd,status='running')
    while True:
        for ds,p in processes.items():
            w=state['workers'][ds];w['returncode']=p.poll();f=out/ds/'PROGRESS.json'
            if f.exists():w['progress']=json.loads(f.read_text())
            if w['returncode'] is not None:w['status']='complete' if w['returncode']==0 and w.get('progress',{}).get('status')=='complete' else 'failed'
        dump(out/'QUEUE.json',state)
        if all(p.poll() is not None for p in processes.values()):break
        time.sleep(10)
    report(out);state['production_after']=hashes();state['production_unchanged']=state['production_before']==state['production_after']
    state['status']='complete' if all(w['status']=='complete' for w in state['workers'].values()) else 'failed'
    dump(out/'QUEUE.json',state)
    for log in logs:log.close()

if __name__=='__main__':main()
