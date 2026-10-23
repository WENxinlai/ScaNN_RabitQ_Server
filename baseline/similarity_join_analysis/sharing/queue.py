"""Wait for a stable idle GPU, then run and archive the confirmed sharing grid.

Does not change or terminate other users' jobs. A lock prevents duplicate queues.
Performance attempts with GPU interference are retained and retried on a newly
idle card. Other failures stop for diagnosis. Code/quality audits gate reports.
"""
import argparse
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]


def save(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


def idle_cards():
    out=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10)
    return {int(line.split(',')[0]) for line in out.splitlines() if all(int(v.strip())==0 for v in line.split(',')[1:])},out


def sync_results(folder):
    """Stage only this run directory; never disturb another task's staged work."""
    if subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).strip():
        return dict(status='not_synced',reason='Other staged work exists; preserve it')
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    if branch!='main': return dict(status='not_synced',reason='Branch changed; preserve current checkout')
    rel=str(folder.relative_to(ROOT))
    subprocess.run(['git','add','--',rel],cwd=ROOT,check=True)
    names=subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines()
    if any(not n.startswith(rel+'/') for n in names):
        return dict(status='not_synced',reason='Unexpected staged paths; stop without altering them')
    subprocess.run(['git','diff','--cached','--check'],cwd=ROOT,check=True)
    subprocess.run(['git','commit','-m','Archive confirmed T2I query-sharing ablation results',
        '-m','Fixed P0/c48, matched local/final outputs, forward/reverse timing, independent CUDA diagnostics and exclusive-GPU audit.'],cwd=ROOT,check=True)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    result=subprocess.run(['git','push','origin','main'],cwd=ROOT,text=True,capture_output=True)
    return dict(status='pushed' if result.returncode==0 else 'committed_not_pushed',commit=commit,message=result.stdout+result.stderr)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--max-wait-seconds',type=int,default=43200)
    a=p.parse_args();folder=a.results.resolve()
    assert folder.is_relative_to(ROOT/'V100/similarity_join_analysis')
    lock=(folder/'QUEUE.lock').open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('A sharing queue already owns this directory')
    # No results are overwritten on restart.
    if (folder/'RESULT_POINTER.json').exists(): raise SystemExit('Completed results already exist')
    status=dict(status='waiting_for_idle_gpu',pid=os.getpid(),started=datetime.now(timezone.utc).isoformat(),
        protocol='baseline/similarity_join_analysis/sharing/PROTOCOL.md',
        stable_idle_requirement='two consecutive empty/0-util samples 15 seconds apart')
    deadline=time.monotonic()+a.max_wait_seconds;previous=set();attempt=0
    while time.monotonic()<deadline:
        current,snapshot=idle_cards();stable=current & previous;previous=current
        status.update(status='waiting_for_idle_gpu',observed_gpu_status=snapshot,updated=datetime.now(timezone.utc).isoformat())
        save(folder/'QUEUE_STATUS.json',status)
        if not stable:time.sleep(15);continue
        gpu=min(stable)
        while True:
            attempt+=1;dest=folder/f'formal_attempt_{attempt:03d}'
            if not dest.exists():break
        dest.mkdir()
        for name in ['CORRECTNESS.json','MEMCHECK.log','MEMCHECK_CASE.json']:
            shutil.copyfile(folder/name,dest/name)
        status.update(status='running',gpu=gpu,attempt=str(dest.relative_to(ROOT)));save(folder/'QUEUE_STATUS.json',status)
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu)
        with (dest/'T2I.log').open('x') as log:
            run=subprocess.run([sys.executable,'-m','baseline.similarity_join_analysis.sharing.run','--output',str(dest/'T2I.json')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if run.returncode:
            raw=(dest/'T2I.log').read_text()
            if 'GPU interference' in raw:
                previous=set();continue
            status.update(status='failed',reason='Runner failed; inspect attempt log');save(folder/'QUEUE_STATUS.json',status);return
        with (dest/'SUMMARY.log').open('x') as log:
            summary=subprocess.run([sys.executable,'-m','baseline.similarity_join_analysis.sharing.summarize','--results',str(dest)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        # Generated report stdout may have a second final newline. Normalize
        # that text-only log so the archive's whitespace check can pass.
        summary_log=dest/'SUMMARY.log'
        summary_log.write_text(summary_log.read_text().rstrip()+'\n')
        if summary.returncode:
            if 'Other process on measured GPU' in (dest/'SUMMARY.log').read_text():
                previous=set();continue
            status.update(status='failed',reason='Summary audit failed');save(folder/'QUEUE_STATUS.json',status);return
        status.update(status='completed',finished=datetime.now(timezone.utc).isoformat());save(folder/'QUEUE_STATUS.json',status)
        save(folder/'RESULT_POINTER.json',dict(results=str(dest.relative_to(ROOT)),report=str((dest/'REPORT.md').relative_to(ROOT)),figure=str((dest/'SHARING_ABLATION.png').relative_to(ROOT))))
        try:sync=sync_results(folder)
        except Exception as exc:sync=dict(status='not_synced',reason=repr(exc))
        # Ignored sidecar avoids dirtying the just-committed result directory.
        sidecar=ROOT/'.cache/sharing_ablation';sidecar.mkdir(parents=True,exist_ok=True)
        save(sidecar/(folder.name+'_git_sync.json'),sync)
        return
    status.update(status='waiting_timeout',reason='No uncontested run completed before deadline; no success claimed')
    save(folder/'QUEUE_STATUS.json',status)


if __name__=='__main__':main()
