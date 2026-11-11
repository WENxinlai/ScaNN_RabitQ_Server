"""Detached serial retest; never overwrite existing completed or failed workers."""
import argparse
import fcntl
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import time
import traceback
from baseline.incremental_dedup.common import ROOT,sha_file,write_json


def progress(run,status,job=None,error=None):
    configs=trials=skipped=0
    for p in run.glob('*/RESULTS.json'):
        state=json.loads(p.read_text())
        configs+=sum(c['status']=='complete' for c in state['configs'])
        skipped+=sum(c['status']=='insufficient_memory' for c in state['configs'])
        trials+=sum(len(c['trials']) for c in state['configs'])
    d=dict(status=status,job=job,configs_complete=configs,configs_total=27,configs_insufficient_memory=skipped,
           trials_complete=trials,trials_total_upper_bound=189,updated_unix=time.time(),error=error)
    write_json(run/'PROGRESS.json',d)
    (run/'PROGRESS.md').write_text('# SIFT SemDeDup 小簇数扩展\n\n'
        f'状态：{status}；当前任务：{job}。\n\n已测配置：{configs}/27；显存不足跳过：{skipped}；含预热运行：{trials}。\n\n'
        '九档K各自构建并复用S分区，逐批显存预检后调用原实现；初始成本单列。\n'
        +(f'\n错误：{error}\n' if error else ''))



def sync(run,cache):
    if subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).strip():
        write_json(cache/'GIT_SYNC_FINAL.json',dict(status='blocked',reason='existing staged files'));return
    subprocess.run(['git','add','--',str(run.relative_to(ROOT))],cwd=ROOT,check=True)
    subprocess.run(['git','diff','--cached','--check'],cwd=ROOT,check=True)
    subprocess.run(['git','commit','-m','Complete native SemDeDup low-cluster sweep',
                    '-m','Audit saved flags, VRAM skips and GPU ownership; preserve baseline implementation and prior curves.'],cwd=ROOT,check=True)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    push=subprocess.run(['git','push'],cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    write_json(cache/'GIT_SYNC_FINAL.json',dict(status='pushed' if push.returncode==0 else 'local_commit_only',commit=commit,output=push.stdout))


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();run=a.run.resolve()
    lock=json.loads((run/'LOCK.json').read_text());assert lock['user_confirmed']
    for filename,digest in lock['source_sha256'].items():assert sha_file(filename)==digest,filename
    cache=ROOT/'.cache/semantic_dedup_incremental'/run.name
    cache.mkdir(parents=True,exist_ok=True)
    handle=(cache/'queue.lock').open('w');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        for method in ['semdedup']:
            assert json.loads((run/f'{method}_VALIDATION.json').read_text())['status']=='passed'
        for job in lock['jobs']:
            prior=run/job['name']/'RESULTS.json'
            if prior.exists():
                if json.loads(prior.read_text())['status']=='complete':continue
                raise RuntimeError(f'Incomplete existing job preserved; inspect before retry: {prior}')
            while job['method']=='semdedup':
                used=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
                if lock['gpu_uuid'] not in used:break
                progress(run,'waiting_for_gpu',job['name']);time.sleep(20)
            command=['bash','baseline/dedup_extensions/run.sh',str(lock['gpu']),job['method'],
                '-B','-m','baseline.dedup_extensions.lowk_worker','--run',str(run),'--job',job['name']]
            logfile=cache/f'{job["name"]}.log'
            with logfile.open('xb') as log:
                child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                write_json(cache/f'{job["name"]}_PROCESS.json',dict(pid=child.pid,command=command,log=str(logfile)))
                while child.poll() is None:
                    progress(run,'running',job['name']);time.sleep(15)
            with logfile.open('rb') as src,gzip.open(run/f'{job["name"]}.log.gz','wb') as dst:shutil.copyfileobj(src,dst)
            if child.returncode:raise RuntimeError(f'{job["name"]} failed with exit {child.returncode}')
        progress(run,'final_audit_and_plot')
        subprocess.run([str(ROOT/'.conda/envs/TCR/bin/python'),'-B','-m','baseline.dedup_extensions.lowk_report','--run',str(run)],cwd=ROOT,check=True)
        progress(run,'complete')
    except BaseException:
        progress(run,'failed',error=traceback.format_exc());raise
    try:sync(run,cache)
    except BaseException:write_json(cache/'GIT_SYNC_FINAL.json',dict(status='failed',traceback=traceback.format_exc()))


if __name__=='__main__':main()
