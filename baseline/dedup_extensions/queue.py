"""Detached serial supervisor with progress, final audit/report and scoped sync."""
import argparse
import fcntl
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import time
import traceback

from baseline.incremental_dedup.common import ROOT, sha_file, write_json


def progress(run,status,current=None,error=None):
    configs=trials=0
    for p in run.glob('*/RESULTS.json'):
        state=json.loads(p.read_text())
        configs+=sum(c['status']=='complete' for c in state['configs'])
        trials+=sum(len(c['trials']) for c in state['configs'])
    data=dict(status=status,method=current,configs_complete=configs,configs_total=66,
              trials_complete=trials,trials_total=462,updated_unix=time.time(),error=error)
    write_json(run/'PROGRESS.json',data)
    (run/'PROGRESS.md').write_text(f'# SIFT 四方法评测进度\n\n状态：{status}；当前方法：{current or "—"}。\n\n'
        f'完整配置：{configs}/66；含预热次数：{trials}/462。\n\n'
        'SemHash → Ours → SemDeDup → NeMo，串行执行。全部结束后自动审计并生成QPS_RECALL.png、质量目标、成本和内存表。\n'
        +(f'\n失败详情：{error}\n' if error else ''))


def sync_completed(run):
    # Do not consume another task's staged work or changes to the memory file.
    if subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).strip():
        write_json(run/'GIT_SYNC.json',dict(status='blocked',reason='unrelated staged work'));return
    memory=ROOT/'PROJECT_MEMORY.md'
    mem_dirty=subprocess.check_output(['git','diff','--','PROJECT_MEMORY.md'],cwd=ROOT,text=True).strip()
    files=[str(run.relative_to(ROOT))]
    if not mem_dirty:
        addition=('\n\n### 17.14 SIFT 四方法新口径正式网格完成（2026-11-11启动）\n\n'
            f'- 已完成用户确认的66配置、462次含预热测量，逐条标记审计通过；正式结果`{run.relative_to(ROOT)}/REPORT.md`及QPS_RECALL.png。\n'
            '- S1M、原query ID前100/1000/10000、tau=.95、Q内重复保留；Ours/SemHash复用历史索引，SemDeDup/NeMo按披露补丁屏蔽Q–Q删除依据。质量未达标点保留，不外推。\n'
            '- 初始准备单次观察值、累计成本及CPU/GPU采样内存分开报告，内存限制见报告；只含本轮同口径实测，旧SIFT NeMo 10K外推点未使用。\n')
        if '### 17.14 SIFT 四方法新口径正式网格完成' not in memory.read_text():
            memory.write_text(memory.read_text()+addition)
        files.append('PROJECT_MEMORY.md')
    write_json(run/'GIT_SYNC.json',dict(status='ready_to_commit',memory_updated=not bool(mem_dirty)))
    subprocess.run(['git','add','--',*files],cwd=ROOT,check=True)
    subprocess.run(['git','diff','--cached','--check'],cwd=ROOT,check=True)
    subprocess.run(['git','commit','-m','Complete SIFT four-method fixed-history dedup evaluation',
        '-m','Validate all 462 saved trials across 66 configurations; report measured-only QPS/duplicate recall, precision gates, preparation costs and memory observations.'],cwd=ROOT,check=True)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    result=subprocess.run(['git','push'],cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    # This final status stays in ignored cache to avoid leaving a post-commit diff.
    write_json(ROOT/'.cache/semantic_dedup_incremental'/run.name/'GIT_SYNC_FINAL.json',
        dict(status='pushed' if result.returncode==0 else 'local_commit_only',commit=commit,output=result.stdout))


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();run=a.run
    lock=json.loads((run/'LOCK.json').read_text());assert lock['user_confirmed']
    cache=ROOT/'.cache/semantic_dedup_incremental'/run.name;cache.mkdir(parents=True,exist_ok=True)
    handle=(cache/'queue.lock').open('w');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        for method in ['semhash','semdedup','nemo']:
            assert json.loads((Path(lock['validation_dir'])/f'{method}_VALIDATION.json').read_text())['status']=='passed'
        for method in lock['order']:
            # Wait for a free GPU between methods; never occupy another user's card.
            while method!='semhash':
                processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
                if lock['gpu_uuid'] not in processes:break
                progress(run,'waiting_for_gpu',method);time.sleep(30)
            cmd=['bash','baseline/dedup_extensions/run.sh',str(lock['gpu']),method,
                 '-B','-m','baseline.dedup_extensions.worker','--run',str(run),'--method',method]
            logfile=cache/f'{method}.log'
            with logfile.open('wb') as log:
                proc=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                write_json(cache/f'{method}_PROCESS.json',dict(pid=proc.pid,command=cmd,log=str(logfile)))
                while proc.poll() is None:
                    progress(run,'running',method);time.sleep(20)
            with logfile.open('rb') as source,gzip.open(run/f'{method}.log.gz','wb') as dest:shutil.copyfileobj(source,dest)
            if proc.returncode:raise RuntimeError(f'{method} exited {proc.returncode}; see {logfile}')
        progress(run,'final_audit_and_plot')
        subprocess.run([str(ROOT/'.conda/envs/TCR/bin/python'),'-B','-m','baseline.dedup_extensions.report','--run',str(run)],cwd=ROOT,check=True)
        progress(run,'complete')
    except BaseException:
        progress(run,'failed',error=traceback.format_exc());raise
    try:sync_completed(run)
    except BaseException:write_json(cache/'GIT_SYNC_FINAL.json',dict(status='failed',traceback=traceback.format_exc()))


if __name__=='__main__':main()
