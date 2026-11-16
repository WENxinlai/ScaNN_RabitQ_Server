"""Detached two-method diagnostic; wait for original GPU0 without disrupting jobs."""
import argparse
import fcntl
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback
from baseline.incremental_dedup.common import ROOT,sha_file,write_json

GPU='GPU-b784bec4-8a6c-c644-f478-271d959a084f'
PYTHON=ROOT/'.conda/envs/TCR/bin/python'


def read(path):return json.loads(path.read_text())


def summarize(run):
    import numpy as np
    rows=[];summaries={}
    for method in ['semhash','nemo']:
        p=run/method/'RESULTS.json'
        if not p.exists() or read(p)['status']!='complete':continue
        s=read(p);profiles=[t for t in s['trials'] if t['profiled']]
        stages=sorted({key for t in profiles for key in t['details']['stages']})
        table=[]
        for name in stages:
            def values(key):return [t['details']['stages'].get(name,{}).get(key,0.) for t in profiles]
            row=dict(method=method,stage=name,calls=float(np.median(values('calls'))),
                exclusive_wall_ms=float(np.median(values('exclusive_wall_s')))*1000,
                inclusive_wall_ms=float(np.median(values('inclusive_wall_s')))*1000,
                cuda_stream_ms=float(np.median(values('cuda_stream_ms'))) if method=='nemo' else None)
            table.append(row);rows.append(row)
        summaries[method]=dict(control_median_s=s['control_median_s'],instrumented_median_s=s['instrumented_median_s'],
            overhead_ratio=s['instrumented_over_control'],counters=[t['details']['counters'] for t in profiles],stages=table)
    write_json(run/'SUMMARY.json',summaries)
    if rows:
        import csv
        with (run/'STAGES.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    lines=['# LAION现有配置阶段诊断','','S900K/Q10K/tau.85；SemHash skip exact/M4/ef64；NeMo cached S/K64/B1024。复用正式保存的索引，CPU0–7，GPU0空闲后运行。每方法2预热、5次未插桩控制与5次插桩交错；逐轮flags/分数/witness一致性核验，诊断不替换正式QPS。','',
      'CPU exclusive_wall列按嵌套区间扣除子项；inclusive列含子项，不可跨层相加。GPU cuda_stream列为独立CUDA event区间，含发射空隙，不能与CPU墙钟相加；NeMo另有CUPTI trace和operator self_device时间。CPU墙钟中的D2H等待可包含前面异步GPU计算。','',
      '主机有其他任务并发，CPU/内存带宽可能争用；GPU0仅在无其他compute进程时启动。未插桩控制与历史正式时间的差异不能归因于插桩；插桩扰动用本轮交错控制比较。','']
    for method,s in summaries.items():
        lines += [f'## {method}', '', f"控制中位 {s['control_median_s']*1000:.3f} ms；插桩中位 {s['instrumented_median_s']*1000:.3f} ms；比值 {s['overhead_ratio']:.3f}。",'', '|阶段|调用数|exclusive墙钟ms|inclusive墙钟ms|GPU stream ms|','|---|---:|---:|---:|---:|']
        for r in s['stages']:lines.append(f"|{r['stage']}|{r['calls']:g}|{r['exclusive_wall_ms']:.3f}|{r['inclusive_wall_ms']:.3f}|{r['cuda_stream_ms'] if r['cuda_stream_ms'] is not None else 'N/A'}|")
        lines += ['', '计数：`'+json.dumps(s['counters'][0])+'`','']
    lines += ['## Ours历史诊断','','`V100/similarity_join_analysis/20261023_stage_v1/REPORT.md`及STAGE_TIMES.csv已有阶段拆分/CUPTI。scan wrapper含输出分配初始化、tile准备、融合评分与局部top10；CUPTI扫描项只包含kernel_query_tiles，kernel内部仍融合多个操作。该历史诊断为SIFT/T2I ANN查询，排除H2D/D2H及当前去重FP32复算，不能直接当作LAION本轮去重阶段占比。','']
    (run/'REPORT.md').write_text('\n'.join(lines))


def main(run):
    cache=ROOT/'.cache/semantic_dedup_incremental'/run.name;cache.mkdir(parents=True,exist_ok=True)
    handle=(cache/'queue.lock').open('w');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def status(value,method=None,error=None):write_json(run/'PROGRESS.json',dict(status=value,method=method,error=error,updated_unix=time.time()))
    lock=read(run/'LOCK.json')
    def check():
        for path,digest in lock['source_sha256'].items():assert sha_file(path)==digest,path
    try:
        check()
        for method in ['semhash','nemo']:
            p=run/method/'RESULTS.json'
            if p.exists():
                assert read(p)['status']=='complete',f'Preserve and inspect unfinished result {p}'
                continue
            if method=='nemo':
                while GPU in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True):
                    status('waiting_for_idle_gpu',method);time.sleep(20)
            check();status('running',method)
            command=['bash','baseline/dedup_extensions/run.sh',GPU,method,'-B','-m','baseline.dedup_extensions.profile_runtime','--method',method,'--run',str(run)]
            logpath=cache/f'{method}.log'
            with logpath.open('xb') as log:
                child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                write_json(run/f'{method}_PROCESS.json',dict(pid=child.pid,command=command,log=str(logpath)))
                while child.poll() is None:time.sleep(5)
            with logpath.open('rb') as src,gzip.open(run/f'{method}.log.gz','wb') as dst:shutil.copyfileobj(src,dst)
            assert child.returncode==0,f'{method} failed; inspect {logpath}'
            summarize(run)
        check();summarize(run);status('complete')
        if subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).strip():raise RuntimeError('Other staged files; defer git sync')
        subprocess.run(['git','add','--',str(run.relative_to(ROOT))],cwd=ROOT,check=True)
        subprocess.run(['git','diff','--cached','--check'],cwd=ROOT,check=True)
        subprocess.run(['git','commit','-m','Complete fixed-index NeMo and SemHash diagnostic profiling','-m','Validate historical flags and exact control/profile outputs; report instrumentation overhead and exclusive wall versus CUDA stream measurements.'],cwd=ROOT,check=True)
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        pushed=subprocess.run(['git','push'],cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        write_json(cache/'GIT_SYNC.json',dict(commit=commit,status='pushed' if pushed.returncode==0 else 'local_commit_only',output=pushed.stdout))
    except BaseException:status('failed',error=traceback.format_exc());raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);args=parser.parse_args();main(args.run.resolve())
