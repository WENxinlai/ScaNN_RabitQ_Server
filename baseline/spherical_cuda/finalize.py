"""Task-only commit/push; report negative quality findings without claiming success."""
import csv
import json
import os
import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo
from .common import *


def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def main():
    os.sched_setaffinity(0,{24,25})
    from .report import main as report
    from .audit import main as audit
    report();audit();a=json.loads((OUT/'AUDIT.json').read_text());assert a['status']=='pass'
    assert git('branch','--show-current')=='main'
    assert not git('diff','HEAD','--','PROJECT_MEMORY.md'),'Concurrent memory changes require manual review'
    staged=set(git('diff','--cached','--name-only').splitlines())
    rows=list(csv.DictReader((OUT/'ABLATION.csv').open()))
    day=datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y-%m-%d')
    lines=[f'\n### {day}：P3-A CUDA 球面分区消融完成\n',
        '- 独立代码 baseline/spherical_cuda，结果 V100/spherical_cuda_p3a；用户确认27配置（24主配置+3个frac1 FP32异步诊断）、各2warm+3formal、严格20轮K2000/seed100与frac1/.5。GPU1独占后台串行，81次正式构建及27次独立分项profile完成；原生产/partition_opt/历史结果未修改。',
        '- cuBLAS使用FP16输入/FP32输出累加；WMMA分配32样本/CTA、128中心tile，分数仅寄存器/共享内存，不落盘[B,K]；中心更新用GPU排序/CSR、8路分段FP32归约与归一化/FP16投影。定长直方图避免bincount动态大小同步。FP32异步档区分去同步/定长计数与混合精度收益。',
        '- 计时GPU FP32输入→全量最终标签/中心/CSR，含采样初始化转换，不含上传JIT/质量核查；三次中位数及样本SD。分项图为独立instrumented build；CPU float等待含GPU执行，不能重复相加，剩余开销估计不冒充纯同步成本。',
        f"- 审计：原始统计/输入与源码hash/CSR/有限值/独占记录通过，GPU已释放。v3质量门禁为 {a['quality_gate']}，失败记录 {len(a['quality_failures'])} 条；速度结果不能替代质量验收。共用Full FP16扫描器、L2路由、全量10K/10K/1K query及tc32/96/64，比较同frac同trial基线，目标差≤1e-3、Recall绝对差≤.05pp。",
        '- 外部归档Faiss20轮、E-means5epochs、cuVS hierarchical100明确分开。原生默认20轮只有P2-B fit/predict时间，没有独立CSR，无法拼造同边界总构建时间；默认项单列、不混称100轮分区。归档跨时间与训练配置差异保留。',
        '- 图：V100/spherical_cuda_p3a/CUDA_ABLATION_BREAKDOWN.png 与 BUILD_TIME_COMPARISON.png；表STAGE_BREAKDOWN/QUALITY_CHECK/ABLATION/BASELINE_COMPARISON.csv；NVML进程采样峰值和Torch活跃峰值分别报告。']
    for r in rows:
        if r['variant']=='v3_full_cuda':lines.append(f"- {r['dataset']} frac={r['frac']}：v3中位构建 {float(r['median_s']):.4f}s，相对FP32 {float(r['speedup_vs_fp32']):.3f}×，最大Recall绝对差 {float(r['max_abs_recall_delta_pp']):.3f}pp，质量通过={r['quality_pass']}。")
    with (ROOT/'PROJECT_MEMORY.md').open('a') as f:f.write('\n'.join(lines)+'\n')
    suffixes={'.py','.cu','.sh','.md','.csv','.json','.jsonl','.png','.txt'}
    files=[str(p.relative_to(ROOT)) for folder in [HERE,OUT] for p in folder.rglob('*') if p.is_file() and p.suffix in suffixes and '__pycache__' not in p.parts]+['PROJECT_MEMORY.md']
    assert all('.cache/' not in p and not p.endswith('.pt') for p in files)
    subprocess.run(['git','add','--',*files],cwd=ROOT,check=True)
    assert set(git('diff','--cached','--name-only').splitlines())-staged<=set(files)
    subprocess.run(['git','-c','core.whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol','diff','--cached','--check','--',*files],cwd=ROOT,check=True)
    (CACHE/'DELIVERY_DIFF_STAT.txt').write_text(git('diff','--cached','--stat','--',*files)+'\n')
    subprocess.run(['git','commit','--only','-m','Evaluate isolated Tensor Core spherical partition kernels','-m',f"Validate CUDA edges/CSR/empty clusters, 81 formal builds, source/input hashes and GPU release. Report all observed quality gates ({a['quality_gate']}) without dropping failed configurations; preserve historical results.",'--',*files],cwd=ROOT,check=True)
    commit=git('rev-parse','HEAD');p=subprocess.run(['git','push','origin','HEAD:main'],cwd=ROOT,text=True,capture_output=True)
    dump(CACHE/'DELIVERY.json',dict(commit=commit,pushed=p.returncode==0,stdout=p.stdout,stderr=p.stderr,quality_gate=a['quality_gate'],report=str(OUT/'REPORT.md')))
    print(json.dumps(dict(commit=commit,pushed=p.returncode==0,quality_gate=a['quality_gate'])))


if __name__=='__main__':main()
