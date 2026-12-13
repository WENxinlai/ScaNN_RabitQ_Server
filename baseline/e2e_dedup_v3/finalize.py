"""Audit-gated, task-scoped commit/push after all background jobs complete."""
import csv
import json
import os
import subprocess
import time
from datetime import datetime
from zoneinfo import ZoneInfo
from .common import *

def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()

def main():
    os.sched_setaffinity(0,{24,25})
    from .report import main as report
    from .audit import main as audit
    report();audit()
    summary=json.loads((OUT/'AUDIT.json').read_text());assert summary['status']=='pass'
    assert git('branch','--show-current')=='main','Do not switch another working branch'
    # Do not mix another task's staged changes into this commit.
    previously_staged=set(git('diff','--cached','--name-only').splitlines())
    memory=ROOT/'PROJECT_MEMORY.md'
    assert not git('diff','--','PROJECT_MEMORY.md'),'Preserve concurrent memory edits; manual review required'
    targets=list(csv.DictReader((OUT/'TARGET_COMPARISON.csv').open()))
    today=datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y-%m-%d')
    lines=[f'\n### {today}：P2-B 大批量语义去重与分区消融完成\n',
      '- 独立代码 baseline/e2e_dedup_v3，结果 V100/e2e_dedup_v3；GPU1独占后台串行，主存query→主存flags/retained/witness，含FP64余弦复核。每方向2warm+5formal，10次中位数/IQR；仅Q1000/10000，GIST仅1000。P1等存储v3搭配GPU球面K2000，R/top_c网格见PROTOCOL.md。',
      '- Cohere全库100亿对FP64扫描后预先锁定tau=.925/.95：10K query重复率21.48%/4.70%，重复对6940/733。阈值独立于方法表现；历史LAION tau.90/GIST tau.90/.95保持原口径。',
      '- LAION/GIST指定NeMo/SemHash归档点原样复用；Cohere完整新测。旧GIST USearch图未持久化，经用户同意新建保存同一图，在此图上测原64点和扩展9点；严格同图补测收益与归档/新测联合Pareto分开报告。',
      '- 分区消融仅更换球面与cuVS欧氏分区，保持位宽/量化方法/核/L2路由与搜索预算相同，每分区独立base-only PCA。cuVS使用原生默认公共采样/fit/predict路径，新分区做FP64分配核验并封存哈希，全网格固定。原生重复构建也无法复现旧缓存（已对齐簇编号诊断），故不把新分区称历史分区；未修改cuVS。',
      '- 索引字节与含原始FP32复核底库的完整GPU去重字节分列；SemHash CPU图/向量、NeMo CPU向量与GPU质心另列，不能把CPU基线零GPU占用称零存储。历史基线跨时间，不声称同日交错消除漂移。',
      f"- 审计通过：{summary['raw_formal_calls']}次正式新调用、{summary['aggregated_points']}个归档/新聚合点、{summary['strict_pareto_points']}个严格Pareto点；保护文件{summary['protected_files']}个未改变，GPU已释放。未达标门槛不插值、不外推比值。",
      '- 图：V100/e2e_dedup_v3/LAION_QPS_RECALL.png、COHERE_QPS_RECALL.png、GIST_QPS_RECALL.png。核心表TARGET_COMPARISON.csv、BUILD_COMPARISON.csv、PARTITION_ABLATION.csv；完整结论见REPORT.md。']
    for r in targets:
        if r['batch']==('1000' if r['dataset']=='GIST' else '10000') and r['recall_target']=='0.95':
            lines.append(f"- {r['dataset']} Q{r['batch']} tau{r['tau']} recall>=.95：Ours QPS={r['ours_qps'] or '未达标'}；相对NeMo={r['speedup_vs_nemo'] or '无可比达标点'}，相对SemHash={r['speedup_vs_semhash'] or '无可比达标点'}。")
    with memory.open('a') as f:f.write('\n'.join(lines)+'\n')
    suffixes={'.py','.cu','.sh','.md','.csv','.json','.jsonl','.png','.gz','.txt'}
    files=[str(p.relative_to(ROOT)) for folder in [HERE,OUT] for p in folder.rglob('*') if p.is_file() and p.suffix in suffixes and '__pycache__' not in p.parts]
    files.append('PROJECT_MEMORY.md')
    assert not any('.cache' in p or 'polished' in p or p.endswith('.pt') for p in files)
    # CSV snapshots retain their original CRLF bytes and SHA-256 hashes.
    whitespace=['-c','core.whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol']
    subprocess.run(['git',*whitespace,'diff','--check','--',*files],cwd=ROOT,check=True)
    subprocess.run(['git','add','--',*files],cwd=ROOT,check=True)
    staged=set(git('diff','--cached','--name-only').splitlines());assert staged-previously_staged<=set(files)
    subprocess.run(['git',*whitespace,'diff','--cached','--check','--',*files],cwd=ROOT,check=True)
    # Save the reviewed task-only diff outside the repository's tracked outputs.
    CACHE.mkdir(parents=True,exist_ok=True)
    (CACHE/'DELIVERY_DIFF_STAT.txt').write_text(git('diff','--cached','--stat','--',*files)+'\n')
    subprocess.run(['git','commit','--only','-m','Validate P2-B large-batch dedup and spherical partition ablation','-m',f'Add isolated v3, NeMo and same-graph SemHash evaluations; preserve archived baselines. Validation: {summary["raw_formal_calls"]} formal calls, exact threshold GT, storage/source hashes, strict Pareto, GPU release and raw-median audit passed.','--',*files],cwd=ROOT,check=True)
    commit=git('rev-parse','HEAD')
    pushed=subprocess.run(['git','push','origin','HEAD:main'],cwd=ROOT,text=True,capture_output=True)
    dump(CACHE/'DELIVERY.json',dict(commit=commit,pushed=pushed.returncode==0,stdout=pushed.stdout,stderr=pushed.stderr,report=str(OUT/'REPORT.md')))
    print(json.dumps(dict(commit=commit,pushed=pushed.returncode==0,report=str(OUT/'REPORT.md')),indent=2))
    if pushed.returncode:print(pushed.stderr)

if __name__=='__main__':main()
