"""Scoped delivery, preserving all pre-existing work."""
import csv,json,os,subprocess
from .common import *

def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
def main():
    os.sched_setaffinity(0,{24,25})
    from .overlap import main as overlap
    from .report import main as report
    from .audit import main as audit
    overlap();report();audit()
    a=json.loads((OUT/'AUDIT.json').read_text());assert a['status']=='pass'
    assert git('branch','--show-current')=='main'
    assert not git('diff','HEAD','--','PROJECT_MEMORY.md'),'Concurrent memory changes need manual review'
    rows=list(csv.DictReader((OUT/'ABLATION.csv').open()))
    lines=['\n### 2026-12-13：P3-B cuBLAS 混合 CUDA 球面分区消融完成\n',
      '- 独立代码 baseline/spherical_cuda_p3b，结果 V100/spherical_cuda_p3b；用户确认24配置、各2完整预热+3正式构建，另24独立分项；GPU1完成LAION frac1四档；经用户确认其余20配置转GPU6，各组同卡独占后台串行，K2000/seed100/严格20轮、frac1/.5。旧生产/P3-A/partition_opt/历史结果保护hash不变。',
      f'- LAION b2纯底库构建预选B4096/8192后统一锁定B={batch_size()}，不读取query/GT。b0保留cuBLAS，b1接8路CUDA中心更新，b2复用分数缓冲并float4 warp argmax原地写回，b3双流双缓冲。源/输入哈希、CSR/有限值、完整b2/b3分区一致、memcheck/synccheck、实际GPU时间线与原始统计审计通过，GPU已释放。',
      '- 正式GPU FP32输入到最终全量标签/CSR含初始化转换，排除上传JIT质量。GEMM和argmax流内事件和与联合跨度分别报告，重叠不可叠加；正式计时不加细粒度事件。FP32参考复用P3-A同frac/trial；FP32async仅frac1，.5缺失明确标注；Recall有符号差保留，±.05pp仅参考，无删点。',
      '- 外部Faiss20轮、E-means5epochs、cuVS hierarchical100保留原配置/来源；native default20缺独立CSR，仅列fit/predict不伪造总时间。历史比较不称同日同质量优势。',
      '- 图：V100/spherical_cuda_p3b/P3B_ABLATION_BREAKDOWN.png、P3B_BUILD_TIME_COMPARISON.png；REPORT/ABLATION/FORMAL_TRIALS/QUALITY_CHECK/STAGE_BREAKDOWN/BASELINE_COMPARISON/AUDIT含所有观察与限制。']
    for r in rows:
        if r['variant']==VARIANTS[3]:lines.append(f"- {r['dataset']} frac={r['frac']}：b3 {float(r['median_s']):.4f}s，相对归档FP32 {float(r['speedup_vs_archived_fp32']):.3f}×，相对同轮b0 {float(r['speedup_vs_same_run_b0']):.3f}×，相对历史E-means {float(r['speedup_vs_archived_emeans']):.3f}×；Recall差 {float(r['min_recall_delta_pp']):+.3f}至{float(r['max_recall_delta_pp']):+.3f}pp。")
    with (ROOT/'PROJECT_MEMORY.md').open('a') as f:f.write('\n'.join(lines)+'\n')
    allowed={'.py','.cu','.sh','.md','.csv','.json','.jsonl','.png','.txt'}
    files=[str(p.relative_to(ROOT)) for root in [HERE,OUT] for p in root.rglob('*') if p.is_file() and p.suffix in allowed and '__pycache__' not in p.parts]+['PROJECT_MEMORY.md']
    staged=set(git('diff','--cached','--name-only').splitlines())
    subprocess.run(['git','add','--',*files],cwd=ROOT,check=True)
    assert set(git('diff','--cached','--name-only').splitlines())-staged<=set(files)
    subprocess.run(['git','-c','core.whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol','diff','--cached','--check','--',*files],cwd=ROOT,check=True)
    (CACHE/'DELIVERY_DIFF_STAT.txt').write_text(git('diff','--cached','--stat','--',*files)+'\n')
    subprocess.run(['git','commit','--only','-m','Evaluate cuBLAS hybrid spherical partition pipeline','-m','Validate 72 fresh builds, archived FP32 quality references, CUDA stream/buffer correctness, sanitizer checks, actual overlap and protected source hashes. Preserve all observed quality and performance results.','--',*files],cwd=ROOT,check=True)
    commit=git('rev-parse','HEAD');p=subprocess.run(['git','push','origin','HEAD:main'],cwd=ROOT,text=True,capture_output=True)
    dump(CACHE/'DELIVERY.json',dict(commit=commit,pushed=p.returncode==0,stdout=p.stdout,stderr=p.stderr,objective_gate=a['objective_gate']))
    print('Delivered',commit,'pushed',p.returncode==0)
if __name__=='__main__':main()
