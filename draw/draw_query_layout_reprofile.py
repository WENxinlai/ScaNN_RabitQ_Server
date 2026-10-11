"""Audit the approved 19 LAION timing records and four isolated counter replays."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import statistics as st
import subprocess
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'V100/query_optimization/20261011_layout_reprofile'
r=json.loads((OUT/'LAION.json').read_text())
assert r['status']=='complete' and r['same_index_as_p0']
vs=r['measurements'];assert len(vs)==19
old=json.loads((ROOT/'V100/query_optimization/20261008/LAION.json').read_text())
assert r['index_fingerprints']==old['index_fingerprints']
assert r['ground_truth']==old['ground_truth']
expected=set()
for batch,budgets in [(1000,[77,176,512,43,64]),(10000,[79,180,512])]:
    accepted='scan_v3_q32_d128_both' if batch==1000 else 'scan_v6_q32_alias'
    for c in budgets:
        for var in ['reference',accepted]:expected.add((batch,c,var))
        if batch==1000 and c in (43,64,176):expected.add((batch,c,'scan_v6_q32_alias'))
assert {(v['batch_size'],v['top_c'],v['variant']) for v in vs}==expected
rows=[];checks=[]
for v in vs:
    peer=[a for a in vs if (a['batch_size'],a['top_c'])==(v['batch_size'],v['top_c'])]
    assert len({a['recall_at_10'] for a in peer})==1
    assert len({a['workload']['useful_dot_products'] for a in peer})==1
    assert v['correctness']['ids_equal'] and v['correctness']['scores_equal']
    assert v['correctness']['max_score_abs_error']==0 and v['invalid_ids']==v['duplicate_ids']==0
    assert len(v['event_stage_ms'])==9
    assert abs(v['seconds']-st.mean(v['preprocess_group_s'])-st.mean(v['pipeline_group_s']))<1e-12
    assert abs(v['qps']-v['batch_size']/v['seconds'])<1e-7
    trace=ROOT/v['trace']['path']
    with gzip.open(trace,'rt') as f:events=json.load(f)['traceEvents']
    assert any(e.get('cat')=='kernel' for e in events)
    stages={s:st.mean(e[s] for e in v['event_stage_ms']) for s in r['stages']}
    kernels=v['trace']['kernels']
    scan={n:k for n,k in kernels.items() if 'kernel_query_tiles<' in n or 'kernel_fused_topk<' in n}
    assert scan
    row=dict(batch=v['batch_size'],top_c=v['top_c'],variant=v['variant'],accepted=v['accepted'],recall=v['recall_at_10'],qps=v['qps'],manual_ms=1000*v['seconds'],continuous_ms=1000*st.mean(v['continuous_wall_group_s']),split_wall_ms=1000*st.mean(v['split_uninstrumented_wall_group_s']),event_total_ms=sum(stages.values()),cupti_total_kernel_ms=sum(k['total_us'] for k in kernels.values())/1000,cupti_scan_kernel_ms=sum(k['total_us'] for k in scan.values())/1000,**stages)
    row.update(scan_event_percent=100*stages['scan_wrapper']/sum(stages.values()),query_tile_utilization=v['workload']['query_tile_utilization'],wmma_useful_fraction=v['workload']['wmma_useful_fraction'],scanned_vectors_per_query=v['workload']['scanned_vectors_per_query_mean'])
    rows.append(row)
for name,digest in r['source_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
samples=[json.loads(line) for line in (OUT/'LAION.gpu.jsonl').read_text().splitlines()]
others=[]
for sample in samples:
    for line in sample.get('processes','').splitlines()[1:]:
        p=line.split(',')
        if len(p)>=2 and p[0].strip()==r['gpu_uuid'] and int(p[1].strip())!=sample['pid']:others.append(line)
assert samples and not others,others
metrics={};counter_checks=[]
for v in vs:
    if 'counter_input' not in v:continue
    key=f"LAION_b{v['batch_size']}_c{v['top_c']}_{v['variant']}"
    stem=OUT/(key+'_counters')
    meta=json.loads(stem.with_suffix('.json').read_text())
    assert meta['status']=='complete' and meta['correctness']
    assert meta['input_sha256']==v['counter_input']['sha256']
    assert meta['gpu_uuid']==r['gpu_uuid'] and meta['variant']==v['variant'] and meta['top_c']==v['top_c']
    lines=stem.with_suffix('.csv').read_text().splitlines()
    start=next(n for n,line in enumerate(lines) if line.startswith('"Device"'))
    raw=list(csv.DictReader(lines[start:]));assert len(raw)==17
    assert all(int(a['Invocations'])==1 and 'kernel_query_tiles<' in a['Kernel'] for a in raw)
    metrics[key]={a['Metric Name']:a['Avg'] for a in raw}
    counter_checks.append(dict(key=key,metrics=17,correctness=True,input_hash_matches=True))
assert len(metrics)==4
# Query implementation was not changed by this diagnostic task.
preserved={}
for name in ['integration_copy.py',*[str(p.relative_to(ROOT)) for p in sorted((ROOT/'baseline/query_kernels').glob('*')) if p.suffix in ('.py','.cu','.cpp')]]:
    old_bytes=subprocess.check_output(['git','show',f'cdeaa05:{name}'],cwd=ROOT)
    assert old_bytes==(ROOT/name).read_bytes(),name
    preserved[name]=hashlib.sha256(old_bytes).hexdigest()
(OUT/'REFERENCE_PRESERVATION.json').write_text(json.dumps(dict(commit='cdeaa05',sha256=preserved),indent=2)+'\n')
with (OUT/'STAGE_TIMES.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
(OUT/'HARDWARE_COUNTERS.json').write_text(json.dumps(dict(tool='nvprof 12.4.127',metrics=metrics,checks=counter_checks,caveats=['One warmed isolated scan; multi-pass replay, not formal QPS','Stalls are issue-stall distributions, not additive wall time','Tensor Low (1) is a coarse category, not a percentage']),indent=2)+'\n')
fig,axs=plt.subplots(2,1,figsize=(16,9))
buckets=[('Preprocess/coarse/bias',['preprocess','coarse','bias_cast']),('Static metadata',['static_counts_offsets','static_id_cast']),('Task routing',['task_routing']),('Scan wrapper',['scan_wrapper']),('Final merge',['final_merge'])]
for ax,batch in zip(axs,[1000,10000]):
    rr=sorted([a for a in rows if a['batch']==batch],key=lambda a:(a['top_c'],a['variant']!='reference',a['variant']))
    bottom=np.zeros(len(rr));x=np.arange(len(rr))
    for color,(label,ks) in zip(['#55a868','#8172b3','#dd8452','#4c72b0','#c44e52'],buckets):
        vals=np.array([sum(a[k] for k in ks) for a in rr]);ax.bar(x,vals,bottom=bottom,color=color,label=label);bottom+=vals
    ax.set_xticks(x,[f"{'Original' if a['variant']=='reference' else 'v3' if 'v3' in a['variant'] else 'v6'}\nc={a['top_c']}" for a in rr])
    ax.set_ylabel('Time (ms)');ax.set_title(f'LAION 1M, batch={batch}');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=5)
fig.suptitle('Current query profiling: CUDA event intervals (include host gaps)',y=.94)
fig.tight_layout(rect=(0,0,1,.91));fig.savefig(OUT/'QUERY_STAGE_TIMES.png',dpi=180);plt.close(fig)
lines=['# LAION 最新接纳版本重新 profiling（2026-10-11）','',
f"GPU{r['physical_gpu']}、1M×512、固定P0同一索引、独立query/cosine精确GT。19条正式计时记录＋19份完整CUPTI trace＋4组硬件计数器。所有ID/分数/Recall一致，GPU进程采样未见其他同卡计算任务。原版和全部历史query kernel保持与提交cdeaa05一致。",'',
'本轮仅诊断，不修改查询实现。小batch当前v3 q32/D128＋context，大batch当前v6 q32 alias、无context。小batch v6是未接纳的回退诊断配置。','',
'正式QPS沿用预热2次＋3×3的预处理均值＋pipeline均值。完整连续调用和无插桩分段重放墙钟另列CSV；9次event包含主机发射间隙，CUPTI单次kernel时间另列，clock64插桩周期含等待。所有插桩和nvprof replay均不计正式QPS。', '',
f"静态context准备{r['static_preparation']['seconds']*1000:.3f}ms，{r['static_preparation']['bytes']/2**20:.3f}MiB，归build/load。本次索引准备不作为新的三次完整build结论。",'',
'## 计时与分阶段结果','',
'| batch | top_c | 版本 | Recall | QPS(k) | 查询(ms) | 扫描event占比 | routing(ms) | merge(ms) | CUPTI扫描(ms) |',
'|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|']
for a in rows:
    name='原版' if a['variant']=='reference' else ('v3' if 'v3' in a['variant'] else 'v6')+(' 接纳' if a['accepted'] else ' 诊断')
    lines.append(f"| {a['batch']} | {a['top_c']} | {name} | {a['recall']:.5f} | {a['qps']/1000:.1f} | {a['manual_ms']:.3f} | {a['scan_event_percent']:.1f}% | {a['task_routing']:.3f} | {a['final_merge']:.3f} | {a['cupti_scan_kernel_ms']:.3f} |")
lines+=['','## 扫描内部与工作量','',
'周期为插桩block周期加总，不能当作墙钟占比；逻辑装载量不能当DRAM读流量。WMMA有效比例是有效向量对占含尾块填充向量对的比例。','',
'| batch | top_c | 版本 | 装载/等待% | WMMA/等待% | 评分/top10/等待% | 每query扫描向量 | WMMA有效% |',
'|---:|---:|---|---:|---:|---:|---:|---:|']
for v in vs:
    if v['variant']=='reference':continue
    p=v['scan_cycles']['fractions'];w=v['workload']
    lines.append(f"| {v['batch_size']} | {v['top_c']} | {v['variant']} | {p[0]*100:.1f} | {p[1]*100:.1f} | {p[2]*100:.1f} | {w['scanned_vectors_per_query_mean']:.0f} | {w['wmma_useful_fraction']*100:.1f} |")
lines+=['','## 硬件计数器','',
'预热后的独立扫描、多pass replay。SM activity表示有warp活跃，不能当算力饱和度；stall是发射停顿分布，不能与event占比相加。Tensor Low(1)是粗分类。','',
'| 采样点 | 活跃warp占用率 | DRAM读吞吐 | L2命中 | 同步停顿 | 执行依赖停顿 | 共享内存效率 |',
'|---|---:|---:|---:|---:|---:|---:|']
for key,m in metrics.items():
    lines.append(f"| {key.removeprefix('LAION_')} | {float(m['achieved_occupancy'])*100:.2f}% | {m['dram_read_throughput']} | {m['l2_tex_read_hit_rate']} | {m['stall_sync']} | {m['stall_exec_dependency']} | {m['shared_efficiency']} |")
lines+=['','## 复现与边界','',
'- `bash baseline/run_query_layout_reprofile.sh 5`；结果路径禁止覆盖。',
'- 原始19行计时、全部复核组、输入/索引/源码哈希：`LAION.json`。',
'- 分段表和图：`STAGE_TIMES.csv`、`QUERY_STAGE_TIMES.png`。诊断预算不足以重画完整QPS–Recall曲线，本轮保留此前完整曲线。',
'- 原始trace：19份`*.trace.json.gz`；硬件counter：4组CSV/log/JSON及`HARDWARE_COUNTERS.json`。',
'- local-only扫描输入在`/tmp/lwx_query_profile_layout_20261011/`，不提交；审计见`VALIDATION.json`。',
'- CAGRA没有同场重测；本轮不宣称新加速或超过baseline。']
analysis=OUT/'ANALYSIS.md'
if analysis.exists():lines+=['',analysis.read_text().rstrip()]
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
(OUT/'VALIDATION.json').write_text(json.dumps(dict(status='passed',records=19,trace_files=19,hardware_counter_checks=counter_checks,ground_truth_matches_p0=True,index_matches_p0=True,source_hashes_match=True,query_code_matches_commit='cdeaa05',gpu_samples=len(samples),other_gpu_processes=others,reverse_recheck_rows=sum('recheck' in v for v in vs)),indent=2)+'\n')
print('PASS: 19 timing/trace records, 4 hardware replays, GT/index/code, GPU exclusivity; PNG generated')
