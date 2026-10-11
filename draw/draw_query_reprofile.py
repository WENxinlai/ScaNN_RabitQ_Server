"""Audit and summarize approved current-backend query profiling; PNG only."""
import csv
import hashlib
import json
from pathlib import Path
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'V100/query_optimization/20261011_reprofile'
DATA={ds:json.loads((OUT/f'{ds}.json').read_text()) for ds in ['LAION','SIFT']}
rows=[]; checks=[]
for ds,r in DATA.items():
    assert r['status']=='complete' and r['same_index_as_p0'] and len(r['measurements'])==12
    for batch in [1000,10000]:
        vs=[v for v in r['measurements'] if v['batch_size']==batch]
        assert len(vs)==6 and len({v['top_c'] for v in vs})==3
        for c in {v['top_c'] for v in vs}:
            a,b=[v for v in vs if v['top_c']==c]
            assert a['recall_at_10']==b['recall_at_10']
            assert a['workload']['useful_dot_products']==b['workload']['useful_dot_products']
    for v in r['measurements']:
        assert v['correctness']['ids_equal'] and v['correctness']['scores_equal']
        assert v['correctness']['max_score_abs_error']==0 and v['invalid_ids']==v['duplicate_ids']==0
        assert len(v['event_stage_ms'])==9
        assert abs(v['seconds']-(st.mean(v['preprocess_group_s'])+st.mean(v['pipeline_group_s'])))<1e-12
        assert abs(v['qps']-v['batch_size']/v['seconds'])<1e-7
        assert (ROOT/v['trace']['path']).exists()
        stages={s:st.mean(e[s] for e in v['event_stage_ms']) for s in r['stages']}
        pure=sum(k['total_us'] for k in v['trace']['kernels'].values())/1000
        scan=sum(k['total_us'] for n,k in v['trace']['kernels'].items() if 'kernel_query_tiles<' in n or 'kernel_fused_topk<' in n)/1000
        row=dict(dataset=ds,batch=v['batch_size'],top_c=v['top_c'],variant=v['variant'],recall=v['recall_at_10'],qps=v['qps'],manual_ms=1000*v['seconds'],continuous_ms=1000*st.mean(v['continuous_wall_group_s']),split_wall_ms=1000*st.mean(v['split_uninstrumented_wall_group_s']),event_total_ms=sum(stages.values()),cupti_total_kernel_ms=pure,cupti_scan_kernel_ms=scan,**stages)
        row.update(scan_event_percent=100*stages['scan_wrapper']/sum(stages.values()),query_tile_utilization=v['workload']['query_tile_utilization'],wmma_useful_fraction=v['workload']['wmma_useful_fraction'],scanned_vectors_per_query=v['workload']['scanned_vectors_per_query_mean'])
        rows.append(row)
    for name,digest in r['source_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    samples=[json.loads(line) for line in (OUT/f'{ds}.gpu.jsonl').read_text().splitlines()]
    others=[]
    for sample in samples:
        for line in sample.get('processes','').splitlines()[1:]:
            p=line.split(',')
            if len(p)>=2 and p[0].strip()==r['gpu_uuid'] and int(p[1].strip())!=sample['pid']:others.append(line)
    assert not others,others
    checks.append(dict(dataset=ds,rows=12,gpu_samples=len(samples),other_gpu_processes=others,source_hashes_match=True,index_hashes_match_p0=True))
assert DATA['LAION']['finished'] < DATA['SIFT']['started']
assert DATA['LAION']['gpu_uuid']==DATA['SIFT']['gpu_uuid']
with (OUT/'STAGE_TIMES.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
fig,axs=plt.subplots(2,2,figsize=(14,9))
colors=['#55a868','#8172b3','#dd8452','#4c72b0','#c44e52']
for ax,(ds,batch) in zip(axs.flat,[(d,b) for d in DATA for b in [1000,10000]]):
    rr=[r for r in rows if r['dataset']==ds and r['batch']==batch]
    left=np.zeros(len(rr));x=np.arange(len(rr))
    buckets=[('Preprocess/coarse/bias',['preprocess','coarse','bias_cast']),('Static metadata',['static_counts_offsets','static_id_cast']),('Task routing',['task_routing']),('Scan wrapper',['scan_wrapper']),('Final merge',['final_merge'])]
    for color,(label,ks) in zip(colors,buckets):
        vals=np.array([sum(r[k] for k in ks) for r in rr]);ax.bar(x,vals,bottom=left,color=color,label=label);left+=vals
    ax.set_xticks(x,[f"{'Original' if r['variant']=='reference' else 'Ours'}\nc={r['top_c']}" for r in rr],fontsize=9)
    ax.set_ylabel('Time (ms)');ax.set_title(f'{ds} 1M, batch={batch}');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',ncol=5)
fig.suptitle('Query stage profiling — CUDA event intervals (include host gaps)',y=.94)
fig.tight_layout(rect=(0,0,1,.91));fig.savefig(OUT/'QUERY_STAGE_TIMES.png',dpi=180);plt.close(fig)
lines=['# 当前接纳版本查询 profiling（2026-10-11）','',
'LAION/SIFT各1M、GPU6、独立进程串行；12个历史预算点，原版和当前接纳版共24条记录。固定索引七张量指纹与P0一致，所有ID/分数/Recall一致。无新查询实现或搜索预算。','',
'正式QPS来自无插桩生产调用，预热2次＋3×3；预处理均值＋pipeline均值。另测连续墙钟、分阶段重放、9次event和单次CUPTI trace。event包含主机发射间隙；插桩block周期含等待，不当作墙钟比例。静态context准备另归build/load。','',
'## 当前版分阶段结果','',
'| 数据集 | batch | top_c | Recall | QPS(k) | 查询(ms) | 扫描event占比 | routing(ms) | merge(ms) | CUPTI扫描(ms) |',
'|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:
    if r['variant']!='reference':lines.append(f"| {r['dataset']} | {r['batch']} | {r['top_c']} | {r['recall']:.5f} | {r['qps']/1000:.1f} | {r['manual_ms']:.3f} | {r['scan_event_percent']:.1f}% | {r['task_routing']:.3f} | {r['final_merge']:.3f} | {r['cupti_scan_kernel_ms']:.3f} |")
lines+=['','## 扫描内部插桩与工作量','',
'仅针对当前接纳实现，以下周期比例包含同步等待、插桩扰动及并行block周期加总。候选数指逻辑扫描数量，不能当作DRAM读取量；矩阵有效比例按实际启用的16行WMMA warp及候选尾块计算。','',
'| 数据集 | batch | top_c | 装载/等待周期% | WMMA/等待周期% | 评分/top10/等待周期% | 每query扫描向量 | 有效矩阵计算% |',
'|---|---:|---:|---:|---:|---:|---:|---:|']
for ds,r in DATA.items():
    for v in r['measurements']:
        if v['variant']=='reference':continue
        p=v['scan_cycles']['fractions'];w=v['workload']
        lines.append(f"| {ds} | {v['batch_size']} | {v['top_c']} | {p[0]*100:.1f} | {p[1]*100:.1f} | {p[2]*100:.1f} | {w['scanned_vectors_per_query_mean']:.0f} | {w['wmma_useful_fraction']*100:.1f} |")
lines+=['','## 产物与复现','',
'- `STAGE_TIMES.csv`保留原版/当前版24条分阶段、无插桩与CUPTI时间；原始JSON保留全部组、复测及来源哈希。','- `QUERY_STAGE_TIMES.png`仅阶段耗时，不由三个诊断预算绘制完整QPS–Recall曲线。','- `*.trace.json.gz`为24份完整trace，`*.gpu.jsonl`为运行监测。','- `bash baseline/run_query_reprofile.sh 6`；仅新目录运行，已有结果禁止覆盖。','- 硬件采样见后续分析；`ncu`为缺失组件的包装脚本，使用已安装nvprof尝试V100指标。']
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
(OUT/'VALIDATION.json').write_text(json.dumps(dict(status='passed',checks=checks,serial=True,scope='Timing/trace/data/code audit; hardware counters audited separately'),indent=2)+'\n')
print('Validated 24 rows, 12 paired points; generated report and PNG')

# Counter parsing is independent of production timing; preserve raw units.
metrics={};counter_checks=[]
for ds in DATA:
    for batch in [1000,10000]:
        stem=OUT/f'{ds}_b{batch}_counters'
        meta=json.loads(stem.with_suffix('.json').read_text())
        assert meta['status']=='complete' and meta['correctness']
        lines=stem.with_suffix('.csv').read_text().splitlines()
        start=next(n for n,line in enumerate(lines) if line.startswith('"Device"'))
        raw=list(csv.DictReader(lines[start:]));assert len(raw)==17
        assert all(int(v['Invocations'])==1 and 'kernel_query_tiles<' in v['Kernel'] for v in raw)
        match=next(v for v in DATA[ds]['measurements'] if v['batch_size']==batch and v.get('counter_input'))
        assert meta['variant']==match['variant'] and meta['top_c']==match['top_c']
        assert meta['input_sha256']==match['counter_input']['sha256']
        assert meta['gpu_uuid']==DATA[ds]['gpu_uuid']
        # Counter units retained as nvprof prints them; low(1) is ordinal, not 10%.
        metrics[f'{ds}/{batch}']={v['Metric Name']:v['Avg'] for v in raw}
        counter_checks.append(dict(dataset=ds,batch=batch,metrics=17,input_hash_matches=True,correctness=True))
(OUT/'HARDWARE_COUNTERS.json').write_text(json.dumps(dict(tool='nvprof 12.4.127',metrics=metrics,checks=counter_checks,caveats=['One warmed isolated scan at historical >=.95 budget per group','Multi-pass kernel replay; not formal QPS','Stall metrics are sampled issue-stall distributions, not additive wall time','Tensor utilization Low (1) is a coarse tool category, not measured percent','No hardware counters collected for reference; only accepted backends']),indent=2)+'\n')
text=['','## 硬件计数器：已成功采集','',
'已安装 nvprof 12.4.127 在V100上采集四组≥.95代表点，每组17项指标，捕获相同输入的当前接纳扫描kernel。每组仅一次预热后的逻辑调用，工具通过kernel replay采集；输入哈希及ID/分数验证通过。原始CSV、执行日志和JSON保留。没有采集原版硬件计数器。','',
'以下stall值是工具的发射停顿分布，不能与event耗时或clock64周期相加；SM activity接近100%只说明SM多数时间有活跃warp，不能等同计算单元饱和。Tensor利用率四组均为工具粗粒度类别Low (1)，不能解释成精确10%。','',
'| 数据集 | batch | 活跃warp占用率 | DRAM读吞吐 | L2读取命中率 | 同步停顿 | 执行依赖停顿 | 共享内存效率 |',
'|---|---:|---:|---:|---:|---:|---:|---:|']
for key,m in metrics.items():
    ds,batch=key.split('/')
    text.append(f"| {ds} | {batch} | {float(m['achieved_occupancy'])*100:.2f}% | {m['dram_read_throughput']} | {m['l2_tex_read_hit_rate']} | {m['stall_sync']} | {m['stall_exec_dependency']} | {m['shared_efficiency']} |")
text+=['',
'四组local load/store transactions均为0；已有消除局部栈访问的优化效果得到本次硬件计数支持。共享内存效率约9.7%–14.2%值得进一步分析，但该指标本身不能定位到具体bank冲突或源代码行，需要结合WMMA装载事务与布局验证。','',
'## 下一轮优先级（建议，尚未实施新的优化）','',
'1. **LAION大batch：优先改变扫描的数据布局和驻留方式。** 扫描仍占96.5%–98.4%，≥.95点实际warp占用率6.25%；trace为128线程、84KiB共享内存/block，每SM最多一个block。执行依赖停顿约64%，DRAM读吞吐仅12.2GB/s，Tensor利用率低。因此重点是增加可并发工作的warp、缩短WMMA/装载依赖链。先检查shared operand布局及小幅padding/swizzle对事务和并发容量的影响，再研究紧凑query驻留或候选分块复用；不能直接重试已失败的D128/D256重复装载方案。','',
'2. **LAION小batch：减少重复装载指令和跨warp等待。** 装载/等待占插桩周期52%–54%，同步停顿35.8%，L2读取命中91.1%。≥.95点逻辑query装载约4.9GB，而实际总DRAM读约0.60GB，说明逻辑读取大量由cache承接，不能简单归因为显存带宽。候选块32/64或query片段复用值得单独消融，但须控制寄存器/shared开销并保留累加顺序。','',
'3. **SIFT：优先稀疏任务利用率和同步，其次评分/top10。** 小batch有效WMMA矩阵比例仅58.6%–85.3%，≥.95点同步停顿45.3%，warp执行效率77.6%。应分析稀疏query簇任务的紧凑warp分配，避免全块等待少量有效query。简单缩小tile之前未稳定胜出，下一步需改变任务/warp组织并计入准备成本。评分/top10约占插桩周期33%–38%，可以继续研究稳定选择，但不能据此视作同等墙钟收益；第四轮协作评分负结果仍保留。','',
'4. **任务整理和最终merge作为次级方向。** SIFT小batch routing约0.30ms，具有优化价值；但扫描仍占75.7%–81.2%，即使去掉全部扫描外event开销，理想上限也约1.23–1.32倍。LAION大batch相应仅1.02–1.04倍。该上限是event分解下的估算，不能凭优化Python调度承诺追平CAGRA。','',
'**结论：当前扫描实现受到低并发、执行依赖及同步等因素限制，未见达到显存带宽或Tensor算力上限的证据。下一阶段优先布局/任务组织层面的优化，降低继续微调barrier或维度块的优先级。** 这些建议仍是待验证假设；本轮未改变生产后端、搜索预算和Recall，不发布新增优化加速或与CAGRA同场对照。','',
'四组正式数据、完整trace和硬件counter都已归档。后续实现/性能网格按AGENTS.md另行确认。']
with (OUT/'REPORT.md').open('a') as f:f.write('\n'.join(text)+'\n')
validation=json.loads((OUT/'VALIDATION.json').read_text());validation.update(hardware_counter_checks=counter_checks,scope='24 timing/trace records + 4 accepted-backend hardware counter replays')
(OUT/'VALIDATION.json').write_text(json.dumps(validation,indent=2)+'\n')
print('Hardware counter audit passed, report conclusions appended')
