"""Explain the matched 16/32-query sharing experiment and its limits."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODES=['shared32','shared32_padded','private16']
NAMES={'shared32':'32条共享（当前）','shared32_padded':'32条共享（等容量）','private16':'两组16条独立加载'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    a=p.parse_args();folder=a.results;root=Path('/home/lwx')
    r=json.loads((folder/'T2I.json').read_text());rows=r['measurements']
    assert r['status']=='completed' and r['same_index_as_p0'] and len(rows)==6
    correct=json.loads((folder/'CORRECTNESS.json').read_text())
    assert correct['status']=='passed' and correct['count']==24
    for file,sha in r['source_sha256'].items():
        assert hashlib.sha256((root/file).read_bytes()).hexdigest()==sha,file
    for file,sha in correct['source_sha256'].items():
        assert hashlib.sha256((root/file).read_bytes()).hexdigest()==sha,file
    assert 'ERROR SUMMARY: 0 errors' in (folder/'MEMCHECK.log').read_text()
    for line in (folder/'T2I.gpu.jsonl').read_text().splitlines():
        mon=json.loads(line)
        for proc in mon['processes'].strip().splitlines()[1:]:
            f=[v.strip() for v in proc.split(',')]
            if f[0]==r['gpu_uuid']: assert int(f[1])==mon['pid'], 'Other process on measured GPU'
    for v in rows:
        assert v['ids_scores_equal'] and v['local_top10_equal'] and v['invalid_ids']==v['duplicate_ids']==0
        w=v['workload']['raw_workload']; blob=gzip.decompress((root/w['path']).read_bytes())
        assert hashlib.sha256(blob).hexdigest()==w['uncompressed_sha256']
        kernels=[k for name,k in v['trace']['kernels'].items() if 'kernel_query_tiles<' in name]
        assert len(kernels)==1 and kernels[0]['count']==1
        v['scan_ms']=kernels[0]['total_us']/1000
        v['resources']=kernels[0]['launches'][0]
        assert v['resources']['shared memory']==v['sharing']['dynamic_shared_bytes']
    comparisons=[]
    for batch in [1000,10000]:
        data={v['mode']:v for v in rows if v['batch_size']==batch}
        assert set(data)==set(MODES)
        assert len({v['workload']['raw_workload']['uncompressed_sha256'] for v in data.values()})==1
        assert len({v['recall_at_10'] for v in data.values()})==1
        s,p,d=[data[k] for k in MODES]
        comparisons.append(dict(batch=batch,current_vs_private=d['seconds']/s['seconds'],
            same_capacity_sharing=d['seconds']/p['seconds'],
            smaller_capacity=p['seconds']/s['seconds'],
            logical_load_reduction=1-s['sharing']['candidate_code_load_bytes_logical']/d['sharing']['candidate_code_load_bytes_logical']))
    lines=['# T2I 多查询共享候选数据：16/32条共享消融', '',
        '## 1. 实验目的', '',
        '本轮验证当前kernel中两个16-query计算组共用候选编码的价值。固定32条query一组、相同Tensor Core计算、候选及融合top10，只改变候选数据是否重复加载/解码。',
        '它回答共享粒度从16扩到32是否有效。此前同10K查询分批实验验证了整体batch效应，本轮进一步缩小到一个实现设计；仍未包含单query对照。', '',
        '## 2. 对照怎么设置', '',
        '| 版本 | 加载/解码方式 | 片上共享内存/block | 用途 |',
        '|---|---|---:|---|',
        '| 32条共享（当前） | 两个计算组共用一份候选tile | 24 KiB | 当前生产实现 |',
        '| 32条共享（等容量） | 仍共用一份，额外预留空间 | 32 KiB | 隔离容量变化 |',
        '| 两组16条独立加载 | 两个加载组分别准备一份候选tile | 32 KiB | 减少跨计算组共享 |', '',
        '三个版本每block均128线程、query tile均32，WMMA有效/补齐计算量和融合top10相同。尾组不足16条时不加载无用途的第二份候选。',
        '重点比较后两行：容量相同，观察减少重复加载/解码后的效果；第一行与第二行再观察容量变化。加载线程分工及编译寄存器仍可能不同，需要结合资源表解释。', '',
        '## 3. 数据、质量与计时口径', '',
        f"- T2I1M、独立query前1000/10000、cosine精确GT、k10、top_c48，GPU{r['physical_gpu']}（{r['gpu_uuid']}）串行。固定P0七张量指纹、v6q32、histogram、无context。",
        '- 24组合成检查通过，含D128/D256、空/短/长簇、query尾组及同分；memcheck零错误。正式数据的候选、局部和最终ID/分数完全一致。',
        '- 预热2次＋3×3，正反序并保留全部组；波动超过8%再反序。计时包含完整query预处理、选簇、元数据、任务准备、动态分配、扫描和最终GPU top10。',
        '- 排除IO、共同归一化、传输、GT、JIT、索引构建；未新增静态缓存。这里是连续完整查询墙钟，不覆盖历史拆分计时QPS曲线。',
        '- GPU2/GPU6空闲窗口在正式启动前被其他任务占用，独占检查退出，记录保留attempt_gpu2/attempt_gpu6；最终卡号见上文。其他卡有高负载，监控记录保存；不同轮不同卡绝对时间不直接比较。', '',
        '## 4. 正式测量结果', '',
        '| batch | 版本 | Recall@10 | 完整查询(ms) | QPS(k) | 组数 | 组最大/最小 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for v in rows:
        lines.append(f"| {v['batch_size']} | {NAMES[v['mode']]} | {v['recall_at_10']:.5f} | {v['seconds']*1000:.3f} | {v['qps']/1000:.1f} | {len(v['groups_s'])} | {v['spread']:.3f} |")
    lines+=['', '以下倍率均为分母对应方案的吞吐增益；大于1表示共享或较小容量方案更快，各项不能相加。', '',
        '| batch | 当前共享 vs 独立加载 | 同容量共享 vs 独立加载 | 当前24KiB vs 共享32KiB | 逻辑编码加载量减少 |',
        '|---|---:|---:|---:|---:|']
    for c in comparisons:
        lines.append(f"| {c['batch']} | {c['current_vs_private']:.3f}× | {c['same_capacity_sharing']:.3f}× | {c['smaller_capacity']:.3f}× | {c['logical_load_reduction']*100:.1f}% |")
    lines+=['', '## 5. 原因分析：扫描、加载量和片上资源', '',
        'CUPTI和event另行采样，不进入正式时间。逻辑加载量来自每簇实际query数与向量数，是代码发起的候选编码请求，未考虑缓存命中；不能等同DRAM实际流量。', '',
        '| batch | 版本 | CUPTI扫描(ms) | 扫描封装event(ms) | 逻辑编码加载(MiB) | 每线程寄存器 | 共享内存/block(KiB) |',
        '|---|---|---:|---:|---:|---:|---:|']
    for v in rows:
        lines.append(f"| {v['batch_size']} | {NAMES[v['mode']]} | {v['scan_ms']:.3f} | {st.mean(e['scan_wrapper'] for e in v['event_stage_ms']):.3f} | {v['sharing']['candidate_code_load_bytes_logical']/2**20:.2f} | {v['resources']['registers per thread']} | {v['resources']['shared memory']/1024:.0f} |")
    lines+=['', '共享版本按ceil(簇query数/32)加载候选，独立版本按ceil(簇query数/16)加载。小batch存在不足16/32条的尾组，所以重复加载量不会严格翻倍。较大batch可供同簇处理的query更多，复用机会更充分。',
        '共享还减少候选uint8到half转换和片上候选存储的重复工作；时间差也受加载线程分工、寄存器、共享内存容量与驻留调度影响。本轮未采硬件DRAM/实际occupancy计数，不能断言全部收益来自带宽或某个驻留数。', '',
        '## 6. 能得出的结论与适用范围', '']
    for c in comparisons:
        lines.append(f"- batch={c['batch']}：同容量对照的共享吞吐倍率为{c['same_capacity_sharing']:.3f}×，当前整体方案相对独立加载为{c['current_vs_private']:.3f}×；逻辑编码加载减少{c['logical_load_reduction']*100:.1f}%。具体稳定性同时看各组离散程度，细小差异不单凭均值定性。")
    lines+=['- 本轮是现有设计的消融验证，生产实现未新增速度提升。不能把这个倍率当作相对CAGRA的加速，也不能和融合top10的倍率直接相加。',
        '- 只验证T2I/c48及16到32条共享，没有证明所有数据集/预算都受益，也没有隔离“单query vs 多query”或Tensor Core相对普通CUDA内积的全部效果。', '',
        '## 7. 下一步', '',
        '优先完成Ours/CAGRA/cuVS IVF-RaBitQ的同质量显存审计，区分完整常驻索引、查询峰值、构建峰值和内存池预留。若继续扩展共享消融，需另行确定单query实现和硬件流量采样口径；不能用低效空矩阵填充作为对照。', '',
        '代码：`baseline/similarity_join_analysis/sharing/`；本目录包含原始时间/trace/工作量和SHARING_ABLATION.png。', '']
    (folder/'REPORT.md').write_text('\n'.join(lines))
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for ax,batch in zip(axes,[1000,10000]):
        pair=[next(v for v in rows if v['batch_size']==batch and v['mode']==m) for m in MODES]
        means=[v['seconds']*1000 for v in pair]
        bars=ax.bar(['Shared 32\n24 KiB','Shared 32\n32 KiB control','Private 16+16\n32 KiB'],means,color=['#0072B2','#56B4E9','#D55E00'])
        ax.bar_label(bars,fmt='%.3f ms',padding=4)
        for x,v in enumerate(pair):ax.plot([x]*len(v['groups_s']),[s*1000 for s in v['groups_s']],'k.',markersize=4)
        ax.set_ylim(0,max(max(v['groups_s'])*1000 for v in pair)*1.25)
        ax.set_title(f'T2I 1M, batch={batch}, top_c=48');ax.set_ylabel('Full query time (ms)');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.savefig(folder/'SHARING_ABLATION.png',dpi=180);plt.close(fig)
    (folder/'VALIDATION.json').write_text(json.dumps(dict(status='passed',count=6,comparisons=comparisons),indent=2)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':main()
