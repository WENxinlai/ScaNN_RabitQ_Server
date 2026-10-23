"""Render only completed, validated stage runs; never substitute historical data."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import statistics as st


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    a=p.parse_args();folder=a.results.resolve();root=Path('/home/lwx')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    data={name:json.loads((folder/f'{name}.json').read_text()) for name in ['T2I','SIFT']}
    stages=next(iter(data.values()))['stages']
    validation=[];flat=[]
    for ds,r in data.items():
        assert r['status']=='complete' and r['same_index_as_p0']
        assert len(r['measurements'])==4 and len(r['batch_control'])==2
        for row in r['measurements']:
            assert row['ids_equal'] and row['scores_equal']
            assert row['invalid_ids']==row['duplicate_ids']==0
            assert len(row['event_stage_ms'])==9
            assert abs(row['seconds']-st.mean(row['preprocess_group_s'])-st.mean(row['pipeline_group_s']))<1e-10
            assert abs(row['qps']*row['seconds']-row['batch_size'])<1e-5
            raw=row['workload']['raw_workload'];blob=gzip.open(root/raw['path'],'rb').read()
            assert hashlib.sha256(blob).hexdigest()==raw['uncompressed_sha256']
            work=json.loads(blob)
            assert sum(work['queries_per_cluster'])==row['batch_size']*row['top_c']
            assert sum(work['scanned_vectors_per_query'])==row['workload']['useful_dot_products']
            trace=row['trace'];assert (root/trace['path']).is_file() and trace['kernels']
            record=dict(dataset=ds,batch=row['batch_size'],top_c=row['top_c'],routing=row['routing'],backend=row['backend'],
                recall=row['recall_at_10'],qps=row['qps'],manual_ms=row['seconds']*1000,
                continuous_ms=row['continuous_seconds']*1000,split_wall_ms=st.mean(row['split_wall_group_s'])*1000,
                scanned_vectors=row['workload']['scanned_vectors_per_query_mean'],
                tile_utilization=row['workload']['query_tile_utilization'],
                cupti_scan_ms=sum(v['total_us'] for k,v in trace['kernels'].items() if 'kernel_query_tiles' in k)/1000,
                **{s:st.mean(v[s] for v in row['event_stage_ms']) for s in stages})
            flat.append(record)
        for row in r['batch_control']:
            assert row['ids_scores_candidates_equal'] and row['invalid_ids']==row['duplicate_ids']==0
            assert len(row['wall_group_s'])==6
            assert abs(row['seconds']-st.mean(row['wall_group_s']))<1e-10
        for batch in [1000,10000]:
            pair=[v for v in flat if v['dataset']==ds and v['batch']==batch]
            assert pair[0]['recall']==pair[1]['recall']
        validation.append(dict(dataset=ds,measurements=4,fixed_query_schedules=2,
                               p0_and_ids_scores_recall_workload_verified=True))
    with (folder/'STAGE_TIMES.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]),lineterminator='\n');w.writeheader();w.writerows(flat)
    colors=plt.get_cmap('tab10').colors
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    labels=['Preprocess','Coarse selection','Bias / cast','Index metadata','Task routing','Scan wrapper','Final merge']
    for ax,(ds,batch) in zip(axes.flat,[(d,b) for d in data for b in [1000,10000]]):
        rows=[v for v in flat if v['dataset']==ds and v['batch']==batch]
        bottom=np.zeros(2)
        for j,s in enumerate(stages):
            vals=np.array([v[s] for v in rows])*1000/batch
            ax.bar([0,1],vals,bottom=bottom,color=colors[j],label=labels[j]);bottom+=vals
        ax.set_xticks([0,1],['Reference routing','Histogram routing'])
        ax.set_ylabel('CUDA event time / query (us)')
        ax.set_title(f'{ds}, batch={batch}, top_c={rows[0]["top_c"]}')
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    handles,lab=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,lab,loc='outside upper center',ncol=4)
    fig.savefig(folder/'QUERY_STAGE_TIMES.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,(ds,r) in zip(axes,data.items()):
        rows=r['batch_control'];vals=[v['seconds']*1000 for v in rows]
        ax.bar([0,1],vals,color=['#777777','#0072B2'])
        ax.set_xticks([0,1],['10 x 1000','1 x 10000']);ax.set_ylabel('Total time for 10K queries (ms)')
        ax.set_title(f'{ds}, fixed backend and top_c={rows[0]["top_c"]}')
        for k,v in enumerate(vals):ax.annotate(f'{v:.2f}',(k,v),xytext=(0,4),textcoords='offset points',ha='center')
        ax.margins(y=.18)
    fig.savefig(folder/'FIXED_QUERY_BATCH.png',dpi=180);plt.close(fig)
    lines=['# 优势验证第一阶段：最新版查询阶段与batch分析','',
        '2026-10-23；T2I/SIFT各1M，同GPU独立进程串行，固定P0索引、cosine精确GT、k10。',
        '本阶段复用历史预算，仅定点比较当前扫描backend的两条任务路由。未执行新增单query/非融合CUDA消融、基线显存或构建性能实验。','',
        '## 正式查询计时','',
        '预热2次＋3×3。主QPS保持历史预处理均值＋pipeline均值；连续调用墙钟另列。reference在下表指旧任务路由，扫描仍为当前backend。','',
        '| 数据集 | batch | top_c | 路由 | Recall | QPS(k) | 主时间(ms) | 连续时间(ms) |',
        '|---|---:|---:|---|---:|---:|---:|---:|']
    for v in flat:
        lines.append(f'| {v["dataset"]} | {v["batch"]} | {v["top_c"]} | {v["routing"]} | {v["recall"]:.5f} | {v["qps"]/1000:.1f} | {v["manual_ms"]:.3f} | {v["continuous_ms"]:.3f} |')
    lines+=['','## 计时稳定性','',
        '下表为保留全部正序/反序pipeline组的最大/最小比；超过1.08提示波动。反序后仍有明显波动的小batch不能用均值细差作为稳定速度结论；本轮结果不替换历史QPS曲线。','',
        '| 数据集/batch | 路由 | 组数 | pipeline最大/最小 |',
        '|---|---|---:|---:|']
    for ds,r in data.items():
        for v in r['measurements']:
            g=v['pipeline_group_s']
            lines.append(f'| {ds}/{v["batch_size"]} | {v["routing"]} | {len(g)} | {max(g)/min(g):.3f} |')
    lines+=['','## 阶段及工作量','',
        '以下为独立event/CUPTI诊断，不能与正式墙钟相加。scan wrapper含输出分配/初始化、tile准备及融合候选评分/top10；CUPTI扫描列只统计kernel_query_tiles。',
        '诊断回放将独立ID cast归于index_metadata；reference生产路径的该cast在路由之后，因此另测回放墙钟，不把event分解当成完全无扰动的生产计时。','',
        '| 数据集/batch | 路由 | 路由event(ms) | 扫描event(ms) | CUPTI扫描(ms) | 合并event(ms) | 每query扫描量 | tile填充率 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for v in flat:
        lines.append(f'| {v["dataset"]}/{v["batch"]} | {v["routing"]} | {v["task_routing"]:.3f} | {v["scan_wrapper"]:.3f} | {v["cupti_scan_ms"]:.3f} | {v["final_merge"]:.3f} | {v["scanned_vectors"]:.1f} | {v["tile_utilization"]:.3f} |')
    lines+=['','## 固定同一10K query的batch对照','',
        '候选簇/ID/分数逐元素一致；固定backend/top_c/context/histogram。两个方案都预分配同尺寸最终输出缓冲，逐批写回GPU输出的copy计时。正序、反序各3组全部保留。此时间是10K条完整连续工作负载，不能与前表split-sum QPS直接混用。','',
        '| 数据集 | backend / top_c | 10×1000(ms) | 1×10000(ms) | 整批相对分批加速 | 两种时间的最大/最小比 |',
        '|---|---|---:|---:|---:|---|']
    for ds,r in data.items():
        x,y=r['batch_control']
        spread=[max(v['wall_group_s'])/min(v['wall_group_s']) for v in [x,y]]
        lines.append(f'| {ds} | {x["backend"]} / {x["top_c"]} | {x["seconds"]*1000:.3f} | {y["seconds"]*1000:.3f} | {x["seconds"]/y["seconds"]:.3f}× | {spread[0]:.3f} / {spread[1]:.3f} |')
    lines+=['','## 解释边界与下一步','',
        '- 部署点的query组成及SIFT backend/top_c不同，不能仅凭两batch部署时间归因于共享。固定10K对照消除了这些差异，但仍不能独立区分launch摊销与数据复用。',
        '- 本轮提供逻辑加载量与tile计数，没有采集物理DRAM字节或因果性的单query/非融合对照；不据此宣称已证明共享或Tensor Core贡献。',
        '- 历史CAGRA/IVF-RaBitQ未重测；未产生新的跨方法速度结论或显存结论。',
        '- 下一步优先多query共享、局部top10融合的公平消融及三方法显存审计，具体网格先确认。',
        '- 原始JSON保留时序、重测、指纹和源码SHA；工作量及CUPTI trace以gzip归档。PNG不输出PDF。','']
    (folder/'REPORT.md').write_text('\n'.join(lines))
    monitor_audit=[]
    for ds in data:
        path=folder/f'{ds}.gpu.jsonl';samples=[json.loads(line) for line in path.read_text().splitlines()]
        foreign=[]
        for sample in samples:
            for line in sample['processes'].splitlines():
                if line.startswith(data[ds]['gpu_uuid']):
                    if int(line.split(',')[1].strip())!=sample['pid']:foreign.append(line)
        assert not foreign,foreign
        monitor_audit.append(dict(dataset=ds,samples=len(samples),foreign_process_samples=len(foreign)))
    assert len({r['gpu_uuid'] for r in data.values()})==1
    (folder/'VALIDATION.json').write_text(json.dumps(dict(status='passed',checks=validation,gpu_monitor=monitor_audit,
        source_hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [folder/'T2I.json',folder/'SIFT.json',folder/'CORRECTNESS.json']}),indent=2)+'\n')
    print('Validated',len(flat),'stage rows and 4 fixed-query schedules; wrote report and two PNGs')


if __name__=='__main__':
    main()
