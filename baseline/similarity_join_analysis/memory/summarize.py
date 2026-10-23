"""Audit isolated workers and report allocation scopes without conflating pools."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics as st


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--results',type=Path,required=True)
    a=p.parse_args();folder=a.results;root=Path('/home/lwx');mib=2**20
    status=json.loads((folder/'STATUS.json').read_text())
    assert status['status']=='completed' and len(status['runs'])==8
    data={};audits=[]
    snapshot_path=folder/'SOURCE_SNAPSHOTS.json'
    snapshots=json.loads(snapshot_path.read_text()) if snapshot_path.exists() else {}
    for entry in status['runs']:
        name=entry['name'];r=json.loads((folder/f'{name}.json').read_text())
        assert r['status']=='completed' and not r['smoke']
        for path,sha in r['source_sha256'].items():
            actual=hashlib.sha256((root/path).read_bytes()).hexdigest()
            if actual!=sha:
                archived=folder/snapshots[path][sha]
                assert hashlib.sha256(archived.read_bytes()).hexdigest()==sha,path
        sampled=[];samples=0
        for line in (folder/f'{name}.gpu.jsonl').read_text().splitlines():
            obs=json.loads(line);samples+=1
            assert obs['processes'].startswith('gpu_uuid,'),'GPU monitoring unavailable'
            for proc in obs['processes'].splitlines()[1:]:
                parts=[v.strip() for v in proc.split(',')]
                if parts and parts[0]==r['gpu_uuid']:
                    assert int(parts[1])==obs['pid'],f'Competing GPU process in {name}: {proc}'
                    sampled.append(float(parts[3].split()[0]))
        assert samples and sampled,'Missing GPU samples'
        for q in r['queries']:
            assert q['valid'] and all(v['valid'] for v in q['correctness_calls'])
            if r['method']=='ours':assert q['all_calls_match_pre_release']
        data[name]=r
        audits.append(dict(run=name,monitor_samples=samples,sampled_process_peak_mib=max(sampled),
                           eligible=r['eligible_for_equal_quality_comparison']))
    assert len({v['gpu_uuid'] for v in data.values()})==1
    assert len({v['ground_truth']['base_sha256'] for v in data.values()})==1
    assert len({v['ground_truth']['query_sha256'] for v in data.values()})==1
    rows=[];builds=[]
    for method in ['ours','cagra']:
        mem=[data[f'{method}_memory_{j}'] for j in range(3)]
        timing=data[f'{method}_timing_0']
        payload=[v['inventory']['unique_storage_bytes'] if method=='ours' else
                 sum(w['logical_bytes'] for w in v['inventory']['views']) for v in mem]
        build=dict(method=method,index_logical_or_storage_mib=st.mean(payload)/mib,
            resident_active_mib=st.mean(v['resident_search_ready']['active_bytes'] for v in mem)/mib,
            program_with_base_active_mib=st.mean(v['resident_with_base']['active_bytes'] for v in mem)/mib,
            build_peak_active_mean_mib=st.mean(v['fresh_build_memory']['peak_active_bytes'] for v in mem)/mib,
            build_peak_active_max_mib=max(v['fresh_build_memory']['peak_active_bytes'] for v in mem)/mib,
            build_pool_reserved_max_mib=max(v['fresh_build_memory']['peak_reserved_bytes'] for v in mem)/mib,
            build_peak_repeats_mib=[v['fresh_build_memory']['peak_active_bytes']/mib for v in mem],
            uninstrumented_build_seconds_single_preparation=timing['build_seconds'])
        builds.append(build)
        for batch in [1000,10000]:
            calls=[c for v in mem for q in v['queries'] if q['batch']==batch for c in q['memory_calls']]
            qs=[q for v in mem for q in v['queries'] if q['batch']==batch]
            tr=next(q for q in timing['queries'] if q['batch']==batch)
            recalls=[c['recall_at_10'] for q in qs+[tr] for c in q['correctness_calls']]
            rows.append(dict(method=method,batch=batch,recall_min=min(recalls),recall_max=max(recalls),
                eligible=all(q['meets_recall_target'] for q in qs+[tr]),
                resident_active_mib=build['resident_active_mib'],query_input_mib=batch*200*4/mib,
                query_peak_active_mean_mib=st.mean(c['peak_active_bytes'] for c in calls)/mib,
                query_peak_active_max_mib=max(c['peak_active_bytes'] for c in calls)/mib,
                query_extra_peak_max_mib=max(c['extra_peak_active_bytes'] for c in calls)/mib,
                query_pool_reserved_max_mib=max(c['peak_reserved_bytes'] for c in calls)/mib,
                query_seconds=tr['seconds'],qps=tr['qps'],timing_spread=max(tr['group_seconds'])/min(tr['group_seconds']),
                sampled_process_peak_lower_bound_mib=max(v['sampled_process_peak_mib'] for v in audits if v['run'].startswith(method))))
    for name,table in [('MEMORY_COMPARISON.csv',rows),('BUILD_MEMORY.csv',builds)]:
        with (folder/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n');w.writeheader();w.writerows(table)
    lines=['# T2I 完整显存比较：Ours / CAGRA','',
        '## 1. 实验目的','',
        '验证当前查询优势是否同时伴随更低的索引常驻空间、查询峰值或构建峰值。这是已有实现的测量，不新增生产kernel优化。三类空间分别回答部署规模、查询batch容量和构建可行性，不能只凭其中一项代表全部显存。','',
        '## 2. 实验设置与质量门槛','',
        f"单张V100 GPU{status['gpu']}，T2I 1M×200、独立query1000/10000、归一化cosine GT、k10；每方法三个独立进程fresh build。Ours为固定P0/8-bit/v6 q32 alias/histogram/no-context/top_c48。CAGRA为历史FP32/graph_degree32，两个batch搜索参数为(128,48,4)/(512,192,1)。目标Recall≥.95，各自实际Recall同时报告。",
        '查询显存预热后独立调用三次，含动态准备和最终输出；每个batch只上传本batch输入，GT和对照结果在CPU。独立无RMM计数进程测完整连续查询时间（预热2＋3×3），不替换历史split-sum曲线。构建内存包含输入、聚类/建图、量化/布局和工作区；IO/H2D/JIT在边界外。','',
        '## 3. 常驻索引与构建峰值','',
        '| 方法 | 索引结构字节折合MiB | Search-ready活跃分配MiB | 原程序含base活跃MiB | 构建峰值均值MiB | 三次最大MiB | 池预留最大MiB |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for b in builds:
        lines.append(f"| {b['method']} | {b['index_logical_or_storage_mib']:.2f} | {b['resident_active_mib']:.2f} | {b['program_with_base_active_mib']:.2f} | {b['build_peak_active_mean_mib']:.2f} | {b['build_peak_active_max_mib']:.2f} | {b['build_pool_reserved_max_mib']:.2f} |")
    lines+=['','Ours结构按唯一tensor storage去重，包含256维补齐及全部辅助张量；CAGRA结构列为数据/图的逻辑大小，真实分配以活跃计数为辅。Ours释放独立查询不需要的原始FP32向量；CAGRA输入被索引借用时必须保留owner，数据和图共同计入。Search-ready计数还可能包含框架长期工作区，不能直接全称为编码大小。','',
        '## 4. 查询峰值与质量','',
        '| 方法 | batch | Recall范围 | 达标 | 查询活跃峰值MiB | 额外动态峰值MiB | 池预留峰值MiB | 完整查询ms | QPS(k) | 时间组max/min |',
        '|---|---:|---:|---|---:|---:|---:|---:|---:|---:|']
    for v in rows:
        lines.append(f"| {v['method']} | {v['batch']} | {v['recall_min']:.5f}–{v['recall_max']:.5f} | {v['eligible']} | {v['query_peak_active_max_mib']:.2f} | {v['query_extra_peak_max_mib']:.2f} | {v['query_pool_reserved_max_mib']:.2f} | {v['query_seconds']*1000:.3f} | {v['qps']/1000:.1f} | {v['timing_spread']:.3f} |")
    lines+=['','查询峰值包括索引、当前batch输入、所有瞬时临时分配和输出；额外峰值以调用前活跃量为基线。预留池可能仍持有构建期间申请的空闲块，所以查询预留不能当查询必需显存。CAGRA重复搜索可能不完全确定，每次检查都用原向量验证输出距离；表中保留全部质量范围。','',
        '## 5. 结果解释与结论','']
    o,c=builds
    lines.append(f"- Search-ready活跃分配：Ours {o['resident_active_mib']:.2f} MiB，CAGRA {c['resident_active_mib']:.2f} MiB；Ours相对减少{(1-o['resident_active_mib']/c['resident_active_mib'])*100:.1f}%。这包含量化存储和索引结构差异。")
    for batch in [1000,10000]:
        x,y=[next(v for v in rows if v['method']==m and v['batch']==batch) for m in ['ours','cagra']]
        lines.append(f"- batch={batch}：分配器可见查询活跃峰值为{x['query_peak_active_max_mib']:.2f}/{y['query_peak_active_max_mib']:.2f} MiB（Ours/CAGRA），相对减少{(1-x['query_peak_active_max_mib']/y['query_peak_active_max_mib'])*100:.1f}%；两侧门槛均达标={x['eligible'] and y['eligible']}。若未达标，本行仅是空间观测，不作为等质量优势结论。")
    lines+=['- 相同Recall门槛不等于相同精确Recall，两个方法搜索参数也不同。本轮不证明压缩CAGRA配置、其他数据集或全召回区间的空间关系。',
        '- 构建峰值必须独立看：压缩后的常驻索引较小，并不保证训练/量化/排序时的瞬时空间也小。三次原始高水位保存在JSON/CSV。','',
        '## 6. 计数覆盖与限制','',
        'PyTorch统计其caching allocator，RMM统计安装资源的分配。CUDA context、库内部分配和绕过该资源的内存不保证被覆盖，因此图表标注allocator-visible。进程监控只给采样下界，不能替代精确短时峰值；各框架的预留策略不同，活跃与预留分列。',
        '当前GPU监控覆盖整个worker，采样过程峰值包含构建和查询，不能标成某一查询的物理峰值。未测OOM容量边界，也未修改生产代码自动释放原始向量。',
        'Ours复用formal_001已完成的四个worker；CAGRA首次在测量前因监控函数间接导入PyTorch失败，之后改用独立的同等GPU独占检查。旧runner源码快照及哈希、结果来源映射保留；该修复不改变构建、查询和显存计数。','',
        '## 7. 下一步','',
        'cuVS IVF-RaBitQ先补归一化cosine/GT接入和达到.95的配置；其大量cudaMallocAsync绕过RMM，需要异步CUDA池计数及覆盖审计。之后再确定正式搜索网格。SIFT/LAION扩展与更高Recall空间变化均待具体确认。','',
        '实现：baseline/similarity_join_analysis/memory/；原始worker结果、日志、GPU监控、CSV、MEMORY_COMPARISON.png与AUDIT.json在本目录。','']
    (folder/'REPORT.md').write_text('\n'.join(lines))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    vals=[[b['resident_active_mib'] for b in builds],
          [b['build_peak_active_max_mib'] for b in builds]]
    for ax,v,title in zip([axes[0],axes[2]],vals,['Search-ready resident','Fresh-build peak (max of 3)']):
        bars=ax.bar(['Ours','CAGRA'],v,color=['#0072B2','#D55E00']);ax.bar_label(bars,fmt='%.1f',padding=3)
        ax.set_ylim(0,max(v)*1.2);ax.set_title(title);ax.set_ylabel('Allocator-visible MiB')
    ax=axes[1]
    for i,m in enumerate(['ours','cagra']):
        v=[next(r for r in rows if r['method']==m and r['batch']==b)['query_peak_active_max_mib'] for b in [1000,10000]]
        bars=ax.bar([0+i*.35,1+i*.35],v,width=.35,label='Ours' if m=='ours' else 'CAGRA',color=['#0072B2','#D55E00'][i]);ax.bar_label(bars,fmt='%.1f',padding=3)
    ax.set_xticks([.175,1.175],['batch=1000','batch=10000']);ax.set_ylim(0,max(r['query_peak_active_max_mib'] for r in rows)*1.2)
    ax.set_title('Query peak (index + input + temporary)');ax.set_ylabel('Allocator-visible MiB');ax.legend()
    for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('T2I 1M — fixed measured configurations; see report for achieved recall')
    fig.savefig(folder/'MEMORY_COMPARISON.png',dpi=180);plt.close(fig)
    (folder/'AUDIT.json').write_text(json.dumps(dict(status='passed',runs=audits,rows=rows,builds=builds),indent=2)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':main()
