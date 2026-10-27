"""Audit and plot stored index bytes and allocator peaks for three datasets."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT=Path(__file__).resolve().parents[1]
T2I=ROOT/'V100/similarity_join_analysis/20261023_memory_v1/formal_002'
DATASETS=['SIFT','T2I','LAION']
MIB=2**20


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def inventory(d):
    out=dict(raw_vectors=0,codes=0,auxiliary=0,graph=0)
    if d['method']=='ours':
        for t in d['inventory']['tensors']:
            if t['unique']:out['codes' if t['name']=='codes' else 'auxiliary']+=t['storage_bytes']
        assert sum(out.values())==d['inventory']['unique_storage_bytes']
    else:
        for v in d['inventory']['views']:
            out['raw_vectors' if v['name']=='dataset' else 'graph']+=v['logical_bytes']
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True)
    a=p.parse_args();folder=a.results.resolve();assert json.loads((folder/'STATUS.json').read_text())['status']=='completed'
    source_hashes={};rows=[];audits=[];recalls={}
    for ds in DATASETS:
        for method in ['ours','cagra']:
            docs=[]
            for rep in range(3):
                path=(T2I/f'{method}_memory_{rep}.json') if ds=='T2I' else folder/f'{ds}_{method}_{rep}.json'
                d=json.loads(path.read_text());assert d['status']=='completed'
                source_hashes[str(path.relative_to(ROOT))]=sha(path)
                if ds!='T2I':
                    for name,h in d['source_sha256'].items():assert sha(ROOT/name)==h,name
                procpath=path.with_suffix('.gpu.jsonl');source_hashes[str(procpath.relative_to(ROOT))]=sha(procpath)
                samples=[]
                for line in procpath.read_text().splitlines():
                    obs=json.loads(line);assert obs['processes'].startswith('gpu_uuid,')
                    for record in obs['processes'].splitlines()[1:]:
                        f=[v.strip() for v in record.split(',')]
                        if f[0]==d['gpu_uuid']:
                            assert int(f[1])==obs['pid'],f'Competing process: {path} {record}'
                            samples.append(float(f[3].split()[0]))
                assert samples,'No process monitoring samples'
                audits.append(dict(source=str(path.relative_to(ROOT)),sampled_process_peak_lower_bound_mib=max(samples)))
                docs.append(d)
            parts=inventory(docs[0]);assert all(inventory(d)==parts for d in docs)
            row=dict(dataset=ds,method=method,**{k+'_bytes':v for k,v in parts.items()},
                total_storage_bytes=sum(parts.values()),
                static_context_bytes=docs[0]['inventory'].get('static_context_new_bytes',0),
                resident_active_mib=max(d['resident_search_ready']['active_bytes'] for d in docs)/MIB,
                build_peak_active_mib=max(d['fresh_build_memory']['peak_active_bytes'] for d in docs)/MIB,
                build_peak_reserved_mib=max(d['fresh_build_memory']['peak_reserved_bytes'] for d in docs)/MIB)
            recalls[f'{ds}/{method}']={}
            for batch in [1000,10000]:
                queries=[q for d in docs for q in d['queries'] if q['batch']==batch]
                values=[c['recall_at_10'] for q in queries for c in q['correctness_calls']]
                assert all(c['valid'] for q in queries for c in q['correctness_calls'])
                if method=='ours':assert all(c['exactly_equal_to_pre_release'] for q in queries for c in q['correctness_calls'])
                row[f'b{batch}_query_peak_active_mib']=max(c['peak_active_bytes'] for q in queries for c in q['memory_calls'])/MIB
                row[f'b{batch}_query_peak_reserved_mib']=max(c['peak_reserved_bytes'] for q in queries for c in q['memory_calls'])/MIB
                row[f'b{batch}_recall_min']=min(values);row[f'b{batch}_recall_max']=max(values)
                recalls[f'{ds}/{method}'][str(batch)]=[min(values),max(values)]
            row['all_calls_meet_095']=all(row[f'b{b}_recall_min']>=.95 for b in [1000,10000])
            rows.append(row)
    quality_ok=all(r['all_calls_meet_095'] for r in rows)
    def pair(ds):return [next(r for r in rows if r['dataset']==ds and r['method']==m) for m in ['ours','cagra']]
    with (folder/'MEMORY_THREE_DATASETS.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

    styles=[('raw_vectors_bytes','RAW vectors','#c6c6c6',''),('codes_bytes','Quantized codes','#149fe3','///'),
            ('auxiliary_bytes','Auxiliary index data','#92cbe5','..'),('graph_bytes','Graph structure','#74a12b','\\\\')]
    plt.rcParams.update({'font.size':11})
    fig,axes=plt.subplots(1,3,figsize=(13.5,5.4));fig.subplots_adjust(top=.72,bottom=.23,left=.065,right=.985,wspace=.3)
    fig.suptitle('Search-required index storage',y=.98,fontsize=18)
    subtitle='1M base vectors per dataset | measured Recall@10 ≥ 0.95' if quality_ok else '1M base vectors per dataset | fixed ~0.95 recall configurations; see report for ranges'
    fig.text(.5,.92,subtitle,ha='center',fontsize=11)
    fig.legend(handles=[Patch(facecolor=c,edgecolor='#333333',hatch=h,label=l) for _,l,c,h in styles],loc='upper center',bbox_to_anchor=(.5,.88),ncol=4,frameon=False)
    for ds,ax in zip(DATASETS,axes):
        rs=pair(ds);bottom=[0.,0.]
        for key,label,color,hatch in styles:
            heights=[r[key]/MIB for r in rs]
            ax.bar([0,1],heights,bottom=bottom,width=.5,color=color,hatch=hatch,edgecolor='#333333',linewidth=.8)
            bottom=[x+y for x,y in zip(bottom,heights)]
        for i,total in enumerate(bottom):ax.text(i,total+max(bottom)*.035,f'{total:.2f}',ha='center',fontweight='bold')
        ax.set_title(ds+' 1M');ax.set_ylabel('Index storage (MiB)');ax.set_xticks([0,1],['Ours','CAGRA']);ax.set_xlim(-.6,1.6)
        ax.set_ylim(0,max(bottom)*1.23);ax.grid(axis='y',linestyle=':',alpha=.5);ax.set_axisbelow(True)
        ax.text(.5,-.22,f'{(1-bottom[0]/bottom[1])*100:.1f}% less storage',transform=ax.transAxes,ha='center',fontsize=12)
    fig.text(.5,.07,'Includes fixed query metadata where enabled; excludes query/build workspace and allocator reserves.',ha='center',fontsize=9)
    fig.text(.5,.025,'T2I: archived Oct 23 measurements. SIFT / LAION: new Oct 27 measurements.',ha='center',fontsize=9,color='#555555')
    fig.savefig(folder/'INDEX_STORAGE_3DATASETS.png',dpi=200);plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
    metrics=[('build_peak_active_mib','Fresh-build peak'),('b1000_query_peak_active_mib','Query peak: batch=1000'),('b10000_query_peak_active_mib','Query peak: batch=10000')]
    for ax,(key,title) in zip(axes,metrics):
        for i,m in enumerate(['ours','cagra']):
            vals=[next(r for r in rows if r['dataset']==ds and r['method']==m)[key] for ds in DATASETS]
            bars=ax.bar([j+(i-.5)*.35 for j in range(3)],vals,width=.35,color=['#0072B2','#D55E00'][i],label=['Ours','CAGRA'][i])
            ax.bar_label(bars,fmt='%.0f',padding=3,fontsize=9)
        ax.set_xticks(range(3),DATASETS);ax.set_title(title);ax.set_ylabel('Allocator-visible MiB');ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
        ax.set_ylim(0,max(r[key] for r in rows)*1.2)
    axes[0].legend();fig.suptitle('Runtime memory peaks — max of 3 builds / 9 query calls',fontsize=15)
    fig.supxlabel('Fixed ~0.95 recall configurations; LAION CAGRA batch=10000: 0.94946–0.95018' if not quality_ok else 'All measured configurations meet Recall@10 ≥ 0.95',fontsize=9)
    fig.savefig(folder/'RUNTIME_MEMORY_3DATASETS.png',dpi=200);plt.close(fig)

    lines=['# 三数据集索引存储与运行时显存对比','',
        '## 实验目的与设置','',
        '按论文Storage Requirement口径比较支持查询长期保存的数据，同时单独比较完整构建、两个batch查询的活跃分配峰值。SIFT/LAION新增各方法3次独立构建、每构建每batch预热2次后测3次查询峰值；单V100串行，T2I复用10月23日数据。本轮没有新增QPS测量。完整参数见EXTENSION_PROTOCOL.md。','',
        '## 索引存储','',
        '| 数据集 | Ours (MiB) | CAGRA (MiB) | 减少 | Ours静态查询缓存 (MiB) |',
        '|---|---:|---:|---:|---:|']
    for ds in DATASETS:
        o,c=pair(ds);lines.append(f"| {ds} | {o['total_storage_bytes']/MIB:.2f} | {c['total_storage_bytes']/MIB:.2f} | {(1-o['total_storage_bytes']/c['total_storage_bytes'])*100:.1f}% | {o['static_context_bytes']/MIB:.2f} |")
    lines+=['','Ours包含编码、scales/norms、ID/簇分配、中心/旋转及启用的静态context。SIFT/LAION计入新增4024004字节缓存，对原assignments/ids的引用去重；LAION以支持两个batch的一份部署对象统计，大batch不使用但仍保留小batch需要的缓存。T2I未启用context。CAGRA包含原始FP32向量及图，借用输入时保留owner。','',
        '## 活跃峰值与内存池预留','',
        '| 数据集/方法 | 构建活跃峰值 MiB | 小batch查询活跃峰值 MiB | 大batch查询活跃峰值 MiB | 构建池预留峰值 MiB |',
        '|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['dataset']}/{r['method']} | {r['build_peak_active_mib']:.2f} | {r['b1000_query_peak_active_mib']:.2f} | {r['b10000_query_peak_active_mib']:.2f} | {r['build_peak_reserved_mib']:.2f} |")
    lines+=['','峰值取同时存活的最大分配，构建输入即使在统计前上传也计入；context准备计入构建。查询含当前batch输入、全部动态准备和最终输出；CPU GT及校验副本不占GPU。PyTorch/RMM只覆盖经过其资源的分配，进程采样是下界。活跃量与闲置预留分列，不能把索引存储直接当进程物理占用。','',
        '## 查询质量与检查','',
        '| 数据集/方法 | batch1000 Recall范围 | batch10000 Recall范围 | 每次都≥.95 |',
        '|---|---:|---:|---|']
    for r in rows:lines.append(f"| {r['dataset']}/{r['method']} | {r['b1000_recall_min']:.5f}–{r['b1000_recall_max']:.5f} | {r['b10000_recall_min']:.5f}–{r['b10000_recall_max']:.5f} | {r['all_calls_meet_095']} |")
    lines+=['','三次索引存储分项一致；Ours七张量P0指纹由worker核对，释放原始base后每次返回ID/分数一致；CAGRA各次返回距离用CPU原向量核验。监控未见被测GPU其他进程。',
        '质量判断：全部记录达到.95。' if quality_ok else '质量判断：存在低于.95的检查点，固定参数和原始结果保留；相应曲线/柱状图仅能按接近.95的配置解释，不宣称所有点达到同一门槛。','',
        '## 组会周报正文','',
        '质量口径：其余配置均达到Recall≥.95；LAION CAGRA大batch三次建图后的实测范围为94.946%–95.018%，本轮保留固定参数，将其标注为约95%召回配置。' if not quality_ok else '全部实测配置达到Recall≥.95。',
        '本阶段围绕查询速度之外的优势，已将索引存储及构建、查询显存分析扩展到SIFT、T2I和LAION三个百万规模数据集。索引存储图展示支持查询需要长期保存的数据，灰色为原始向量、蓝色为量化编码和辅助信息、绿色为图结构。',
        '在本次已测配置下，'+ '；'.join(f"{ds}上Ours/CAGRA索引存储分别为{pair(ds)[0]['total_storage_bytes']/MIB:.2f}/{pair(ds)[1]['total_storage_bytes']/MIB:.2f} MiB，减少{(1-pair(ds)[0]['total_storage_bytes']/pair(ds)[1]['total_storage_bytes'])*100:.1f}%" for ds in DATASETS)+'。空间收益主要来自量化编码和较小的索引结构。',
        '两个batch的查询活跃峰值也都低于CAGRA，三个数据集的降幅范围为'+f"{min((1-pair(ds)[0][f'b{b}_query_peak_active_mib']/pair(ds)[1][f'b{b}_query_peak_active_mib'])*100 for ds in DATASETS for b in [1000,10000]):.1f}%–{max((1-pair(ds)[0][f'b{b}_query_peak_active_mib']/pair(ds)[1][f'b{b}_query_peak_active_mib'])*100 for ds in DATASETS for b in [1000,10000]):.1f}%"+'。完整构建阶段Ours仍需要更大的中间工作空间，实测峰值约为CAGRA的'+f"{min(pair(ds)[0]['build_peak_active_mib']/pair(ds)[1]['build_peak_active_mib'] for ds in DATASETS):.2f}–{max(pair(ds)[0]['build_peak_active_mib']/pair(ds)[1]['build_peak_active_mib'] for ds in DATASETS):.2f}"+'倍。因此，本轮确认的优势是查询所需的长期存储和查询活跃峰值更低，构建空间仍有优化余地。',
        '峰值由PyTorch/RMM分配器统计；CUDA运行环境、库内部及绕过分配器的内存可能未覆盖。闲置内存池预留另外保存，不能把图上的活跃量直接当作nvidia-smi进程总占用。当前结论限定于已测FP32 CAGRA及相应质量配置。','']
    (folder/'REPORT.md').write_text('\n'.join(lines))
    (folder/'WEEKLY_REPORT.md').write_text('\n'.join(lines[lines.index('## 组会周报正文')+2:]))
    for name,h in source_hashes.items():assert sha(ROOT/name)==h
    (folder/'AUDIT.json').write_text(json.dumps(dict(status='passed',all_calls_meet_095=quality_ok,
        rows=rows,recall_ranges=recalls,monitor=audits,source_sha256=source_hashes,
        source_protocol='baseline/similarity_join_analysis/memory/EXTENSION_PROTOCOL.md'),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(status='passed',all_calls_meet_095=quality_ok,rows=rows),ensure_ascii=False))


if __name__=='__main__':main()
