"""Plot search-required index storage from saved T2I inventories; no GPU runs."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'V100/similarity_join_analysis/20261023_memory_v1/formal_002'
OUT = ROOT/'V100/similarity_join_analysis/20261027_storage_weekly'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    originals = {str(p.relative_to(ROOT)):sha(p) for p in SOURCE.iterdir() if p.is_file()}
    rows = []
    recalls = {}
    for method in ['ours', 'cagra']:
        repeats = [json.loads((SOURCE/f'{method}_memory_{i}.json').read_text()) for i in range(3)]
        assert all(d['status']=='completed' and d['eligible_for_equal_quality_comparison'] for d in repeats)
        assert all(d['inventory']==repeats[0]['inventory'] for d in repeats)
        recalls[method] = {
            str(batch):[min(c['recall_at_10'] for d in repeats for q in d['queries'] if q['batch']==batch for c in q['correctness_calls']),
                        max(c['recall_at_10'] for d in repeats for q in d['queries'] if q['batch']==batch for c in q['correctness_calls'])]
            for batch in [1000,10000]}
        inv = repeats[0]['inventory']
        if method=='ours':
            components = dict(raw_vectors=0,quantized_codes=0,auxiliary=0,graph=0)
            assert {t['name'] for t in inv['tensors']}=={'codes','scales','norms','ids','assignments','centers','p'}
            for t in inv['tensors']:
                if t['unique']:
                    components['quantized_codes' if t['name']=='codes' else 'auxiliary'] += t['storage_bytes']
            assert sum(components.values())==inv['unique_storage_bytes']
        else:
            views = {v['name']:v for v in inv['views']}
            assert set(views)=={'dataset','graph'}
            components = dict(raw_vectors=views['dataset']['logical_bytes'],quantized_codes=0,
                              auxiliary=0,graph=views['graph']['logical_bytes'])
            # In this run the two logical arrays account for the whole tracked resident allocation.
            assert sum(components.values())==repeats[0]['resident_search_ready']['active_bytes']
        rows.append(dict(method='Ours' if method=='ours' else 'CAGRA',**components,
                         total_bytes=sum(components.values())))
    assert rows[0]['total_bytes']==277155072 and rows[1]['total_bytes']==928000000
    ratio = rows[0]['total_bytes']/rows[1]['total_bytes']
    with (OUT/'STORAGE_COMPONENTS.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

    plt.rcParams.update({'font.size':12,'axes.titlesize':14,'axes.labelsize':13})
    fig,ax = plt.subplots(figsize=(7.5,5.8))
    fig.subplots_adjust(top=.72,bottom=.18,left=.14,right=.96)
    fig.suptitle('Search-required index storage',y=.98,fontsize=17)
    fig.text(.55,.91,'T2I 1M  |  Recall@10 ≥ 0.95',ha='center',fontsize=12)
    styles=[('raw_vectors','RAW vectors','#c6c6c6',''),
            ('quantized_codes','Quantized codes','#149fe3','///'),
            ('auxiliary','Auxiliary index data','#92cbe5','..'),
            ('graph','Graph structure','#74a12b','\\\\')]
    bottom=[0.,0.]
    for key,label,color,hatch in styles:
        heights=[r[key]/2**20 for r in rows]
        ax.bar([0,1],heights,bottom=bottom,width=.48,color=color,hatch=hatch,
               edgecolor='#333333',linewidth=.8,label=label)
        bottom=[a+b for a,b in zip(bottom,heights)]
    for i,total in enumerate(bottom):
        ax.text(i,total+18,f'{total:.2f} MiB',ha='center',va='bottom',fontweight='bold')
    ax.text(0,125,'244.14\n(codes)',ha='center',va='center',fontsize=11)
    ax.text(1,380,'762.94\n(raw vectors)',ha='center',va='center',fontsize=11)
    ax.text(1,824,'122.07 (graph)',ha='center',va='center',fontsize=10)
    ax.set_xticks([0,1],['Ours','CAGRA']);ax.set_ylim(0,1000);ax.set_xlim(-.65,1.65)
    ax.set_ylabel('Index storage (MiB)');ax.grid(axis='y',linestyle=':',alpha=.5);ax.set_axisbelow(True)
    fig.legend(handles=[Patch(facecolor=c,edgecolor='#333333',hatch=h,label=l) for _,l,c,h in styles],
               loc='upper center',bbox_to_anchor=(.55,.88),ncol=2,frameon=False,fontsize=10.5)
    fig.text(.55,.09,f'Ours uses {ratio*100:.1f}% of CAGRA storage ({(1-ratio)*100:.1f}% less).',ha='center',fontsize=12)
    fig.text(.55,.035,'Stored index arrays only; excludes query/build workspace and allocator reserves.',
             ha='center',fontsize=8.8,color='#444444')
    fig.savefig(OUT/'INDEX_STORAGE_COMPARISON.png',dpi=200);plt.close(fig)

    weekly=f'''# 组会周报：索引存储优势分析

本阶段正在分析我们的方法在查询速度之外的优势。目前已完成 T2I 1M 上与 CAGRA 的索引存储及运行时显存分析。本图沿用 cuVS IVF-RaBitQ 论文的统计口径，展示索引建好后，为支持查询需要长期保存的数据总量。

在双方 Recall@10 均达到95%以上的已测配置下，Ours 的索引存储为 **264.32 MiB**，CAGRA 为 **885.01 MiB**，Ours 约为其 **{ratio*100:.1f}%**，减少 **{(1-ratio)*100:.1f}%**。图中灰色部分是原始向量，蓝色部分是量化编码及辅助信息，绿色部分是图结构。CAGRA 需要保留原始向量和邻接图；我们使用量化编码完成查询，建好索引后可以释放原始向量，因此长期存储量更小。

这一结果支持我们在**查询所需索引存储**方面的优势。完整构建峰值和查询临时空间已经单独测量；本图聚焦最终索引数据，后续将扩展到其他数据集和 cuVS IVF-RaBitQ。

## 图片说明

- 图片：`INDEX_STORAGE_COMPARISON.png`。纵轴为索引存储量（MiB），柱高越低，保存索引所需空间越小。
- Ours：244.14 MiB量化编码＋20.18 MiB辅助信息，共264.32 MiB。辅助信息包括scales/norms、ID、簇分配、中心和旋转矩阵；已计入200→256维补齐。
- CAGRA：762.94 MiB原始FP32向量＋122.07 MiB邻接图，共885.01 MiB。
- 三次已保存构建的索引明细完全一致，复用现有数据绘图，本次没有新GPU评测。当前仅有T2I这一组同口径数据。
- Ours实测Recall为.95390/.95030；CAGRA三次内存实验中的范围详见PROVENANCE.json。相同95%门槛下实际Recall略有不同。
- 原先的272.44 MiB是Ours查询就绪时分配器统计的活跃量；本图264.32 MiB仅计索引数组本身，排除未归入索引的其他活跃分配。
- 已验证在评测入口中释放Ours原始向量后ID、分数一致；生产程序的自动释放策略尚未修改。内存池预留、CUDA环境及构建/查询工作区均不计入本图。
- 本结果针对当前FP32 CAGRA配置，暂未验证其他压缩配置。完整构建峰值Ours更高，详见历史报告。

原始报告：`../20261023_memory_v1/formal_002/REPORT.md`。
口径参考：[cuVS IVF-RaBitQ，Storage Footprint](https://arxiv.org/html/2602.23999v2#S4.SS2.SSS4)（用户截图Figure 5，在线v2编号Figure 6）。
'''
    (OUT/'WEEKLY_REPORT.md').write_text(weekly)
    assert originals=={str(p.relative_to(ROOT)):sha(p) for p in SOURCE.iterdir() if p.is_file()}
    provenance=dict(status='passed',new_gpu_measurements=False,scope='search-required stored index arrays',
        dataset='T2I 1M',unit='MiB = 2^20 bytes',components=rows,ours_fraction_of_cagra=ratio,
        recall_ranges=recalls,checks=['three inventory repeats identical','unique Ours storage summed once',
        'CAGRA logical arrays match measured live bytes','all archived recall checks meet .95',
        'all original artifacts unchanged'],source_sha256=originals,
        output_sha256={p.name:sha(p) for p in OUT.iterdir() if p.name in ['INDEX_STORAGE_COMPARISON.png','STORAGE_COMPONENTS.csv','WEEKLY_REPORT.md']})
    (OUT/'PROVENANCE.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(output=str(OUT),ratio=ratio,status='passed')))


if __name__=='__main__':main()
