"""Redraw archived partition-quality measurements without rerunning benchmarks."""
import csv
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from baseline.stpq.plot_style import line_kwargs, PURPLE, ORANGE

SRC = ROOT / 'V100/partition_opt/e2e'
OUT = SRC / 'presentation'

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    OUT.mkdir(exist_ok=True)
    old = SRC / 'RECALL_SCAN_ALL_BATCHES.png'
    old_hash = digest(old)
    with (SRC / 'ALL_POINTS.csv').open() as f:
        raw = list(csv.DictReader(f))
    methods = ['spherical', 'ordinary', 'balanced', 'emeans', 'full_scann']
    cg = ['w15_r3_f0.25_cg3', 'w15_r3_f0.25_cg5']
    selected = []
    sources = {str(p.relative_to(ROOT)):digest(p) for p in [SRC/'ALL_POINTS.csv', old]}
    fig, axes = plt.subplots(3, 2, figsize=(14, 13))
    handles = {}
    for row, ds in enumerate(('SIFT', 'LAION', 'GIST')):
        for col, batch in enumerate((1000, 10000)):
            ax = axes[row, col]
            if ds == 'GIST' and batch == 10000:
                ax.axis('off')
                ax.text(.5, .5, 'GIST has 1,000 independent queries.\n\nAt the same recall, fewer scanned vectors\nindicate lower candidate-access cost.', ha='center', va='center', fontsize=12)
                continue
            for m in methods + (cg if ds == 'GIST' else []):
                points = sorted([r for r in raw if r['dataset']==ds and r['method']==m and int(r['batch'])==batch], key=lambda r:int(r['top_c']))
                assert [int(r['top_c']) for r in points] == [32,48,64,96]
                result_path = SRC / ds / m / 'RESULT.json'
                z = json.loads(result_path.read_text())
                sources[str(result_path.relative_to(ROOT))] = digest(result_path)
                for p in points:
                    reference = next(r for r in z['points'] if r['batch']==batch and r['top_c']==int(p['top_c']))
                    for k in ('recall_at10','candidate_coverage_at10','mean_scanned_vectors'):
                        assert float(p[k]) == reference[k], (ds,m,k)
                if m in cg:
                    solver = 'CG3' if m.endswith('cg3') else 'CG5'
                    kw = dict(label=f'ScaNN {solver} (15 warm + 3 refine, frac=0.25)', color=PURPLE if solver=='CG3' else ORANGE,
                              marker='X' if solver=='CG3' else 'v', linestyle='--' if solver=='CG3' else ':', linewidth=1.6, markersize=5, markerfacecolor='white')
                else:
                    kw = line_kwargs(m, context='partition')
                    if m == 'spherical': kw['linewidth'] = 2.3
                    if m == 'full_scann': kw['linestyle'] = '--'
                line, = ax.plot([float(p['recall_at10']) for p in points], [float(p['mean_scanned_vectors']) for p in points], **kw)
                handles.setdefault(kw['label'], line)
                selected.extend(dict(p, display_name=kw['label']) for p in points)
            title = f'{ds} '+('990,448' if ds=='LAION' else '1M')+f', queries={batch:,}'
            ax.set_title(title)
            ax.set_xlabel('recall@10')
            ax.set_ylabel('Mean scanned vectors / query')
            ax.tick_params(axis='x', labelbottom=True)
            ax.grid(alpha=.22)
    fig.suptitle('Partition quality: recall versus candidate-access cost', y=.995, fontsize=16)
    fig.legend(handles.values(), handles.keys(), loc='upper center', bbox_to_anchor=(.5,.97), ncol=2, fontsize=10, frameon=False)
    fig.text(.5,.012,'Shared FP16 scanner; top_c = 32 / 48 / 64 / 96. Archived configurations; measured points joined without smoothing.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.035,1,.85), h_pad=2.0)
    fig.savefig(OUT/'RECALL_SCAN_ALL_BATCHES.png', dpi=160)
    plt.close(fig)
    with (OUT/'RECALL_SCAN_POINTS.csv').open('w') as f:
        w=csv.DictWriter(f,list(selected[0]),lineterminator="\n");w.writeheader();w.writerows(selected)
    assert len(selected)==108
    assert all('_r0_' not in r['method'] for r in selected)
    assert digest(old)==old_hash
    (OUT/'RECALL_SCAN_SOURCES.json').write_text(json.dumps(dict(sources=sources, plotted_points=len(selected), checked_against_result_json=True, historical_png_preserved=True), indent=2)+'\n')
    (OUT/'README.md').write_text('''# 分区质量图：展示版

- 新图：`RECALL_SCAN_ALL_BATCHES.png`；旧图保留在上一级同名路径。
- 复现：在项目根目录执行 `python draw/draw_partition_quality_presentation.py`。仅CPU绘图，无新训练或查询测量。
- 来源：上一级 `ALL_POINTS.csv`，逐点核对 `<dataset>/<method>/RESULT.json`；来源SHA256及验证见 `RECALL_SCAN_SOURCES.json`。108个绘图点另存 `RECALL_SCAN_POINTS.csv`。
- 删除 SIFT/LAION 的 Warm only 和 Warm only (repeat)；保留原图其余曲线及全部真实测点，不平滑、不外推。

## 口径与阅读方法

横轴为同一套无量化全维FP16扫描器的最终 Recall@10，纵轴为每条query平均扫描向量数。统一FP32内积选簇、精确cosine GT、K=2000；各曲线四点对应 top_c=32/48/64/96。SIFT/GIST底库1M；LAION底库990448，使用严格分离的同模态image query。质量采用每配置第3次构建产出的分区。

相同Recall下，扫描量越低，表明该分区与选簇规则组合所需访问的候选更少。该图可说明分区检索质量与访问成本的权衡；实际QPS还受kernel效率及任务分布影响。横轴是最终FP16 Recall，候选覆盖率单列保存在CSV，二者不混称。

## 名称与版本

- Spherical K-Means (Ours, up to 100 iterations)：我们自有受控GPU球面实现，全量训练、最多100轮；属于历史配置，区别于阶段2A默认20轮 spherical_f1，不能直接配当前20轮耗时声称同一运行的质量与速度。
- Ordinary K-Means (GPU)：自有受控普通GPU KMeans。
- Full GPU-ScaNN (Cholesky)：完整各向异性迭代、Cholesky中心更新。
- cuVS Balanced / Hierarchical、E-means (GPU)：对应原生实现。
- GIST的ScaNN CG3/CG5：frac=0.25、15轮球面热启动＋最多3轮各向异性精修，对应原图选择配置；不标作当前默认Ours。

当前阶段2A各方法（包含Faiss GPU及20轮自有球面）的质量数据另见 `V100/e2e_final/presentation/PARTITION_QUALITY.csv`。本图仅重绘历史实验，不拼接不同版本。此次不需重测；若需要更密集的相同Recall比较，需另行补充搜索预算，四点间连线只辅助阅读。
''')
    print(OUT/'RECALL_SCAN_ALL_BATCHES.png')
    print('Validated 108 plotted points against RESULT.json; historical figure unchanged.')

if __name__ == '__main__':
    main()
