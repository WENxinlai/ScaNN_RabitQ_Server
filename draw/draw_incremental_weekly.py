"""Overlay latest Ours and historical NeMo measurements for the group meeting."""
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'V100/semantic_dedup_incremental'
OURS = RESULTS/'20261024_sift_full10k_v1'
NEMO = RESULTS/'20261022_formal_v1'
OUT = RESULTS/'20261027_weekly_v1'
TAUS = {'LAION':.35, 'T2I':.55, 'SIFT':.95}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_points():
    points = []
    for method, source in [('Ours', OURS), ('NeMo Curator', NEMO)]:
        for row in csv.DictReader((source/'CONFIGURATIONS.csv').open()):
            if method != 'Ours' and row['method'] != 'nemo':
                continue
            ours = method == 'Ours'
            r = dict(dataset=row['dataset'], method=method, batch=int(row['batch']),
                parameter_name='top_c' if ours else 'n_clusters',
                parameter=int(row['top_c' if ours else 'knob']), tau=float(row['tau']),
                median_s=float(row['median_s']), q1_s=float(row['q1_s']), q3_s=float(row['q3_s']),
                qps=float(row['qps']), recall=float(row['recall' if ours else 'recall_median']),
                recall_min=float(row['recall_min']),
                recall_max=float(row['recall' if ours else 'recall_max']),
                precision_min=float(row['precision_min']) if row['precision_min'] else None,
                precision_gate_pass=row['precision_gate_pass']=='True',
                protocol='raw Q; independent Q-to-S' if ours else 'historical; within-Q deduplicated Q',
                source_csv=str(source/'CONFIGURATIONS.csv'))
            assert r['tau'] == TAUS[r['dataset']]
            assert 0 < r['q1_s'] <= r['median_s'] <= r['q3_s']
            assert math.isclose(r['qps'], r['batch']/r['median_s'], rel_tol=1e-12)
            assert 0 <= r['recall_min'] <= r['recall'] <= r['recall_max'] <= 1
            points.append(r)
    assert sum(r['method']=='Ours' for r in points) == 63
    assert sum(r['method']=='NeMo Curator' for r in points) == 35
    return points


def plot(points):
    plt.rcParams.update({'font.size':11, 'axes.titlesize':12, 'axes.labelsize':11})
    fig, axes = plt.subplots(3, 3, figsize=(15, 11.4))
    blue, orange = '#0072B2', '#D55E00'
    # The same batch column shares limits, including panels without historical data.
    bounds = {}
    for batch in [100,1000,10000]:
        p = [r for r in points if r['batch']==batch]
        bounds[batch] = (10**math.floor(math.log10(min(batch/r['q3_s'] for r in p))),
                         10**math.ceil(math.log10(max(batch/r['q1_s'] for r in p))))
    plotted = 0
    for i,dataset in enumerate(TAUS):
        for j,batch in enumerate([100,1000,10000]):
            ax = axes[i,j]
            pp = [r for r in points if r['dataset']==dataset and r['batch']==batch]
            for method,color in [('Ours',blue),('NeMo Curator',orange)]:
                for valid in [True,False]:
                    p = sorted([r for r in pp if r['method']==method and r['precision_gate_pass']==valid],
                               key=lambda r:(r['recall'],r['parameter']))
                    if not p:
                        continue
                    x = np.array([r['recall'] for r in p]); y = np.array([r['qps'] for r in p])
                    low = np.array([batch/r['q3_s'] for r in p])
                    high = np.array([batch/r['q1_s'] for r in p])
                    ax.errorbar(x, y, yerr=[y-low,high-y],
                        xerr=[x-np.array([r['recall_min'] for r in p]),np.array([r['recall_max'] for r in p])-x],
                        color=color, marker=('o' if method=='Ours' else 'D') if valid else 'x',
                        linestyle=('-' if method=='Ours' else '--') if valid else 'none',
                        markersize=4.5, linewidth=1.6, capsize=2.5, elinewidth=1)
                    plotted += len(p)
            if not any(r['method']=='NeMo Curator' for r in pp):
                reason = 'Old Q pool insufficient after deduplication' if dataset=='LAION' else 'Not measured in the original workload'
                ax.text(.5,.34, 'NeMo: no 10K measurement\n'+reason,
                    transform=ax.transAxes, ha='center', va='center', fontsize=9, color='#666666',
                    bbox=dict(facecolor='white',edgecolor='none',alpha=.9))
            ax.set_title(f'{dataset} | Q={batch:,} | '+r'$\tau$'+f'={TAUS[dataset]:g}')
            ax.set_xlabel('Duplicate recall'); ax.set_ylabel('QPS')
            ax.set_xlim(-.035,1.035); ax.set_xticks(np.arange(0,1.01,.2))
            ax.set_yscale('log',base=10); ax.set_ylim(*bounds[batch])
            ax.yaxis.set_major_locator(LogLocator(base=10,subs=(1.,),numticks=12))
            ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(labelsize=10)
            ax.grid(which='major',alpha=.16)
    assert plotted == len(points) == 98
    fig.suptitle('Incremental deduplication: latest Ours + historical NeMo', y=.985, fontsize=16)
    fig.text(.5,.952,'Fixed S=1M | V100 GPU 0 | host FP32 Q to host deletion flags | 5 timed trials per configuration',
             ha='center',fontsize=10)
    handles = [Line2D([],[],color=blue,marker='o',label='Ours'),
               Line2D([],[],color=orange,marker='D',linestyle='--',label='NeMo Curator (historical)'),
               Line2D([],[],color=orange,marker='x',linestyle='none',label='NeMo: precision gate unmet / N/A')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.939),ncol=3,frameon=False,fontsize=10)
    fig.text(.5,.052,'Different Q protocols: Ours retains within-Q duplicates; historical NeMo uses within-Q deduplicated Q.',ha='center',fontsize=10)
    fig.text(.5,.032,'Exploratory overlay; query IDs/distributions differ. No matched-workload speedup is claimed. Precision gate: 99.9%; bars: IQR.',ha='center',fontsize=9.5)
    fig.text(.5,.012,'SIFT Ours Q=10K uses all original queries, including 2K prior calibration rows; fixed threshold. Initial index preparation is separate.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.075,1,.905],h_pad=1.2,w_pad=1.8)
    fig.savefig(OUT/'QPS_RECALL.png',dpi=200)
    plt.close(fig)
    return plotted


def write_report(points):
    # Select measured fastest 95%-recall points using the existing per-trial gate.
    selected = []
    for dataset in TAUS:
        p = [r for r in points if r['method']=='Ours' and r['dataset']==dataset and
             r['batch']==10000 and r['precision_gate_pass'] and r['recall_min']>=.95]
        selected.append(min(p,key=lambda r:r['median_s']))
    rows = '\n'.join(f"| {r['dataset']} | {r['recall']:.2%} | {r['median_s']*1000:.2f} ms | {r['qps']/10000:.2f} 万 |" for r in selected)
    text = f'''# 组会周报：GPU 增量语义去重初步探索

![最新 Ours 与历史 NeMo 曲线](QPS_RECALL.png)

1. **完成基于固定历史库的增量查重评测。** 历史库 S=100万，每条新增 Q 独立检查 S 中是否存在 cosine≥τ 的样本。完成三个数据集、batch=100/1000/10000 的 Ours 测试；LAION/T2I/SIFT 的 τ 固定为0.35/0.55/0.95。

2. **Ours 复用历史索引，在高召回下维持较高吞吐。** 一次建立 S 的索引，每批查询多个簇，再用原始向量精确复算。下表为 batch=10000、召回≥95% 时最快实测配置，删除精确率均为100%。

| 数据集 | 实际去重召回率 | 每批耗时 | QPS |
|---|---:|---:|---:|
{rows}

3. **当前 NeMo 官方流程与小批增量场景匹配度较低。** 每批将 S∪Q 重新聚类、排序并完成簇内比较，重复处理百万历史数据，也包含 S–S 比较；旧轮每批耗时约65–395秒。每条 Q 只检查所属簇，其他簇中的达标历史样本会被漏掉。Ours 可复用 S 的索引，并通过增加搜索簇数提高召回。

4. **LAION 暴露出明显的图片／文本分簇问题。** 历史 S 为图片向量，Q 为文本向量。K=1000 的官方联合聚类诊断中，10000条 Q 全部进入无历史图片的簇，5549条应删 Q 的单簇覆盖率为0%。保持数据、K和阈值不变的成对实验中，余弦球面 K-means 仅覆盖2/5549条（0.036%）；仅改变聚类距离改善有限。

**结论：** 当前官方整库流程在该增量场景中同时受到重复全量处理和单簇漏检限制；结果支持继续采用“固定历史索引＋多簇查询＋精确复算”的路线。

**图注与边界：** 合图展示最新 Ours（原始 Q）与最初 NeMo（先批内去重的 Q）的既有实测结果；两轮 Q 的 ID／分布不同，用于探索性汇报，不据此报告严格同口径加速倍数。NeMo 的 LAION、SIFT batch=10000 缺少实测点，已在图中标注。横轴为去重删除决策召回率，纵轴为 Q／完整每批耗时，以10的幂次显示；初始建索引费用单列。单簇诊断与球面对照用于解释漏检，未当作端到端 NeMo 重测。结论限定于已测版本、调用流程及工作负载。
'''
    (OUT/'WEEKLY_REPORT.md').write_text(text)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    sources = [p/name for p in [OURS,NEMO] for name in ['CONFIGURATIONS.csv','QPS_RECALL.png']]
    sources += [RESULTS/'20261024_cluster_coverage_v1/LAION/RESULTS.json',
                RESULTS/'20261027_spherical_control_v1/RESULTS.json']
    before = {str(p):sha(p) for p in sources}
    points = read_points()
    with (OUT/'PLOT_POINTS.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(points[0]),lineterminator='\n')
        w.writeheader();w.writerows(points)
    n = plot(points)
    write_report(points)
    assert before == {str(p):sha(p) for p in sources}
    audit = dict(status='passed',plot_type='cross-protocol historical overlay',
        ours_configurations=63,nemo_configurations=35,plotted_configurations=n,
        original_files_unchanged=True,source_sha256=before,plot_source_sha256=sha(Path(__file__)),
        checks=['QPS equals actual Q / median complete batch time','IQR and recall ranges valid',
                'All 98 measured configurations retained','Missing NeMo panels explicitly annotated',
                'Both protocols identified on the figure; no speedup extrapolation',
                'Log10 y axes with powers-of-ten labels; PNG only'],
        output_sha256={name:sha(OUT/name) for name in ['QPS_RECALL.png','PLOT_POINTS.csv','WEEKLY_REPORT.md']})
    (OUT/'PROVENANCE.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False)+'\n')
    print('Saved',OUT,'with',n,'configurations; input files unchanged')


if __name__ == '__main__':
    main()
