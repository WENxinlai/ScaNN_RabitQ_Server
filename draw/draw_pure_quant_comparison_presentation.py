"""CPU-only redraw: three metric figures across datasets, from frozen trial CSV."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'V100/stpq/pure_quant_comparison'
OUT=SOURCE/'presentation'
DATASETS=['LAION','COHERE','GIST']
TITLES=['LAION 990K · 512D','Cohere 1M · 768D','GIST 1M · 960D']
METHODS=['ours','rabitq_individual','rabitq_fast','pq']
NAMES=['Ours (STPQ)','cuVS RaBitQ (individual)','cuVS RaBitQ (fast)','Residual PQ']
LABELS=['Ours\n(STPQ)','cuVS RaBitQ\n(individual)','cuVS RaBitQ\n(fast)','Residual PQ']
COLORS=['#0072B2','#C95115','#F1A16B','#009E73']
FIGURES=[
    ('QUANTIZATION_TIME.png','Quantization preparation time',
     [('total_s','Total preparation (s)',1.),('encode_s','Encoding (s)',1.)],True),
    ('QUANTIZATION_MEMORY.png','Quantization memory footprint',
     [('resident_mib','Resident index storage (MiB)',1.),('nvml_peak_mib','Sampled process peak (MiB)',1.)],False),
    ('QUANTIZATION_ERROR.png','Inner-product estimation error',
     [('random_rmse',r'Random-pair RMSE ($\times 10^{-5}$)',1e5),
      ('neighbor_rmse',r'Neighbor-pair RMSE ($\times 10^{-5}$)',1e5)],True),
]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def write_json(path,obj):path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')


def main():
    OUT.mkdir(exist_ok=True)
    historical=json.loads((SOURCE/'ARTIFACT_HASHES.json').read_text())
    for rel,h in historical.items():assert sha(SOURCE/rel)==h,rel
    raw=read(SOURCE/'TRIALS.csv');summary=read(SOURCE/'SUMMARY.csv')
    references={(r['dataset'],r['method_key']):r for r in summary}
    aggregates={};plotted=[];clipped=[]
    metrics=[metric for _,_,panels,_ in FIGURES for metric,_,_ in panels]
    for ds in DATASETS:
        for method,name in zip(METHODS,NAMES):
            group=[r for r in raw if r['dataset']==ds and r['method_key']==method]
            assert len(group)==3 and {int(float(r['trial'])) for r in group}=={0,1,2}
            assert all(r['method']==name for r in group)
            for metric in metrics:
                values=[float(r[metric]) for r in group]
                mean=statistics.mean(values);sd=statistics.stdev(values)
                ref=references[ds,method]
                assert math.isclose(mean,float(ref[metric+'_mean']),rel_tol=1e-12,abs_tol=1e-15)
                assert math.isclose(sd,float(ref[metric+'_sd']),rel_tol=1e-12,abs_tol=1e-15)
                aggregates[ds,method,metric]=(mean,sd)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.titlesize':16,
                        'axes.labelsize':13,'axes.spines.top':False,'axes.spines.right':False,
                        'xtick.labelsize':11,'ytick.labelsize':11})
    for filename,title,panels,log in FIGURES:
        fig,axes=plt.subplots(2,3,figsize=(20,9.4),sharey='row')
        for row,(metric,ylabel,scale) in enumerate(panels):
            all_values=[aggregates[ds,m,metric][0]*scale for ds in DATASETS for m in METHODS]
            upper=max((aggregates[ds,m,metric][0]+aggregates[ds,m,metric][1])*scale for ds in DATASETS for m in METHODS)
            floor=min(all_values)*.40 if log else 0.
            ceiling=upper*3.2 if log else upper*1.23
            for col,ds in enumerate(DATASETS):
                ax=axes[row,col]
                vals=np.array([aggregates[ds,m,metric][0]*scale for m in METHODS])
                sd=np.array([aggregates[ds,m,metric][1]*scale for m in METHODS])
                low=np.minimum(sd,vals-floor) if log else sd
                bars=ax.bar(np.arange(4),vals,width=.62,color=COLORS,edgecolor='#333333',linewidth=.9,
                            yerr=np.array([low,sd]),capsize=4,error_kw={'elinewidth':1.2,'capthick':1.2},zorder=3)
                if log:ax.set_yscale('log')
                ax.set_ylim(floor,ceiling);ax.set_xticks(np.arange(4),LABELS)
                ax.tick_params(axis='x',length=0,pad=9);ax.set_axisbelow(True)
                ax.grid(axis='y',which='major',color='#D9DEE3',linewidth=.7)
                if row==0:ax.set_title(TITLES[col],pad=15,fontweight='semibold')
                if col==0:ax.set_ylabel(ylabel+('\n(log scale)' if log else ''),labelpad=12)
                for bar,method,name,v,s in zip(bars,METHODS,NAMES,vals,sd):
                    label=f'{v:.2f}'
                    ax.annotate(label,(bar.get_x()+bar.get_width()/2,v+s),xytext=(0,7),
                                textcoords='offset points',ha='center',va='bottom',fontsize=11)
                    raw_mean,raw_sd=aggregates[ds,method,metric]
                    plotted.append(dict(figure=filename,dataset=ds,method=name,metric=metric,
                                        mean=raw_mean,sample_sd=raw_sd,repeats=3,display_scale=scale,
                                        display_mean=v,display_label=label,color=COLORS[METHODS.index(method)]))
                    if log and v-s<floor:
                        clipped.append(dict(figure=filename,dataset=ds,method=name,metric=metric,
                                            original_lower=v-s,display_floor=floor))
        fig.suptitle(title,fontsize=23,fontweight='semibold',y=.97)
        common='Fixed identical cuVS partition · Mean ± sample SD of 3 fresh builds · Lower is better'
        if 'MEMORY' in filename:
            note='NVML process peak includes input, CUDA context and pools; sampled at requested 10 ms, not an instantaneous maximum.'
        elif 'ERROR' in filename:
            note='Native fast: all anomalous repeats retained. Lower error bars crossing zero are clipped at the positive axis floor.'
        else:
            note='Partitioning excluded. Total includes training, transforms, encoding and layout; encoding excludes training and layout.'
        fig.text(.5,.061,common,ha='center',fontsize=11,color='#39424C')
        fig.text(.5,.032,note,ha='center',fontsize=10.5,color='#39424C')
        fig.subplots_adjust(left=.075,right=.985,top=.87,bottom=.17,wspace=.13,hspace=.47)
        fig.savefig(OUT/filename,dpi=180,facecolor='white');plt.close(fig)
    with (OUT/'PLOTTED_VALUES.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(plotted[0]),lineterminator='\n');w.writeheader();w.writerows(plotted)
    for rel,h in historical.items():assert sha(SOURCE/rel)==h,rel
    assert len(plotted)==72 and all(r['method']!='Full FP16' for r in plotted)
    write_json(OUT/'VALIDATION.json',dict(status='pass',bar_values=72,formal_trials_used=36,
        raw_aggregation_matches_frozen_summary=True,historical_artifacts_unchanged=len(historical),
        full_fp16_excluded=True,annotation_decimal_places=2,rmse_display_scale=1e5,
        clipped_log_errorbars=clipped,measurement_runs_started=0))
    write_json(OUT/'SOURCES.json',dict(inputs={str(p.relative_to(ROOT)):sha(p) for p in
        [SOURCE/'TRIALS.csv',SOURCE/'SUMMARY.csv',SOURCE/'ARTIFACT_HASHES.json']},
        script=str(Path(__file__).relative_to(ROOT)),script_sha=sha(__file__),
        colors=dict(zip(NAMES,COLORS)),output_sha={name:sha(OUT/name) for name,_,_,_ in FIGURES}))
    (OUT/'README.md').write_text('''# 纯量化结果展示版（2026-12-09）

仅从冻结原始 TRIALS.csv 聚合重绘，不启动新实验、不修改测量数据或旧四联图。每张图三列为 LAION / Cohere / GIST，横轴直接显示方法名称。Full FP16 从本版主图移除，原始参考数据仍保留在上级目录。

| 图片 | 上排 | 下排 | 结论 |
|---|---|---|---|
| [QUANTIZATION_TIME.png](QUANTIZATION_TIME.png) | 总量化准备时间 | 编码时间 | STPQ 总准备为 0.13 / 0.26 / 0.36 秒，相对 cuVS RaBitQ individual 加速 2.67 / 2.46 / 1.91×；本实现的 Residual PQ 准备最慢。 |
| [QUANTIZATION_MEMORY.png](QUANTIZATION_MEMORY.png) | 常驻索引 MiB | NVML 构建进程采样峰值 MiB | PQ 常驻最小，STPQ 常驻高于两种 RaBitQ；但 STPQ 进程采样峰值低于两种 RaBitQ，与 PQ 接近。常驻量和构建峰值不能混同。 |
| [QUANTIZATION_ERROR.png](QUANTIZATION_ERROR.png) | 随机 100,000 对 RMSE | 全部测试 query × 精确 Top100 近邻对 RMSE | STPQ 完整头尾恢复的随机/近邻误差在三集均低于 individual；近邻误差分别低 64.42% / 34.79% / 70.71%。当前 fast 输出包含已诊断的码—因子不一致，不能据异常推断 RaBitQ 算法固有误差。 |

- STPQ 蓝色、Residual PQ 绿色；cuVS individual/fast 使用深浅橙色，名称直接显示于横轴，三图保持一致。
- 柱顶标注统一小数点后两位，舍入仅作用于显示，不改变柱高、误差棒或 CSV。RMSE 统一按 ×10⁻⁵ 显示，如 3.97 表示 3.97×10⁻⁵，避免误显示为 0.00。
- 所有柱保留三次重复的均值 ± 样本标准差。时间与误差使用对数轴、每行三个数据集共享范围；显存使用线性轴。对数轴无法显示非正下界，相关误差棒截到所绘轴的正下限，截断清单在 VALIDATION.json；真实 SD 保留 PLOTTED_VALUES.csv。
- 两种 native fast 异常误差块及全部重复原样计入。原始诊断与范围说明见 [原报告](../REPORT.md)。各表示码率不同，本图不是等码率最优性实验；PQ 为 4D/256词、2 bits/dim。
- NVML 峰值包含输入、上下文和池，实际采样间隔可能大于请求的 10 ms。所有 72 根柱与冻结 SUMMARY.csv 重新核验，历史产物 SHA256 保持不变。

重绘命令：`/home/lwx/.conda/envs/TCR/bin/python -B draw/draw_pure_quant_comparison_presentation.py`
'''.replace('两种 native fast 异常误差块','native fast 异常误差块'))
    print('Validated 72 bar values; wrote 3 PNG figures to',OUT)


if __name__=='__main__':main()
