"""Aggregate only newly measured trials; historical values are audit references."""
import csv
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *

def read_csv(path):return list(csv.DictReader(path.open()))
def numeric(row):
    out={}
    for k,v in row.items():
        if v=='':continue
        try:out[k]=float(v)
        except ValueError:out[k]=v
    return out

def aggregate():
    rows=[];trials=[];inputs_audit={};build_audits={};memory=[]
    for ds in DATASETS:
        for method in METHODS:
            dest=OUT/'runs'/ds/method
            if not (dest/'RESULT.json').exists():continue
            raw=[numeric(r) for r in read_csv(dest/'TRIALS.csv')];assert len(raw)==3
            samples=np.genfromtxt(dest/'NVML_SAMPLES.csv',delimiter=',',names=True)
            samples=np.atleast_1d(samples)
            for r in raw:
                ix=(samples['monotonic']>=r['start_monotonic'])&(samples['monotonic']<=r['end_monotonic'])
                selected=samples[ix];assert len(selected)>0,(ds,method,r['trial'])
                r['nvml_peak_mib']=float(selected['used_gpu_bytes'].max()/2**20)
                r['nvml_samples']=len(selected)
                gaps=np.diff(np.r_[r['start_monotonic'],selected['monotonic'],r['end_monotonic']])
                r['nvml_largest_gap_ms']=float(gaps.max()*1000)
                memory.append({k:r[k] for k in ['dataset','method','trial','start_monotonic','end_monotonic','nvml_peak_mib','nvml_samples','nvml_largest_gap_ms']})
            trials.extend(raw);row=dict(dataset=ds,method=NAMES[method],method_key=method,n=3)
            keys=[k for k,v in raw[0].items() if isinstance(v,(float,int)) and (k.endswith('_s') or 'rmse' in k or k.endswith('_mib'))]
            for k in keys:
                values=np.array([r[k] for r in raw]);assert np.isfinite(values).all()
                sd=0. if np.all(values==values[0]) else float(values.std(ddof=1))
                row.update({k+'_mean':float(values.mean()),k+'_sd':sd,k+'_median':float(np.median(values)),k+'_max':float(values.max())})
            rows.append(row);inputs_audit[ds+'/'+method]=json.loads((dest/'INPUTS.json').read_text())
            if method=='ours':build_audits[ds]=[json.loads((dest/f'BUILD_AUDIT_{r}.json').read_text()) for r in [-1,0,1,2]]
    for row in rows:
        native=next((r for r in rows if r['dataset']==row['dataset'] and r['method_key']=='rabitq_individual'),None)
        if native:
            for k in ['total_s','encode_s']:row[k+'_speedup_vs_individual']=native[k+'_mean']/row[k+'_mean']
            for k in ['resident_mib','random_rmse','neighbor_rmse']:row[k+'_ratio_vs_individual']=row[k+'_mean']/native[k+'_mean']
    csv_write(OUT/'SUMMARY.csv',rows);csv_write(OUT/'FORMAL_TRIALS.csv',trials);csv_write(OUT/'MEMORY_WINDOWS.csv',memory)
    dump(OUT/'RESULTS.json',dict(status='complete' if len(rows)==12 else 'partial',summary=rows,trials=trials,
        inputs=inputs_audit,build_audits=build_audits,nvml_windows=memory,
        sources=json.loads((OUT/'SOURCE_LOCK.json').read_text()),
        nvml_raw_files={str(p.relative_to(OUT)):file_sha(p) for p in (OUT/'runs').glob('*/*/NVML_SAMPLES.csv')},
        protocol_sha256=file_sha(HERE/'PROTOCOL.md')))
    return rows,build_audits

PANELS=[('total_s','Total Prep Time (s)'),('neighbor_rmse','Neighbor RMSE'),('resident_mib','Resident Memory (MiB)'),('nvml_peak_mib','Build Peak Memory (MiB)')]
SHORT=['Ours\n(STPQ v3)','cuVS RaBitQ\n(individual)','Residual\nPQ','Full\nFP16']

def draw(ax,rows,metric,title):
    mean=np.array([r[metric+'_mean'] for r in rows]);sd=np.array([r[metric+'_sd'] for r in rows])
    bars=ax.bar(range(4),mean,color=COLORS,yerr=sd,capsize=3,width=.67,edgecolor='white')
    ax.set_xticks(range(4),SHORT,fontsize=9);ax.set_title(title,fontsize=12)
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    for bar,val,err in zip(bars,mean,sd):
        label=f'{val:.2e}' if 'rmse' in metric else f'{val:.2f}'
        ax.annotate(label,(bar.get_x()+bar.get_width()/2,val+err),xytext=(0,4),textcoords='offset points',ha='center',fontsize=9)
    if metric in ['total_s','neighbor_rmse']:
        ax.set_yscale('log');ax.set_ylim(max(1e-12,min(mean-sd)*.45),max(mean+sd)*3)
    else:ax.set_ylim(0,max(mean+sd)*1.22)

def figures(rows):
    plt.rcParams.update({'font.family':'DejaVu Sans','figure.dpi':130,'savefig.dpi':180})
    for ds in DATASETS:
        selected=[next(r for r in rows if r['dataset']==ds and r['method_key']==m) for m in METHODS]
        fig,axes=plt.subplots(1,4,figsize=(17,4.5))
        for ax,(key,title) in zip(axes,PANELS):draw(ax,selected,key,title)
        fig.suptitle(ds+' — Fresh fixed-partition quantization comparison',fontsize=16)
        fig.text(.5,.015,'Same V100; mean ± sample SD, 3 fresh builds. Fixed native cuVS partition. FP16 is a storage/rounding reference.',ha='center',fontsize=10)
        fig.tight_layout(rect=(0,.08,1,.93));dest=OUT/ds;dest.mkdir(exist_ok=True)
        fig.savefig(dest/'QUANT_COMPARISON_V3.png');plt.close(fig)
    fig,axes=plt.subplots(3,4,figsize=(18,12))
    for ds,aa in zip(DATASETS,axes):
        selected=[next(r for r in rows if r['dataset']==ds and r['method_key']==m) for m in METHODS]
        for ax,(key,title) in zip(aa,PANELS):draw(ax,selected,key,ds+' — '+title)
    fig.suptitle('STPQ v3: fresh quantization time, estimation error and memory',fontsize=18)
    fig.text(.5,.01,'Same GPU, serial independent processes; 1 complete warm-up + 3 fresh builds. Log axes for time/error; observed sample SD.',ha='center',fontsize=11)
    fig.tight_layout(rect=(0,.04,1,.96));fig.savefig(OUT/'QUANT_COMPARISON_V3_ALL.png');plt.close(fig)

def report(rows,build_audits):
    if len(rows)!=12:return
    lines=['# STPQ v3 固定分区纯量化构建对比','',
        '三数据集 × 四方法，全部在同一独占 GPU6 V100 上新测：12 个独立方法进程、12 次完整预热、36 次正式全新构建。表图不使用任何历史计时或拼接数据。', '',
        '## 计时与表示口径','',
        '- Total：GPU FP32 底库、固定 centers/labels 已驻留至索引准备完成；包含零向量映射、PCA/QR/码本、分配器、残差投影、编码、双偏置、按簇布局。不含分区训练、上传、I/O、误差评测或 GT 构建。各阶段采用同步 wall-clock；含 Python 调度及分段同步，属于当前离线参考构建实现，未进行编码器 CUDA 性能优化。',
        '- Encoding：Ours 为应用已训练投影 + 41 档截断选码 + 打包/scales + 双偏置；PQ 为残差赋码；FP16 为转换。RaBitQ 沿用桥接器的原生逐簇 encoding interval，旋转初始化/布局在 Total 中。原生子区间与自有 Encoding 不完全同构，总准备时间是主要公平比较。',
        '- 每次重算 base-only 100K/seed100 FP64 二阶矩 PCA、各非 FP16 段的 seed100 QR；不复用模型缓存。PQ 为 4D、256 质心、100K 样本、20 轮 Lloyd、GPU FP32 累加。TF32 与 FP16 降精度归约关闭。',
        '- 本次实测是用户指定的已部署主点。P2-A 分配器使用每次新 PCA 特征值重新求解，耗时包含在总时间中，但其推荐与冻结主点不同，实际采用冻结维度；不能称自动分配器选择了这些主点。仅复用与数据集无关的合成高斯标定常数。',
        '- LAION/Cohere 存 FP16 beta_head + beta_delta；GIST 复现 P1-A 通过精度门禁的 beta_head + beta_total。均 4B/vector。报告真实常驻表示的 FP32 内积估计误差，同时单列直接 beta_total 的 P0.6b 参考和 FP16 操作数诊断。后者不等于 CUDA kernel/QPS 测试。',
        '- 相同的 100K 随机对与所有真实查询×精确 Top100 近邻对，输入/pair/分区 SHA256 全部核验；FP32 点积、FP64 SSE。GIST 10 条零向量排除编码，所有估计严格置零。',
        '- Resident 按 GPU storage/native pointer 去重，不含原始底库或精度核查临时缓冲。NVML 外部请求10ms采样，只取构建窗口；包含输入、CUDA context/内存池，可能漏掉短瞬态，不等于硬件连续峰值。Torch active peak 不覆盖原生 CUDA 分配。记录原始时间戳、样本数、最大间隔及三次最大值。', '',
        '## 核心结果（均值 ± 样本标准差）','',
        '| 数据集 | 方法 | Total s | Encoding s | Total 加速比 vs individual | Random RMSE | Neighbor RMSE | Resident MiB | NVML peak MiB | Torch active peak MiB |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(r,k):
        if 'rmse' in k:return f"{r[k+'_mean']:.3e} ± {r[k+'_sd']:.2e}"
        return f"{r[k+'_mean']:.4f} ± {r[k+'_sd']:.4f}"
    for r in rows:
        lines.append('| '+r['dataset']+' | '+r['method']+' | '+' | '.join([fmt(r,'total_s'),fmt(r,'encode_s'),f"{r['total_s_speedup_vs_individual']:.4f}×",fmt(r,'random_rmse'),fmt(r,'neighbor_rmse'),fmt(r,'resident_mib'),fmt(r,'nvml_peak_mib'),fmt(r,'torch_active_peak_mib')])+' |')
    lines += ['','完整均值/SD/中位数/最大值见 SUMMARY.csv；36 次原始记录见 FORMAL_TRIALS.csv 和 RESULTS.json。加速比定义为 individual 时间 / 方法时间；小于 1 表示更慢。','',
        '## Ours 分阶段耗时','', '| 数据集 | 阶段 | 均值 s | 占 Total % |','|---|---|---:|---:|']
    stages=[('zero_mapping_s','零向量映射'),('pca_fit_s','PCA 拟合（含训练残差）'),('allocator_s','分配器求解'),('rotation_fit_s','正交旋转训练'),('rotation_encoding_s','残差投影 + 41档选码/打包'),('beta_s','双阶段偏置'),('layout_s','按簇重排')]
    for r in rows:
        if r['method_key']!='ours':continue
        for k,name in stages:lines.append(f"| {r['dataset']} | {name} | {r[k+'_mean']:.6f} | {100*r[k+'_mean']/r['total_s_mean']:.2f} |")
    lines += ['','各分项来自同次新构建；阶段间少量 Python/同步剩余开销留在 Total，不把分项强行归一到100%。','',
        '## 冻结表示一致性与误差诊断','',
        '| 数据集 | 实际 bits / dims | 自动推荐 bits / dims | Resident 实测 / P1 字节 | 主误差 / individual | 直接 beta_total RMSE / P0.6b | FP16 操作数诊断 RMSE |',
        '|---|---|---|---:|---:|---:|---:|']
    for ds in DATASETS:
        r=next(r for r in rows if r['dataset']==ds and r['method_key']=='ours');a=build_audits[ds][1];s=a['selection']
        lines.append(f"| {ds} | {BITS[ds]} / {DIMS[ds]} | {s.get('bits')} / {s.get('dims')} | {round(r['resident_mib_mean']*2**20)} / {RESIDENT[ds]} | {r['neighbor_rmse_ratio_vs_individual']:.4f} | {r['neighbor_rmse_reference_beta_total_mean']:.6e} / {EXPECTED_RMSE[ds]:.6e} | {r['neighbor_rmse_deployed_operand_diagnostic_mean']:.6e} |")
    lines += ['','本实验核验冻结配置构建与表示，不把更低 Neighbor RMSE 自动解释为更高 QPS，也不以当前参考编码器的构建耗时推断查询性能。FP16 是无压缩量化的存储/舍入参考，不称零误差。','',
        '## 观察与限制','']
    for ds in DATASETS:
        r=next(r for r in rows if r['dataset']==ds and r['method_key']=='ours')
        lines.append(f"- {ds}：Ours 总准备 {r['total_s_mean']:.4f}s，individual/Ours={r['total_s_speedup_vs_individual']:.4f}×（Ours 耗时为 individual 的 {1/r['total_s_speedup_vs_individual']:.2f} 倍）；编码区间比={r['encode_s_speedup_vs_individual']:.4f}×。常驻为 individual 的 {r['resident_mib_ratio_vs_individual']:.4f}，近邻 RMSE 为其 {r['neighbor_rmse_ratio_vs_individual']:.4f}。")
    lines += ['','构建性能只代表本次实现和硬件。41 档逐向量搜索与真实打包都计入时间；没有用旧 v2 的 maxabs 编码耗时替代 v3。三次重复不足以支持跨机器/跨负载统计泛化。','',
        '## 峰值与采样覆盖','',
        '| 数据集 | 方法 | NVML 三次最大 MiB | Torch 三次最大 MiB | 最少窗口样本数 | 最大采样空隙 ms |',
        '|---|---|---:|---:|---:|---:|']
    windows=read_csv(OUT/'MEMORY_WINDOWS.csv')
    for r in rows:
        selected=[w for w in windows if w['dataset']==r['dataset'] and w['method']==r['method']]
        lines.append(f"| {r['dataset']} | {r['method']} | {r['nvml_peak_mib_max']:.2f} | {r['torch_active_peak_mib_max']:.2f} | {min(int(w['nvml_samples']) for w in selected)} | {max(float(w['nvml_largest_gap_ms']) for w in selected):.2f} |")
    lines += ['',
        '## 图片位置与含义','']
    for ds in DATASETS:lines += [f'- [{ds}/QUANT_COMPARISON_V3.png]({ds}/QUANT_COMPARISON_V3.png)：该数据集四方法新鲜构建时间、近邻误差、常驻与构建峰值，显示速度—精度—存储取舍。']
    lines += ['- [QUANT_COMPARISON_V3_ALL.png](QUANT_COMPARISON_V3_ALL.png)：三数据集同口径四指标汇总；所有柱来自本次真实重复。','',
        '原始输入、模型审计、监控及源文件哈希见 RESULTS.json、AUDIT.json 与 runs/；未修改任何历史实验代码或结果。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    rows,audits=aggregate()
    if len(rows)==12:figures(rows);report(rows,audits)
    print('aggregated',len(rows),'of 12 jobs')
