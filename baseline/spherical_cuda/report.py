"""Reproduce tables and PNG figures exclusively from saved observations."""
import csv
import json
import math
import shutil
import numpy as np
from .common import *


def read_json(p):return json.loads(p.read_text())

def collect():
    raw=[];profiles=[];summary=[]
    for name,ds,frac,variant in jobs():
        dest=OUT/'runs'/name
        if not (dest/'RESULT.json').exists():continue
        trials=read_json(dest/'TRIALS.json');windows=read_json(dest/'BUILD_WINDOWS.json')
        samples=list(csv.DictReader((dest/'NVML_SAMPLES.csv').open()))
        for row,w in zip(trials,windows):
            ss=[r for r in samples if w['start']<=float(r['monotonic'])<=w['end']]
            assert ss,'No NVML samples in formal build window'
            ticks=[float(r['monotonic']) for r in ss]
            r={k:v for k,v in row.items() if k!='metadata'}
            r.update(nvml_process_peak_mib=max(int(s['used_gpu_bytes']) for s in ss)/2**20,
                nvml_samples=len(ss),nvml_max_gap_s=max(np.diff(ticks),default=0.),
                source_file=str((dest/'TRIALS.json').relative_to(ROOT)),source_sha256=file_sha(dest/'TRIALS.json'))
            raw.append(r)
        tt=np.array([r['seconds'] for r in trials]);observed=[r for r in raw if (r['dataset'],r['frac'],r['variant'])==(ds,frac,variant)]
        summary.append(dict(dataset=ds,frac=frac,variant=variant,display_name=NAMES[variant],trials=3,
            median_s=float(np.median(tt)),std_s=float(np.std(tt,ddof=1)),mean_s=float(tt.mean()),
            quality_pass=all(r['quality_pass'] for r in trials),
            max_abs_objective_delta=max(abs(r['objective_delta']) for r in trials),
            max_abs_recall_delta_pp=max(abs(r['recall_delta_pp']) for r in trials),
            min_recall_delta_pp=min(r['recall_delta_pp'] for r in trials),
            max_recall_delta_pp=max(r['recall_delta_pp'] for r in trials),
            nvml_peak_mean_mib=float(np.mean([r['nvml_process_peak_mib'] for r in observed])),
            nvml_peak_std_mib=float(np.std([r['nvml_process_peak_mib'] for r in observed],ddof=1)),
            nvml_peak_max_mib=max(r['nvml_process_peak_mib'] for r in observed),
            torch_peak_mean_mib=float(np.mean([r['torch_peak_active_mib'] for r in observed]))))
        profiles.append(dict(dataset=ds,frac=frac,variant=variant,display_name=NAMES[variant],**read_json(dest/'PROFILE.json')))
    for r in summary:
        baseline=next(s for s in summary if (s['dataset'],s['frac'],s['variant'])==(r['dataset'],r['frac'],'pytorch_fp32'))
        r['speedup_vs_fp32']=baseline['median_s']/r['median_s']
    return raw,profiles,summary


def archives(summary):
    rows=[];dest=OUT/'archive';dest.mkdir(exist_ok=True)
    for ds in ['LAION','COHERE','GIST']:
        stage='stage2_text' if ds=='COHERE' else 'stage2_local'
        for method,name,frac in [('faiss_f1','Faiss GPU Spherical',1.),('faiss_f05','Faiss GPU Spherical',.5),('balanced','cuVS Balanced / Hierarchical (100 iterations)',None),('emeans','E-means (5 epochs)',None)]:
            p=ROOT/'V100/e2e_final'/stage/'partition'/ds/method/'RESULT.json'
            if not p.exists():
                rows.append(dict(dataset=ds,method=name,frac=frac,source='archived',available=False,reason='No archive'));continue
            j=read_json(p);saved=dest/f'{ds}_{method}.json'
            if not saved.exists():shutil.copy2(p,saved)
            assert file_sha(saved)==file_sha(p)
            times=[b['times']['total_partition_time'] for b in j['builds']]
            prov=OUT/'runs'/f'{ds}_f1_pytorch_fp32'/'PROVENANCE.json'
            same_input=read_json(prov)['inputs']['base']==j['manifest']['base_sha256'] if prov.exists() else None
            if same_input is not None:assert same_input,'Archived input differs'
            rows.append(dict(dataset=ds,method=name,frac=frac,source='archived',available=True,
                median_s=float(np.median(times)),std_s=float(np.std(times,ddof=1)),trials=len(times),
                scope='GPU input to centers, full assignment and CSR; required internal transfers included',
                exact_training_config=json.dumps(j['builds'][0].get('config'),sort_keys=True),
                same_base_sha256=same_input,source_file=str(saved.relative_to(ROOT)),source_sha256=file_sha(p),
                original_file=str(p.relative_to(ROOT)),historical_gpu=j.get('gpu'),
                caution='Historical V100; training algorithm/iterations/sampling differ; balanced100 is not native default20'))
        # P2-B archives the actual native-default20 fit/predict time, but not its
        # independent CSR time. Preserve it as a distinct nonaligned reference.
        p=ROOT/'V100/e2e_dedup_v3/runs'/f'{ds}_ours_cuvs'/'BUILD.json'
        if p.exists():
            j=read_json(p);saved=dest/f'{ds}_cuvs_default20.json'
            if not saved.exists():shutil.copy2(p,saved)
            assert file_sha(saved)==file_sha(p)
            rows.append(dict(dataset=ds,method='cuVS Default Partition (20 iterations)',source='archived',available=True,
                median_s=None,std_s=None,trials=1,fit_predict_only_s=j['partition_s'],
                scope='Native sampled fit+full predict only; separate CSR timing unavailable',
                source_file=str(saved.relative_to(ROOT)),source_sha256=file_sha(p),original_file=str(p.relative_to(ROOT)),
                caution='Cannot form a same-boundary total build speedup; not conflated with hierarchical100'))
        else:rows.append(dict(dataset=ds,method='cuVS Default Partition (20 iterations)',source='archived',available=False,reason='No separate native-default fit/predict+CSR archive'))
    for r in summary:
        if r['variant'] in ['pytorch_fp32','v3_full_cuda']:
            rows.append(dict(dataset=r['dataset'],method=NAMES[r['variant']],variant=r['variant'],frac=r['frac'],source='measured',available=True,median_s=r['median_s'],std_s=r['std_s'],trials=3,scope='GPU input to centers, full assignment and CSR',quality_pass=r['quality_pass']))
    return rows


def plots(profiles,summary,external):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10})
    fig,axes=plt.subplots(1,3,figsize=(19,5.6))
    variant_order=['pytorch_fp32','fp32_async',*VARIANTS[1:]]
    labels=['PyTorch\nFP32','FP32\nasync','FP16\ncuBLAS','Fused\nWMMA','Full\nCUDA']
    colors=['#0072B2','#E69F00','#CC79A7','#009E73','#D55E00','#56B4E9']
    categories=[('GEMM',['assign_gemm_s']),('Argmax',['assign_argmax_s']),('Fused assignment',['fused_assign_s']),('Center update',['update_and_norm_s']),('Final assign + CSR',['final_assign_and_layout_s']),('Other',['other'])]
    for ax,ds in zip(axes,['LAION','COHERE','GIST']):
        rr=[next((r for r in profiles if r['dataset']==ds and r['frac']==1 and r['variant']==v),None) for v in variant_order]
        if any(r is None for r in rr):ax.set_title(ds+' (pending)');continue
        bottom=np.zeros(len(rr))
        for (label,keys),color in zip(categories,colors):
            values=np.array([sum(r.get(k,0.) for k in keys) if keys!=['other'] else r['profiled_wall_s']-sum(r.get(k,0.) for k in ['assign_gemm_s','assign_argmax_s','fused_assign_s','update_and_norm_s','final_assign_and_layout_s']) for r in rr])
            assert min(values)>-1e-3,'Overlapping profile categories'
            values=np.maximum(values,0)
            ax.bar(np.arange(len(rr)),values,bottom=bottom,label=label,color=color);bottom+=values
        for i,v in enumerate(bottom):ax.text(i,v,f'{v:.2f}',ha='center',va='bottom',fontsize=9)
        ax.set_xticks(range(5),labels);ax.set(ylabel='Instrumented build time (s)',title=ds);ax.margins(y=.18);ax.grid(axis='y',alpha=.2)
    handles,legend=next(((a.get_legend_handles_labels()) for a in axes if a.containers),([],[]))
    if handles:fig.legend(handles,legend,loc='upper center',ncol=6)
    fig.text(.5,.02,'Separate instrumented builds, frac=1; formal speedups use three uninstrumented trials. Other includes initialization/launch/bookkeeping. CPU wait is not stacked twice.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.9));fig.savefig(OUT/'CUDA_ABLATION_BREAKDOWN.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(19,5.5))
    configs=[('PyTorch FP32',1.,'FP32\nfull','#777777'),('PyTorch FP32',.5,'FP32\nhalf','#BBBBBB'),(NAMES['v3_full_cuda'],1.,'CUDA\nfull','#0072B2'),(NAMES['v3_full_cuda'],.5,'CUDA\nhalf','#56B4E9'),('Faiss GPU Spherical',1.,'Faiss\nfull','#D55E00'),('Faiss GPU Spherical',.5,'Faiss\nhalf','#E69F00'),('cuVS Balanced / Hierarchical (100 iterations)',None,'cuVS\n100 it.','#CC79A7'),('E-means (5 epochs)',None,'E-means\n5 epochs','#009E73')]
    for ax,ds in zip(axes,['LAION','COHERE','GIST']):
        for i,(method,frac,label,color) in enumerate(configs):
            row=next((r for r in external if r['dataset']==ds and r['method']==method and r.get('frac')==frac),None)
            if row is None or row.get('median_s') is None:ax.text(i,0,'N/A',ha='center',va='bottom');continue
            ax.bar(i,row['median_s'],yerr=row.get('std_s',0),capsize=3,color=color)
            ax.text(i,row['median_s']+row.get('std_s',0),f"{row['median_s']:.2f}",ha='center',va='bottom',fontsize=8)
        ax.set_xticks(range(len(configs)),[c[2] for c in configs],fontsize=8);ax.set(title=ds,ylabel='Partition build time (s), median ± SD');ax.grid(axis='y',alpha=.2);ax.margins(y=.2)
    fig.text(.5,.02,'Historical external methods retain their own training settings. cuVS shown here is archived hierarchical100, not default20. Default20 lacks matching CSR timing; see table.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.08,1,1));fig.savefig(OUT/'BUILD_TIME_COMPARISON.png',dpi=180);plt.close(fig)


def main():
    raw,profiles,summary=collect();external=archives(summary)
    csv_write(OUT/'FORMAL_TRIALS.csv',raw);csv_write(OUT/'QUALITY_CHECK.csv',raw)
    csv_write(OUT/'STAGE_BREAKDOWN.csv',profiles);csv_write(OUT/'ABLATION.csv',summary);csv_write(OUT/'BASELINE_COMPARISON.csv',external)
    plots(profiles,summary,external)
    complete=len(summary)==27;v3=[r for r in summary if r['variant']=='v3_full_cuda'];quality=complete and all(r['quality_pass'] for r in v3)
    lines=['# P3-A CUDA 球面分区优化与消融','',f'状态：{"测量完成" if complete else "运行中"}；完成 {len(summary)}/27 配置；v3 全部质量门禁：{"通过" if quality else ("未全部通过" if complete else "未全部通过 / 待完成")}。','',
        '固定 K=2000、seed=100、严格20轮、frac=1/.5。27配置各2完整预热+3正式独立构建，正式中位数与样本标准差。GPU FP32底库→中心、最终全量标签和CSR，含采样/初始化/转换，排除输入上传/JIT/质量核查。无需修改原生产、partition_opt、cuVS或历史结果。',
        '同一初始中心与训练样本；TF32及FP16降精度归约关闭。v1是FP16 cuBLAS、v2是WMMA融合argmax（不分配[B,K]全局分数）、v3增加排序/CSR与8路分段FP32中心归约及融合归一化。FP32 async额外诊断去同步和定长计数，避免将v1全部收益归于Tensor Core。','',
        '|数据集|frac|实现|构建中位秒|SD秒|相对FP32|目标差最大绝对值|Recall差最大绝对pp|质量门禁|',
        '|---|---:|---|---:|---:|---:|---:|---:|---|']
    for r in summary:lines.append(f"|{r['dataset']}|{r['frac']}|{r['display_name']}|{r['median_s']:.4f}|{r['std_s']:.4f}|{r['speedup_vs_fp32']:.3f}×|{r['max_abs_objective_delta']:.8g}|{r['max_abs_recall_delta_pp']:.3f}|{'PASS' if r['quality_pass'] else 'FAIL'}|")
    lines+=['','## 质量口径','', '每次正式构建全库FP64复算所分配中心的平均余弦，零向量贡献0；2048条FP64全中心核验最大分配偏差。CSR、中心有限值和单位范数均核验。共用Full FP16 K-tiled扫描器与FP32 L2路由，不使用STPQ量化；完整10K/10K/1K查询，top_c=32/96/64，精确Top10 GT，不计查询QPS。每次与同frac、同trial FP32参照比较，目标绝对差≤1e-3、Recall绝对差≤0.05pp。失败点全部保留；速度快不等于质量通过。Recall差有正负，正值为提高；因采用绝对差门禁，提高超过0.05pp也标FAIL，不能将其描述为召回退化。', '',
        '## 分项与归因','', 'STAGE_BREAKDOWN是正式三次之外单独一次instrumented build。CUDA事件测GPU阶段；融合分配只报fused_assign_s，不能虚拆GEMM/argmax。host_sync_wait_s是CPU转换标量的阻塞，包含GPU等待，不能与GPU时间相加。host_sync_overhead_s是扣除已记账阶段后的剩余估计，含初始化、launch间隙和未计账操作，不是精确同步成本。分项图显示这次instrumented build，正式加速比另由三次无细分插桩构建计算。','']
    for ds in ['LAION','COHERE','GIST']:
        mm={r['variant']:r['median_s'] for r in summary if r['dataset']==ds and r['frac']==1}
        if len(mm)==5:lines.append(f"- {ds}：FP32→FP32 async {mm['pytorch_fp32']/mm['fp32_async']:.3f}×；async→FP16 cuBLAS {mm['fp32_async']/mm['v1_cublas_fp16_async']:.3f}×；cuBLAS→融合WMMA {mm['v1_cublas_fp16_async']/mm['v2_wmma_fused_argmax']:.3f}×；WMMA→CUDA更新 {mm['v2_wmma_fused_argmax']/mm['v3_full_cuda']:.3f}×。小于1表示该层变慢，保留实测结果。")
    if v3:
        lines+=['', '|数据集|frac|v3 Recall变化范围 pp（有符号）|','|---|---:|---:|']
        for r in v3:lines.append(f"|{r['dataset']}|{r['frac']}|{r['min_recall_delta_pp']:+.3f} 至 {r['max_recall_delta_pp']:+.3f}|")
    lines+=['','## 显存','', 'NVML请求10ms采样，取每次构建调用窗口内的进程峰值；会受采样间隔影响，并非连续时间精确峰值。Torch活跃/预留峰值独立列出，包含输入，不能等同常驻索引。原始样本与窗口保存在各run目录。','', '|数据集|frac|v3 NVML峰值均值 MiB|SD MiB|Torch活跃峰值均值 MiB|','|---|---:|---:|---:|---:|']
    for r in v3:lines.append(f"|{r['dataset']}|{r['frac']}|{r['nvml_peak_mean_mib']:.2f}|{r['nvml_peak_std_mib']:.2f}|{r['torch_peak_mean_mib']:.2f}|")
    lines+=['','## 外部归档比较','', 'BASELINE_COMPARISON记录来源、SHA、精确训练配置与计时范围。Faiss GPU spherical为CPU更新/GPU分配，内部传输保留；E-means为5 epochs。历史cuVS hierarchical/balanced是100轮，不称native default20。P2-B的native default20仅有fit+predict时间，没有独立CSR时间，不能据此虚构同边界构建总耗时或加速比；单列fit_predict_only_s，GIST缺项如实保留。图中cuVS因此明确标为100轮历史路径。外部数据来自历史V100测量，不是同日交错、相同训练计算量对照。','',
        '## 交付','', '仅PNG：CUDA_ABLATION_BREAKDOWN.png、BUILD_TIME_COMPARISON.png。正式原始记录FORMAL_TRIALS.csv与各TRIALS.json；质量QUALITY_CHECK.csv，归档原样副本archive/。不使用polished数据，不删除不达标点。']
    if complete:lines+=['', '**结论：** '+('v3在两种训练比例、全部三次重复上通过本轮质量门禁；加速幅度按上表逐集报告。' if quality else 'v3没有在全部数据集/比例/重复上通过质量门禁，不能将其宣布为已通过的替代实现。负结果与速度数据均保留；本轮未根据测试查询改选参数。')]
    if complete and all(r['speedup_vs_fp32']<1 for r in v3):
        lines+=['', '当前v3在三集两种采样比例上均慢于FP32基线。分项显示融合WMMA分配占主导，中心更新的局部提速不足以弥补；本实现不支持“融合去落盘必然更快”的结论。FP16 cuBLAS档展示了主要性能收益，但仍须逐配置核对质量门禁，不能仅依据速度替换生产实现。']
    if complete:
        controls=[r for r in summary if r['variant']=='fp32_async' and not r['quality_pass']]
        for r in controls:lines+=['', f"{r['dataset']} 的FP32异步对照也出现最大 {r['max_abs_recall_delta_pp']:.3f} pp 的Recall差异。该结果表明不能把全部召回变化单独归因于FP16精度；本轮未独立分离归约顺序和聚类迭代传播的影响。"]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
