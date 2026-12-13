"""Read-only aggregation of observed data; no smoothing or hidden filtering."""
import csv,json,math
import numpy as np
from .common import *

def read(p):return json.loads(p.read_text())
def old_rows(name):return list(csv.DictReader((OLD/name).open()))
def peak(samples,window):
    s=[r for r in samples if window['start']<=float(r['monotonic'])<=window['end']]
    assert s,'Missing NVML samples'
    return max(int(r['used_gpu_bytes']) for r in s)/2**20,len(s)

def collect():
    raw=[];profiles=[];summary=[];old=old_rows('ABLATION.csv')
    for name,ds,frac,v in jobs():
        dest=OUT/'runs'/name
        if not (dest/'RESULT.json').exists():continue
        gpu=read(dest/'PROVENANCE.json')['gpu'];rr=read(dest/'TRIALS.json');windows=read(dest/'BUILD_WINDOWS.json');samples=list(csv.DictReader((dest/'NVML_SAMPLES.csv').open()))
        for r,w in zip(rr,windows):
            z={k:x for k,x in r.items() if k!='metadata'};z['gpu_uuid']=gpu;z['nvml_peak_mib'],z['nvml_samples']=peak(samples,w)
            z['source_file']=str((dest/'TRIALS.json').relative_to(ROOT));z['source_sha256']=file_sha(dest/'TRIALS.json');raw.append(z)
        measured=[r for r in raw if (r['dataset'],r['frac'],r['variant'])==(ds,frac,v)];tt=[r['seconds'] for r in rr]
        base=next(r for r in old if r['dataset']==ds and float(r['frac'])==frac and r['variant']=='pytorch_fp32')
        p=dict(dataset=ds,frac=frac,variant=v,gpu_uuid=gpu,display_name=NAMES[v],batch_size=batch_size(),trials=3,
            median_s=float(np.median(tt)),std_s=float(np.std(tt,ddof=1)),mean_s=float(np.mean(tt)),
            objective_pass=all(r['objective_pass'] for r in rr),recall_within_005pp=all(r['recall_within_005pp'] for r in rr),
            min_recall_delta_pp=min(r['recall_delta_pp'] for r in rr),max_recall_delta_pp=max(r['recall_delta_pp'] for r in rr),
            max_abs_objective_delta=max(abs(r['objective_delta']) for r in rr),
            nvml_peak_mib=float(np.mean([r['nvml_peak_mib'] for r in measured])),
            nvml_peak_std_mib=float(np.std([r['nvml_peak_mib'] for r in measured],ddof=1)),
            torch_peak_mib=float(np.mean([r['torch_peak_active_mib'] for r in rr])))
        p['speedup_vs_archived_fp32']=float(base['median_s'])/p['median_s'];summary.append(p)
        prof=read(dest/'PROFILE.json');prof['nvml_peak_mib'],prof['nvml_samples']=peak(samples,read(dest/'PROFILE_WINDOW.json'))
        profiles.append(dict(dataset=ds,frac=frac,variant=v,gpu_uuid=gpu,display_name=NAMES[v],**prof))
    for r in summary:
        b=next(s for s in summary if (s['dataset'],s['frac'],s['variant'])==(r['dataset'],r['frac'],VARIANTS[0]))
        r['speedup_vs_same_run_b0']=b['median_s']/r['median_s']
    return raw,profiles,summary

def archives(summary):
    rows=[]
    for r in old_rows('BASELINE_COMPARISON.csv'):
        if r.get('variant') not in ['',None,'pytorch_fp32','v3_full_cuda']:continue
        q=dict(r);q['source']='archived'
        q['archive_table']=str((OLD/'BASELINE_COMPARISON.csv').relative_to(ROOT));q['archive_table_sha256']=file_sha(OLD/'BASELINE_COMPARISON.csv')
        for key in ['median_s','std_s','frac','fit_predict_only_s']:
            q[key]=float(q[key]) if q.get(key) else None
        if r.get('variant'):
            q['method']='PyTorch FP32 (P3-A)' if r['variant']=='pytorch_fp32' else 'P3-A custom WMMA (v3)'
            q['iterations']=20;q['batch_size']=4096;q['scope']='GPU FP32 input through full assignment and CSR; 20 iterations, P3-A archive'
        rows.append(q)
    for r in summary:
        if r['variant']==VARIANTS[3]:
            rows.append(dict(dataset=r['dataset'],method='Ours P3-B (b3)',frac=r['frac'],source='measured',median_s=r['median_s'],std_s=r['std_s'],iterations=20,batch_size=batch_size(),scope='GPU FP32 input through full assignment and CSR',objective_pass=r['objective_pass'],recall_within_005pp=r['recall_within_005pp']))
            e=next(x for x in rows if x['dataset']==r['dataset'] and x['method']=='E-means (5 epochs)')
            r['speedup_vs_archived_emeans']=e['median_s']/r['median_s']
    return rows

def plots(profiles,summary,external):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10})
    old=old_rows('STAGE_BREAKDOWN.csv')
    colors=['#0072B2','#E69F00','#CC79A7','#009E73','#D55E00','#999999']
    categories=['GEMM','Argmax + output','Joint overlapped assignment','Center update','Final assign + CSR','Other']
    fig,axes=plt.subplots(2,3,figsize=(18,10))
    for row,frac in enumerate([1.,.5]):
        for col,ds in enumerate(['LAION','COHERE','GIST']):
            ax=axes[row,col];refs=[r for r in old if r['dataset']==ds and float(r['frac'])==frac and r['variant']=='pytorch_fp32']
            rr=refs+[next((r for r in profiles if (r['dataset'],r['frac'],r['variant'])==(ds,frac,v)),None) for v in VARIANTS]
            for i,r in enumerate(rr):
                if r is None:continue
                val=lambda k:float(r.get(k,0) or 0)
                joint=val('assignment_span_s') if i==4 else 0
                parts=[0 if i==4 else val('assign_gemm_s'),0 if i==4 else val('argmax_event_s')+val('assign_argmax_s')+val('assignment_store_s'),joint,val('update_and_norm_s'),val('final_assign_and_layout_s')]
                rest=val('profiled_wall_s')-sum(parts);assert rest>-.002
                parts.append(max(0,rest));bottom=0
                for j,v in enumerate(parts):ax.bar(i,v,bottom=bottom,color=colors[j],label=categories[j] if i==0 else None);bottom+=v
                ax.text(i,bottom,f'{bottom:.2f}',ha='center',va='bottom',fontsize=9)
            ax.set_xticks(range(5),['FP32\narchive','b0\ncuBLAS','b1\nCUDA update','b2\nVec argmax','b3\nDual stream'],fontsize=9)
            ax.set(title=f'{ds}, frac={frac:g}',ylabel='Instrumented build time (s)');ax.margins(y=.2);ax.grid(axis='y',alpha=.2)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=6)
    fig.text(.5,.015,'Separate instrumented builds, not formal medians. b3 stacks joint assignment span only; GEMM/argmax overlap is not counted twice. FP32 is archived P3-A. P3-B: LAION full on GPU1; other groups on GPU6.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.05,1,.94));fig.savefig(OUT/'P3B_ABLATION_BREAKDOWN.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(19,6))
    conf=[('PyTorch FP32 (P3-A)',1.,'FP32\nfull','#888888'),('P3-A custom WMMA (v3)',1.,'P3-A WMMA\nfull','#CC79A7'),('Ours P3-B (b3)',1.,'P3-B\nfull','#0072B2'),('Ours P3-B (b3)',.5,'P3-B\nhalf','#56B4E9'),('Faiss GPU Spherical',1.,'Faiss\nfull','#D55E00'),('Faiss GPU Spherical',.5,'Faiss\nhalf','#E69F00'),('cuVS Balanced / Hierarchical (100 iterations)',None,'cuVS\n100 it.','#AA4499'),('E-means (5 epochs)',None,'E-means\n5 epochs','#009E73')]
    for ax,ds in zip(axes,['LAION','COHERE','GIST']):
        for i,(method,frac,label,color) in enumerate(conf):
            r=next((x for x in external if x['dataset']==ds and x['method']==method and x.get('frac')==frac),None)
            if not r or r.get('median_s') is None:continue
            s=r['std_s'] or 0;ax.bar(i,r['median_s'],yerr=s,capsize=3,color=color);ax.text(i,r['median_s']+s,f"{r['median_s']:.2f}",ha='center',va='bottom',fontsize=9)
        ax.set_xticks(range(len(conf)),[x[2] for x in conf],fontsize=8);ax.set(title=ds,ylabel='Build time (s), median ± sample SD');ax.margins(y=.2);ax.grid(axis='y',alpha=.2)
    fig.text(.5,.02,'External and P3-A baselines are archived. Different iteration/sampling settings are retained. cuVS default20 lacks separate CSR timing and is listed only in CSV. P3-B: LAION full GPU1; others GPU6.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.08,1,1));fig.savefig(OUT/'P3B_BUILD_TIME_COMPARISON.png',dpi=180);plt.close(fig)

def main():
    raw,profiles,summary=collect();ext=archives(summary)
    csv_write(OUT/'FORMAL_TRIALS.csv',raw);csv_write(OUT/'QUALITY_CHECK.csv',raw);csv_write(OUT/'STAGE_BREAKDOWN.csv',profiles);csv_write(OUT/'ABLATION.csv',summary);csv_write(OUT/'BASELINE_COMPARISON.csv',ext)
    pre=OUT/'preflight/TRIALS.json'
    if pre.exists():
        samples=list(csv.DictReader((OUT/'setup/preflight/NVML_SAMPLES.csv').open()))
        pr=read(pre)
        for r in pr:r['nvml_peak_mib'],r['nvml_samples']=peak(samples,r)
        csv_write(OUT/'PREFLIGHT_BATCH_RESULTS.csv',pr)
    plots(profiles,summary,ext)
    lines=['# P3-B cuBLAS Tensor Core 球面分区消融','',f'完成 {len(summary)}/24 配置，{len(raw)}/72 次正式构建。统一 B={batch_size()}，选择只依赖 LAION b2 构建耗时，不使用 query/GT。',
      '固定K2000/seed100/20轮，frac1/.5；每配置2完整预热+3fresh构建。GPU FP32底库→中心、全量标签和CSR，含采样/初始化/转换/工作区；排除上传/JIT/质量核查。每配置另做1次分项构建。',
      'b0复用P3-A v1逻辑；b1换为8路分段CUDA更新；b2预分配分数缓冲、float4 warp argmax直接写回；b3双缓冲双流。所有档位TF32和FP16降精度归约关闭。保留旧builder预计算和每轮GPU bookkeeping，避免无关优化混入。',
      'P3-A归档使用B4096；若本轮选择8192，历史v1与b0差异同时包含批大小变化，不称纯跨时间复现。旧结果与生产代码保持不变。','',
      '|数据集|frac|实现|中位秒|SD秒|相对同轮b0|相对归档FP32|Recall有符号差pp|目标门禁|Recall±.05pp参考|',
      '|---|---:|---|---:|---:|---:|---:|---:|---|---|']
    for r in summary:lines.append(f"|{r['dataset']}|{r['frac']}|{r['variant']}|{r['median_s']:.4f}|{r['std_s']:.4f}|{r['speedup_vs_same_run_b0']:.3f}×|{r['speedup_vs_archived_fp32']:.3f}×|{r['min_recall_delta_pp']:+.3f} 至 {r['max_recall_delta_pp']:+.3f}|{r['objective_pass']}|{r['recall_within_005pp']}|")
    lines+=['','## 分项计时与实际重叠','', 'GEMM事件和argmax事件各自在所属流测量，assignment_span_s在父流计入两流join后的联合跨度。b3的argmax_or_overlap_s就是该跨度，包含重叠的GEMM，不能再次与assign_gemm_s相加；b0-b2该字段为argmax加输出拷贝。图只堆叠一次联合跨度，分项来自独立插桩构建，不冒充正式中位数。']
    trace=OUT/'OVERLAP_AUDIT.json'
    if trace.exists():
        t=read(trace);lines.append(f"独立Nsight Systems在GPU1捕获3次LAION完整分配（底库前2000条作固定中心，仅作调度诊断）：GEMM kernel总和 {t['gemm_ms']:.3f} ms，argmax总和 {t['argmax_ms']:.3f} ms，两类kernel实际重叠 {t['intersection_ms']:.3f} ms；相当于argmax时间的 {t['argmax_overlap_fraction']*100:.2f}%。只描述这次诊断，不替代正式构建收益。")
    for ds in ['LAION','COHERE','GIST']:
        rr={r['variant']:r for r in summary if r['dataset']==ds and r['frac']==1}
        if len(rr)==4:
            ratios=[rr[VARIANTS[i]]['median_s']/rr[VARIANTS[i+1]]['median_s'] for i in range(3)]
            lines.append(f'- {ds}全量逐层加速：CUDA更新 {ratios[0]:.3f}×，缓冲复用+向量argmax {ratios[1]:.3f}×，双流 {ratios[2]:.3f}×；小于1表示变慢，不删点。')
    lines+=['','## 质量与归约波动','', '每次正式构建核验有限值、单位范数、CSR、2048条FP64最佳中心偏差及全库FP64平均余弦目标。与P3-A同frac同trial初始中心/数据hash对齐，目标差≤1e-3。共享Full FP16 K-tiled扫描器、FP32 L2路由，完整10K/10K/1K查询与tc32/96/64。Recall差以百分点报告，±.05pp是参考标记，不作为本轮删除或改参依据。原始记录quality_pass仅指FP64目标门槛，不表示Recall参考线全部满足。FP32 async只在frac1存在，frac.5字段留空并显式标available=False。',
      '单流/双流测试核对缓冲边界、并列、NaN/Inf、尾块、非默认流、重复覆盖与完整20轮轨迹；另有compute-sanitizer memcheck/synccheck。静态依赖为slot consumed→GEMM→ready→argmax→consumed，父流在更新/释放前join两流。','',
      '## 显存与外部比较','', 'NVML以10ms目标间隔独立采样进程构建窗口峰值，报告三次均值与SD；是采样峰值，不是连续时间精确峰值。Torch活跃峰值独立记录，均包含GPU输入。',
      '|数据集|frac|b3 NVML MiB±SD|Torch活跃 MiB|相对归档E-means|','|---|---:|---:|---:|---:|']
    for r in summary:
        if r['variant']==VARIANTS[3]:lines.append(f"|{r['dataset']}|{r['frac']}|{r['nvml_peak_mib']:.2f}±{r['nvml_peak_std_mib']:.2f}|{r['torch_peak_mib']:.2f}|{r['speedup_vs_archived_emeans']:.3f}×|")
    lines+=['', 'Faiss GPU spherical为20轮且保留内部CPU更新/传输；E-means为5epochs；cuVS hierarchical归档为100轮，不混称默认20轮。原生默认20轮只有fit/predict耗时，没有独立CSR，不能据此虚构同边界总构建加速比。BASELINE_COMPARISON保留源路径/hash/训练配置/计时范围；外部比值为历史、不同训练量对照，不证明同质量同日加速。',
      '', '## 交付','', 'P3B_ABLATION_BREAKDOWN.png；P3B_BUILD_TIME_COMPARISON.png。全部原始正式点、预选点、分项、审计和失败证据均保留。']
    lines+=['', '## b3与FP32异步历史波动对照', '', '|数据集|frac|b3目标最大绝对差|b3 Recall差pp|P3-A FP32 async差pp|b3−FP32 async差pp|','|---|---:|---:|---:|---:|---:|']
    for r in summary:
        if r['variant']!=VARIANTS[3]:continue
        rr=[x for x in raw if (x['dataset'],x['frac'],x['variant'])==(r['dataset'],r['frac'],r['variant'])]
        def interval(key):
            vv=[x[key] for x in rr if x.get(key) is not None]
            return f'{min(vv):+.3f} 至 {max(vv):+.3f}' if vv else 'N/A（未归档）'
        lines.append(f"|{r['dataset']}|{r['frac']}|{r['max_abs_objective_delta']:.8g}|{interval('recall_delta_pp')}|{interval('fp32_async_recall_delta_pp')}|{interval('delta_vs_fp32_async_pp')}|")
    lines+=['', '该对照展示观察到的变化范围，不能将三次历史重复视作统计置信区间，也不能仅据差异范围证明FP16或CUDA归约是唯一原因。']
    if len(summary)==24:
        lines+=['', '测量完成。b3是否优于b2以逐集实测为准，不因使用双流就宣称性能更高。目标函数门禁：'+str(all(r['objective_pass'] for r in summary))+'；Recall参考线完整记录，不将数值审计通过等同于所有质量点完全相同。']
    lines+=['', '## 设备迁移记录', '', '用户确认后，LAION frac1四档在GPU1完成，其余20配置在GPU6执行；每个(dataset,frac)四档始终同卡串行独占。每条CSV记录gpu_uuid。批大小预选和Nsight重叠诊断来自GPU1，不当成GPU6的实测重叠比例。GPU1被其他用户占用时仅暂停并停止本任务的等待队列，未干扰对方。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
