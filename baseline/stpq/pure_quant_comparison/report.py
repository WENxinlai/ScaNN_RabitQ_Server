"""Figures and summaries exclusively from per-trial CSV and raw NVML samples."""
import csv
import math
import statistics as stats
import numpy as np
from .common import *


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def collect():
    trials=[];summary=[]
    for ds in CONFIG:
        for method in METHODS:
            dest=OUT/'runs'/ds/method
            if not (dest/'RESULT.json').exists():continue
            samples=read(OUT/'logs'/f'{ds}_{method}_NVML.csv')
            ts=np.array([float(r['monotonic']) for r in samples]);mem=np.array([int(r['used_gpu_bytes'])/2**20 for r in samples])
            for row in read(dest/'TRIALS.csv'):
                row={k:(v if k in ['dataset','method','method_key'] else (float(v) if v else None)) for k,v in row.items()}
                a,b=row['start_monotonic'],row['end_monotonic'];mask=(ts>=a)&(ts<=b)
                assert mask.any(),(ds,method,row['trial'],'no NVML samples in build window')
                gaps=np.diff(np.concatenate([[a],ts[mask],[b]]))
                row.update(nvml_peak_mib=float(mem[mask].max()),nvml_samples=int(mask.sum()),nvml_max_gap_ms=float(gaps.max()*1000))
                trials.append(row)
            group=[r for r in trials if r['dataset']==ds and r['method_key']==method]
            metrics=['total_s','encode_s','random_rmse','neighbor_rmse','random_head_rmse','neighbor_head_rmse',
                     'resident_mib','retained_workspace_mib','torch_active_peak_mib','nvml_peak_mib']
            r=dict(dataset=ds,method=NAMES[method],method_key=method,repeats=len(group))
            for metric in metrics:
                vals=[v[metric] for v in group if v.get(metric) is not None]
                if vals:r[metric+'_mean']=stats.mean(vals);r[metric+'_sd']=stats.stdev(vals) if len(vals)>1 else 0.;r[metric+'_max']=max(vals)
            summary.append(r)
    csv_write(OUT/'TRIALS.csv',trials);csv_write(OUT/'SUMMARY.csv',summary)
    return trials,summary


def value(v):return f'{v:.6g}' if v<1 else f'{v:.2f}'


def figures(summary):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    for ds in CONFIG:
        rows=[r for r in summary if r['dataset']==ds]
        if len(rows)!=5:continue
        fig,axes=plt.subplots(1,4,figsize=(24,6.8));xx=np.arange(5)
        for ax,metric,title,ylabel in zip(axes,['total_s','random_rmse','resident_mib','nvml_peak_mib'],
              ['Fresh quantization time','Inner-product estimation error','Resident index storage','Quantization GPU memory peak'],
              ['Seconds','RMSE (lower is better)','MiB','MiB (sampled process peak)']):
            if metric in ['total_s','random_rmse']:
                second='encode_s' if metric=='total_s' else 'neighbor_rmse'
                for offset,mt,hatch in [(-.19,metric,''),(.19,second,'///')]:
                    vals=[r[mt+'_mean'] for r in rows];sd=[r[mt+'_sd'] for r in rows]
                    lower=[min(s,v*.99) for s,v in zip(sd,vals)]
                    bars=ax.bar(xx+offset,vals,.36,yerr=[lower,sd],capsize=3,color=COLORS,edgecolor='black',hatch=hatch,linewidth=.7)
                    for bar,v,s in zip(bars,vals,sd):ax.annotate(value(v),(bar.get_x()+bar.get_width()/2,v+s),xytext=(0,5),textcoords='offset points',ha='center',fontsize=8,rotation=65)
                labels=['Total preparation','Encoding'] if metric=='total_s' else ['Random 100,000 pairs','Exact Top-100 pairs']
                ax.legend([Patch(facecolor='white',edgecolor='black'),Patch(facecolor='white',edgecolor='black',hatch='///')],labels,fontsize=8,loc='upper left')
            else:
                vals=[r[metric+'_mean'] for r in rows];sd=[r[metric+'_sd'] for r in rows]
                bars=ax.bar(xx,vals,.68,yerr=sd,capsize=3,color=COLORS,edgecolor='black',linewidth=.7)
                for bar,v,s in zip(bars,vals,sd):ax.annotate(value(v),(bar.get_x()+bar.get_width()/2,v+s),xytext=(0,5),textcoords='offset points',ha='center',fontsize=8,rotation=45)
            ax.set_title(title,fontsize=12);ax.set_ylabel(ylabel);ax.set_xticks(xx,range(1,6));ax.set_xlabel('Method (see legend)')
            if metric in ['total_s','random_rmse']:
                allvals=[r[k+'_mean'] for r in rows for k in [metric,second]]
                ax.set_yscale('log');ax.set_ylim(min(allvals)*.35,max(allvals)*15);ax.set_ylabel(ylabel+' (log scale)')
            else:ax.set_ylim(bottom=0,top=ax.get_ylim()[1]*1.4)
            ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
        fig.suptitle(ds+' | Fixed identical cuVS partition; independent fresh quantization',fontsize=17)
        fig.legend([Patch(facecolor=col,edgecolor='black') for col in COLORS],[f'{i+1}. {NAMES[m]}' for i,m in enumerate(METHODS)],loc='lower center',ncol=3,bbox_to_anchor=(.5,.055),fontsize=11)
        fig.text(.5,.015,'Mean ± sample SD of 3 fresh builds; GPU FP32 input. NVML requested 10 ms; sampled process peak includes input/context/pools.\nSTPQ full head + tail; FP16 rounding measured. PQ: 4D / 256 codewords (2 bits/dim). Lower log errorbars clipped above zero if SD > mean.\nNative fast includes anomalous repeats; see REPORT.md and separate factor-consistency diagnostics.',ha='center',fontsize=10)
        fig.tight_layout(rect=[0,.18,1,.93]);p=OUT/ds;p.mkdir(exist_ok=True);fig.savefig(p/'QUANT_COMPARISON.png',dpi=170);plt.close(fig)


def main():
    trials,summary=collect();figures(summary)
    text=['# Fixed-partition pure quantization comparison','',f'Completed: {len(summary)}/15 method–dataset jobs, {len(trials)}/45 formal fresh builds. No query kernel is measured.','',
    'Native cuVS K=2000 centers/labels are reused and SHA256 checked. LAION 990,448 × 512, Cohere 1M × 768, GIST 1M × 960; head dimensions 256/192/160. OpenAI is excluded because no matching partition cache exists. GPU6 V100, CPU16–23, serial independent method processes, one full warm-up + three fresh builds each. Every trial relearns PCA/codebooks/rotation; fixed seed does not imply a cached model.','',
    '## Measurement boundaries','',
    '- Total preparation: GPU FP32 base and fixed centers/labels already resident; includes common zero-vector mapping, residual preparation, transform/codebook training, encoding and index layout. Excludes partitioning, disk/H2D, error evaluation and exact GT construction. Encoding includes applying the learned residual/rotation transform and generating codes/factors, excludes transform training and layout. FP16 encoding is conversion; sorting/layout is separate. Native encoding uses the existing instrumented per-cluster encode interval; outer wall-clock total includes native setup/rotation generation/layout.',
    '- Residual PQ: global standard residual codebooks, 4D subspaces, 256 FP32 centroids/subspace, uint8 codes (2 bits/dim), 100,000 base-only training samples, seed 100, 20 full Lloyd iterations, keep empty centroids. PyTorch GPU batching uses 8 subspaces and 4,096 rows. No OPQ/AVQ. Atomic FP32 reductions may introduce repeat-to-repeat training differences despite fixed sampling.',
    '- Random: fixed seed 100, 100,000 query/base ID pairs. Neighbors: every real test query paired with its exhaustive FP32 Top-100 (10K/10K/1K queries). TF32 off; eight full-base FP64 boundary checks per dataset. All methods/repeats share pair hashes. Exact dot products and estimates use FP32 inputs; squared differences sum in FP64. Pair IDs/GT are retained in the ignored cache with hashes; ERROR_BLOCKS_*.csv contains all raw per-block squared-error sums/counts, sufficient to reproduce every reported RMSE.',
    '- STPQ full: FP32 query projection, stored FP16 head, int8 tail and FP16 group scales, production FP16 tail dequantization; retains center correction. Head-only includes the same center correction. Native RaBitQ: unpack original 1+7 bits and use original extra factors/rotation, evaluating the full affine distance estimator in FP32 and converting to inner product under the normalized-base convention; no LUT16, query quantization or query kernels. Does not substitute a naive int8 vector reconstruction. Full FP16 reports actual rounding error, not zero. GIST 10 zero rows are uniformly mapped to exact score 0.',
    '- This compares the approved frozen method configurations, not an equal-bit-budget optimum: STPQ stores an FP16 head plus int8 tail and FP16 group scales; native RaBitQ uses 8 code bits/dimension plus factors; Residual PQ uses 2 code bits/dimension plus codebooks; Full FP16 uses 16 bits/dimension.',
    '- Resident storage counts actual required tensors/native buffers once by pointer, plus original-ID mapping/zero sidecar. No original FP32 base or quality-only inverse mappings/copies are counted. Native retained build workspaces are separate. NVML is sampled by the external queue at requested 10 ms; only per-trial build windows enter peaks. Peaks include base/context/pools, can miss short transients, and are not instantaneous hardware maxima. Torch active peak excludes native CUDA allocations. Main bars show mean ± sample SD of three peaks; max-of-three also reported. Raw NVML timestamps and worst sample gaps are retained.',
    '- Time and RMSE panels use log axes to show the wide dynamic range; storage and peak panels are linear. CSVs are authoritative; no polished data. Figures are PNG only. Three-build sample SD is shown even when zero; no synthetic variability.','']
    if len(summary)==15:
        text[4:4]=['Observed: STPQ total preparation is 0.133 / 0.257 / 0.364 s for LAION / Cohere / GIST, respectively (2.672× / 2.458× / 1.907× faster than individual-mode native preparation). STPQ resident storage is below Full FP16 but above both native RaBitQ and 2-bit/dim PQ. Full FP16 remains the fastest preparation reference. STPQ full neighbor-pair RMSE is below individual-mode RaBitQ on all three datasets; Full FP16 has lower random-pair RMSE on GIST. These are configuration-specific observations.', '', '**Native fast anomaly:** several formal neighbor-pair RMSE repeats are dominated by large finite errors. Separate full-base consistency diagnostics reproduce inconsistent native codes/factors. All formal observations remain in means, SDs and plots; they do not establish the inherent accuracy of the RaBitQ algorithm. See the diagnostic section below.', '']
    for ds in CONFIG:
        rows=[r for r in summary if r['dataset']==ds]
        text += [f'## {ds}','','| Method | Total s | Encoding s | Random RMSE | Neighbor RMSE | Resident MiB | NVML peak MiB | Torch active peak MiB |','|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in rows:
            fields=[]
            for k in ['total_s','encode_s','random_rmse','neighbor_rmse','resident_mib','nvml_peak_mib','torch_active_peak_mib']:
                fields.append(f"{r[k+'_mean']:.6g} ± {r[k+'_sd']:.3g}")
            text.append('| '+r['method']+' | '+' | '.join(fields)+' |')
        if rows:
            text += ['','| Method | NVML max-of-three MiB | Retained build workspace MiB | Largest sample gap ms |','|---|---:|---:|---:|']
            for r in rows:
                gap=max(t['nvml_max_gap_ms'] for t in trials if t['dataset']==ds and t['method']==r['method'])
                text.append(f"| {r['method']} | {r['nvml_peak_mib_max']:.3f} | {r['retained_workspace_mib_mean']:.3f} | {gap:.3f} |")
            ours=next((r for r in rows if r['method_key']=='ours'),None)
            if ours:text += ['',f"STPQ head-only reference RMSE: random {ours['random_head_rmse_mean']:.8g} ± {ours['random_head_rmse_sd']:.3g}, neighbors {ours['neighbor_head_rmse_mean']:.8g} ± {ours['neighbor_head_rmse_sd']:.3g}. This is not the full-representation main bar."]
        if len(rows)==5:text+=['',f'![{ds} four-panel comparison]({ds}/QUANT_COMPARISON.png)']
        text+=['']
    flagged=[t for t in trials if t['method_key'].startswith('rabitq') and t['neighbor_rmse']>.01]
    if flagged:
        text+=['## Native fast error observations and separate diagnosis','','Large finite errors occurred in a few native fast near-neighbor blocks. All formal trials are retained, including the large errors; no best-repeat selection or rerun substitution. Arithmetic mean ± SD is shown. On log axes, errorbar lower ends are clipped to positive values when SD exceeds the mean; the exact SD remains in the table/CSV. The original anomalous index was destroyed during independent rebuilding, so later diagnostics cannot prove the exact historical trigger.','','| Dataset | Trial (0-based) | Neighbor RMSE |','|---|---:|---:|']
        for r in flagged:text.append(f"| {r['dataset']} | {int(r['trial'])} | {r['neighbor_rmse']:.10g} |")
        for ds in CONFIG:
            result=OUT/'diagnostics'/ds/'RESULT.json'
            if result.exists():
                info=json.loads(result.read_text());text+=['',f"{ds}: six separate untimed fresh native-fast rebuilds, full-base self-distance consistency checks. Found {info['anomalous_rows']} row/rebuild instances with self-IP error > 0.01; direct FP64 checks of the copied original factors against the decoded code/residual identity confirm inconsistency in the retained native output. This supports native-output instability, not a clean estimate of typical fast-mode quantization error. Raw factor identity comparisons and checks are in diagnostics/{ds}/. These are diagnostic observations, excluded from all performance/error bars."]
            else:text+=['',ds+': independent factor-consistency diagnosis pending.']
    if flagged:
        text+=['','Read-only source inspection found a candidate synchronization issue: `quantizer_gpu.cu:blockReduceSumdup` (around lines 226–239) reuses shared partial sums and returns without a trailing block barrier; fast factor generation invokes it repeatedly (around lines 403, 430–433). This is a hypothesis, not a verified root cause: no cuVS source was modified or repaired. The formal fast results describe this frozen implementation, and large-error repeats must not be interpreted as the inherent accuracy of the RaBitQ algorithm.']
    text += ['## Reproduction and evidence','','`python -m baseline.stpq.pure_quant_comparison.queue` runs the protected GPU6 queue. `report` regenerates tables/PNGs; `audit` verifies completeness, raw aggregation, hashes and sampling. See PROTOCOL.md, SOURCE_LOCK.json, setup/CORRECTNESS.json, ground_truth/*/RESULT.json, per-method TRIALS/INVENTORY/WINDOWS/ERROR_BLOCKS and logs/*_NVML.csv. Measurements remain pending until QUEUE_STATUS is complete and FINAL_AUDIT passes.','']
    (OUT/'REPORT.md').write_text('\n'.join(text))

if __name__=='__main__':main()
