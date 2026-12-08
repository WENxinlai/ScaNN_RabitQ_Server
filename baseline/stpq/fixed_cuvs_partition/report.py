"""Read original RAW.csv; strict Pareto, no smoothing or interpolated results."""
import statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from baseline.stpq.plot_style import frontier,STYLES
from .common import *

def main():
    rows=[];builds=[];sources={};status=[];routing=[]
    for ds in CONFIG:
        for method in METHODS:
            folder=OUT/'runs'/ds/method;p=folder/'RESULT.json'
            if not p.exists():continue
            result=json.loads(p.read_text());assert result['status']=='complete'
            rawp=folder/'RAW.csv';assert 'polished' not in str(rawp)
            sources[str(p)]=file_sha(p);sources[str(rawp)]=file_sha(rawp)
            with rawp.open() as f:raw=list(csv.DictReader(f))
            for batch in batches(ds):
                for tc in TCS:
                    rr=[r for r in raw if int(r['batch'])==batch and int(r['top_c'])==tc]
                    assert len(rr)==6 and {r['direction'] for r in rr}=={'forward','reverse'}
                    assert len({(r['direction'],r['group']) for r in rr})==6
                    rec=[float(r['recall']) for r in rr]
                    sec=float(np.mean([float(r['seconds']) for r in rr]))
                    rows.append(dict(dataset=ds,method=method,batch=batch,top_c=tc,recall=float(np.mean(rec)),recall_min=min(rec),recall_max=max(rec),seconds=sec,qps=batch/sec))
            for trial,b in enumerate(result['builds']):
                builds.append(dict(dataset=ds,method=method,trial=trial,preparation_s=b['total_s'],encode_s=b['encode_s'],pca_s=b.get('pca_s',0),index_bytes=b['index_bytes'],retained_build_workspace_bytes=b['retained_build_workspace_bytes'],total_retained_bytes=b['total_retained_bytes']))
            status.append(dict(dataset=ds,method=method,status=result['status']))
            routing.extend(dict(dataset=ds,method=method,**r) for r in result['routing'])
    csv_write(OUT/'POINTS.csv',rows);csv_write(OUT/'PREPARATION_TRIALS.csv',builds);csv_write(OUT/'ROUTING_AUDIT.csv',routing)
    dump(OUT/'SOURCES.json',sources)
    targets=[];pareto=[]
    panels=[(ds,b) for ds in CONFIG for b in batches(ds)]
    fig,axes=plt.subplots(2,3,figsize=(17,9));axes=axes.ravel()
    for ax,(ds,batch) in zip(axes,panels):
        target=.9 if ds=='GIST' else .95
        chosen={}
        for method in METHODS:
            rr=[r for r in rows if r['dataset']==ds and r['batch']==batch and r['method']==method]
            if not rr:continue
            fr=frontier(rr);pareto.extend(fr)
            style=STYLES['stpq' if method=='ours' else 'fp16' if method=='fp16' else method]
            ax.plot([r['recall'] for r in fr],[r['qps'] for r in fr],label=NAMES[method],color=style.color,marker=style.marker,linestyle=style.line,linewidth=2.3 if method=='ours' else 1.7,markersize=4)
            good=[r for r in rr if r['recall']>=target]
            if good:chosen[method]=max(good,key=lambda r:r['qps'])
        for method in METHODS:
            v=chosen.get(method)
            targets.append(dict(dataset=ds,batch=batch,method=method,threshold=target,status='reached' if v else 'not_reached_or_pending',recall=v['recall'] if v else None,recall_min=v['recall_min'] if v else None,recall_max=v['recall_max'] if v else None,both_directions_meet_threshold=v['recall_min']>=target if v else None,qps=v['qps'] if v else None,top_c=v['top_c'] if v else None,ours_speedup=chosen['ours']['qps']/v['qps'] if v and 'ours' in chosen else None))
        ax.set(title=f'{ds}, batch={batch:,}',xlabel='recall@10',ylabel='QPS',yscale='log',xlim=(.85,1.001));ax.grid(alpha=.2)
    axes[-1].axis('off')
    handles,labels=[],[]
    for ax in axes:
        h,l=ax.get_legend_handles_labels()
        for hh,ll in zip(h,l):
            if ll not in labels:handles.append(hh);labels.append(ll)
    if handles:fig.legend(handles,labels,loc='upper center',ncol=2,frameon=False)
    fig.text(.5,.02,'Fixed identical cuVS partition; Quantization–Kernel Co-Design comparison',ha='center')
    fig.tight_layout(rect=(0,.045,1,.92));fig.savefig(OUT/'QPS_RECALL.png',dpi=180);plt.close(fig)
    csv_write(OUT/'TARGET_QPS.csv',targets);csv_write(OUT/'PARETO_POINTS.csv',pareto)
    summary=[]
    for ds in CONFIG:
        for method in METHODS:
            bb=[b for b in builds if b['dataset']==ds and b['method']==method]
            if not bb:continue
            assert len(bb)==3
            summary.append(dict(dataset=ds,method=method,preparation_mean_s=np.mean([b['preparation_s'] for b in bb]),preparation_sd_s=statistics.stdev(b['preparation_s'] for b in bb),encoding_mean_s=None if method=='fp16' else np.mean([b['encode_s'] for b in bb]),pca_mean_s=np.mean([b['pca_s'] for b in bb]),index_mib=bb[0]['index_bytes']/2**20,retained_workspace_mib=bb[0]['retained_build_workspace_bytes']/2**20))
    csv_write(OUT/'PREPARATION_MEMORY.csv',summary)
    text=['# Fixed cuVS partition: Quantization–Kernel Co-Design','',f'Completed method/dataset pipelines: {len(status)}/12. Aggregated measured points: {len(rows)}/260.',
          '', 'All four methods share each dataset’s exported native FP32 centers and original-ID labels. Native balanced L2 clustering: K2000, 20 iterations, sample limit 512000, sampling seed137. Representation parameters remain frozen; PCA is retrained using base residuals only.',
          '', 'GPU FP32 query → GPU Top-10. Each forward/reverse sweep uses 2 warmups + 3 groups × 3 calls; QPS is batch / mean per-call synchronized wall time. No file I/O, H2D/D2H, JIT, GT, or static preparation in query timing.',
          '', 'Recall is the mean of the two directional observations, matching the existing stage-2 convention; min/max are retained in CSV. Native repeated-search variation also occurs with the unmodified library (setup/RECALL_REPEATABILITY.json). The initial overly strict equality assertion was removed after diagnosis; completed native query timings were preserved byte-for-byte and only its remaining two preparations were resumed. No best-direction selection.',
          '', 'Preparation is 1 warmup + 3 fresh representations on one fixed partition. Total includes PCA/rotation/encoding/layout/static preparation and common zero handling, but excludes partition generation. Encoding means residual rotation plus code/head/scales generation; native rotation-matrix construction and scaling setup are in total preparation. FP16 encoding is N/A; conversion/layout remains in total.',
          '', 'Index bytes are pointer-deduplicated retained index buffers, including metadata, rotation, centers and original-ID/zero maps. Native retained construction workspaces are listed separately. These are allocation payloads, not NVML process peaks or memory-pool reservations.',
          '', 'GIST all 1M rows participate in native partitioning. Its 10 zero vectors are then handled identically as a cosine-zero side list; nonzero labels are unchanged. Zero-query output uses deterministic original IDs. No exact full-vector rerank is introduced.',
          '', 'Ours/FP16 use the L2 routing objective 2q·c−||c||². Native routing uses its rotated FP32 L2 implementation. ROUTING_AUDIT.csv reports every budget across the full query set; any numerical boundary differences are disclosed and are not identical-candidate claims.',
          '', '|Dataset|Batch|Method|Actual recall|QPS at threshold|Ours / method|','|---|---:|---|---:|---:|---:|']
    for t in targets:
        if t['qps'] is not None:text.append(f"|{t['dataset']}|{t['batch']}|{NAMES[t['method']]}|{t['recall']:.6f}|{t['qps']:.1f}|{t['ours_speedup']:.3f}|" if t['ours_speedup'] is not None else f"|{t['dataset']}|{t['batch']}|{NAMES[t['method']]}|{t['recall']:.6f}|{t['qps']:.1f}|pending|")
    text+=['','Thresholds: LAION/Cohere .95, GIST .90. Fastest observed qualifying point per method, no interpolation; actual recalls can differ. Not a strictly equal-recall speedup.','', '|Dataset|Method|Preparation mean ± sd (s)|Encoding (s)|Index MiB|Retained build workspace MiB|','|---|---|---:|---:|---:|---:|']
    for s in summary:
        enc='N/A' if s['encoding_mean_s'] is None else f"{s['encoding_mean_s']:.6f}"
        text.append(f"|{s['dataset']}|{NAMES[s['method']]}|{s['preparation_mean_s']:.6f} ± {s['preparation_sd_s']:.6f}|{enc}|{s['index_mib']:.3f}|{s['retained_workspace_mib']:.3f}|")
    differing=sum(r['different_query_sets'] for r in routing)
    text+=['',f'Routing audit sum of query/budget set differences: {differing}. See per-method CSV (the two RaBitQ encoders repeat the routing audit).','', 'Curves are strict Pareto frontiers of original RAW.csv points, joined by straight lines; no smoothing, synthetic points or polished inputs. Native cuVS is the preserved local VERSION26.06.00 source/archive, with isolated export/measurement instrumentation. Historical figures are untouched.']
    (OUT/'REPORT.md').write_text('\n'.join(text)+'\n')

if __name__=='__main__':main()
