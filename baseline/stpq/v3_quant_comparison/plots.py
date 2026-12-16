"""Replot archived measured Pareto points with straight connecting segments."""
import csv,hashlib,json,shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/home/lwx');OUT=ROOT/'V100/stpq/v3_quant_comparison'
A=ROOT/'V100/stpq/p1a_tri_tier_gpu';B=ROOT/'V100/stpq/p1b_laion_sc_gpu'
STYLES={'v3':('Ours','#0072B2','o'),'rabitq_individual':('cuVS IVF-RaBitQ (individual)','#D55E00','s'),'ours':('STPQ v2 (Frozen)','#009E73','^'),'fp16':('Cluster-Centric Full FP16','#CC79A7','D')}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return list(csv.DictReader(p.open()))
def number(r):return dict(r,recall=float(r['recall']),qps=float(r['qps']))
def pareto(rows):
    front=[r for r in rows if not any(v['recall']>=r['recall'] and v['qps']>=r['qps'] and (v['recall']>r['recall'] or v['qps']>r['qps']) for v in rows)]
    return sorted(front,key=lambda r:r['recall'])
def panel(ax,ds,front,methods):
    for method in methods:
        name,color,marker=STYLES[method];rr=sorted([r for r in front if r['dataset']==ds and r['method']==method],key=lambda r:r['recall'])
        assert rr
        for a,b in zip(rr,rr[1:]):assert a['recall']<b['recall'] and a['qps']>b['qps']
        ax.plot([r['recall'] for r in rr],[r['qps'] for r in rr],color=color,marker=marker,markersize=5,linewidth=1.8,label=name)
    ax.set(xlabel='recall@10',ylabel='QPS',yscale='log',title=f'{ds}: queries={1000 if ds=="GIST" else 10000:,}');ax.grid(alpha=.2)
def main():
    OUT.mkdir(parents=True,exist_ok=True);backup=OUT/'archived_figures';backup.mkdir(exist_ok=True)
    sources={};front=[];before={}
    for folder in [A,B]:
        for name in ['BENCH_RESULTS.csv','PARETO_POINTS.csv']:
            sources[str((folder/name).relative_to(ROOT))]=sha(folder/name)
        data=[number(r) for r in read(folder/'BENCH_RESULTS.csv') if not (r['method']=='v3' and r.get('R')=='128' and r['dataset']=='LAION')]
        archived=[number(r) for r in read(folder/'PARETO_POINTS.csv')]
        for ds in sorted({r['dataset'] for r in data}):
            for method in STYLES:
                rr=pareto([r for r in data if r['dataset']==ds and r['method']==method]);old=[r for r in archived if r['dataset']==ds and r['method']==method]
                sig=lambda r:(r['dataset'],r['method'],r['top_c'],r['recall'],r['qps'])
                assert {sig(r) for r in rr}=={sig(r) for r in old}
                for r in rr:
                    p=ROOT/r['raw_source'];assert sha(p)==r['raw_sha256'];sources[str(p.relative_to(ROOT))]=sha(p)
                front+=rr
    for path in [A/'P1A_RECALL_QPS.png',B/'P1B_LAION_RECALL_QPS.png']:
        dest=backup/path.name
        if not dest.exists():shutil.copy2(path,dest)
        before[str(path.relative_to(ROOT))]=sha(dest)
    fig,axes=plt.subplots(1,2,figsize=(13,5.6))
    for ax,ds in zip(axes,['COHERE','GIST']):panel(ax,ds,front,STYLES)
    fig.suptitle('Fixed cuVS partitions: equal-storage STPQ v3')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.055),ncol=2,frameon=False)
    fig.text(.5,.01,'Strict observed Pareto fronts; connecting segments are visual guides, not interpolated measurements.\nBaselines: archived raw medians; Cluster-Centric Full FP16 uses K-tiling.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.24,1,.94));fig.savefig(A/'P1A_RECALL_QPS.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,6));panel(ax,'LAION',front,STYLES)
    fig.suptitle('Fixed cuVS partition: storage–compute decoupled STPQ v3')
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.06),ncol=2,frameon=False)
    fig.text(.5,.01,'Ours: 10/8/7-bit, R=256. Strict observed Pareto fronts, no smoothing.\nBaselines: archived raw medians; Cluster-Centric Full FP16 uses K-tiling.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.24,1,.94));fig.savefig(B/'P1B_LAION_RECALL_QPS.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(18,5.5))
    for ax,ds in zip(axes,['LAION','COHERE','GIST']):panel(ax,ds,front,['v3','rabitq_individual'])
    fig.suptitle('Fixed cuVS partitions: STPQ v3 versus cuVS IVF-RaBitQ (individual)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.06),ncol=2,frameon=False)
    fig.text(.5,.01,'P1-A/P1-B measurements; strict observed Pareto fronts joined without smoothing.\nBaseline curves use historical raw medians; later P2-A interleaved main points are not spliced into these curves.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.21,1,.93));fig.savefig(OUT/'QPS_RECALL.png',dpi=180);plt.close(fig)
    fields=list(dict.fromkeys(k for r in front for k in r))
    with (OUT/'QPS_PARETO_POINTS.csv').open('w') as f:
        w=csv.DictWriter(f,fields,lineterminator='\n');w.writeheader();w.writerows(front)
    assert all(sha(ROOT/p)==h for p,h in sources.items())
    files=[A/'P1A_RECALL_QPS.png',B/'P1B_LAION_RECALL_QPS.png',OUT/'QPS_RECALL.png']
    (OUT/'PLOT_AUDIT.json').write_text(json.dumps(dict(status='pass',sources_sha256=sources,original_figure_sha256=before,updated_figure_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},pareto_points=len(front),original_pareto_sets_identical=True,no_new_queries_or_timing=True,strict_monotonicity_checked=True,script_sha256=sha(Path(__file__))),indent=2)+'\n')
    print('Updated both P1 figures and merged QPS_RECALL.png; observed points unchanged:',len(front))
if __name__=='__main__':main()
