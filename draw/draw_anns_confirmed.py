"""Plot approved external-query Pareto curves as PNG; preserve historical figures."""
import json
import argparse
from pathlib import Path
import statistics
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT=Path(__file__).resolve().parents[1]/'V100/anns_confirmed'
COLORS={'ours':'#9467bd','cagra':'#ff7f0e','ggnn':'#2ca02c'}
LABELS={'ours':'Ours','cagra':'cuVS CAGRA','ggnn':'GGNN'}
sys.path.insert(0,str(ROOT.parents[1]/'baseline'))
from check_anns_confirmed_results import selected_path


def frontier(points):
    kept=[]; best=-1
    for p in sorted(points,key=lambda p:(p['recall_at_10'],p['qps']),reverse=True):
        if p['qps']>best:
            kept.append(p); best=p['qps']
    return list(reversed(kept))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview-sift',action='store_true',help='Plot completed first-run SIFT only, explicitly marked preliminary')
    parser.add_argument('--qps-only',action='store_true',help='Generate only the new QPS_RECALL_CLEAN.png figure')
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--datasets',nargs='+',choices=['SIFT','T2I','LAION'],default=['SIFT','T2I'])
    args=parser.parse_args()
    root=args.root
    datasets=['SIFT'] if args.preview_sift else args.datasets
    prefix='PRELIMINARY_SIFT_' if args.preview_sift else ''
    records={}
    for ds in datasets:
        for method in COLORS:
            source=root/ds/f'{method}.json' if args.preview_sift else selected_path(ds,method,root)
            r=json.loads(source.read_text())
            assert r['status']=='complete' and r['task']=='independent_query_anns'
            records[ds,method]=r
        assert len({records[ds,m]['base_sha256'] for m in COLORS})==1
        assert len({records[ds,m]['query_sha256'] for m in COLORS})==1
    fig,axes=plt.subplots(len(datasets),2,figsize=(13,4.6*len(datasets)),squeeze=False)
    selected=[]
    for row,ds in enumerate(datasets):
        for col,b in enumerate([1000,10000]):
            ax=axes[row,col]
            for method in COLORS:
                allpts=[p for p in records[ds,method]['measurements'] if p['batch_size']==b and p['valid']]
                best=[p for p in frontier(allpts) if .85<=p['recall_at_10']<=.99]
                ax.plot([p['recall_at_10'] for p in best],[p['qps'] for p in best],'-o',color=COLORS[method],label=LABELS[method],markersize=4)
                for target in [.85,.9,.95,.97,.99]:
                    candidates=[p for p in allpts if p['recall_at_10']>=target]
                    chosen=max(candidates,key=lambda p:p['qps']) if candidates else None
                    selected.append(dict(dataset=ds,method=method,batch_size=b,target_recall=target,best=chosen))
            ax.set(xlim=(.85,.99),xlabel='recall@10',ylabel='QPS',title=f'{ds} 1M, batch={b:,}')
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v/1000:,.0f}k'))
            ax.grid(alpha=.3); ax.legend(fontsize=9)
    title='Independent-query cosine ANNS — single V100'
    if args.preview_sift: title='PRELIMINARY: SIFT first run — timing variability under review'
    fig.suptitle(title,fontsize=15)
    fig.text(.5,.015,'Lines: measured Pareto frontier. Build and transfers excluded; 3×3 mean timing.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.96))
    fig.savefig(root/f'{prefix}QPS_RECALL_CLEAN.png',dpi=180)
    plt.close(fig)
    if args.preview_sift:
        print('Wrote preliminary SIFT figure; this is not the final two-dataset comparison')
        return
    if args.qps_only:
        print('Wrote QPS_RECALL_CLEAN.png')
        return
    fig,axes=plt.subplots(1,len(datasets),figsize=(5*len(datasets),4),squeeze=False)
    for ax,ds in zip(axes[0],datasets):
        for i,m in enumerate(COLORS):
            samples=[b['seconds'] for b in records[ds,m]['builds']]
            ax.bar(i,statistics.mean(samples),yerr=statistics.stdev(samples),color=COLORS[m],capsize=5)
            ax.scatter([i]*len(samples),samples,color='black',s=16,zorder=3)
            ax.text(i,max(samples)+statistics.stdev(samples),f'{statistics.mean(samples):.2f} ± {statistics.stdev(samples):.2f}s',ha='center',va='bottom',fontsize=8)
        ax.set_xticks(range(3),['Ours','cuVS CAGRA','GGNN'])
        ax.set(title=f'{ds} 1M',ylabel='Fresh build seconds (3 repeats)')
    fig.tight_layout()
    fig.savefig(root/'BUILD_TIME.png',dpi=180)
    plt.close(fig)
    (root/'SELECTED_POINTS.json').write_text(json.dumps(selected,indent=2)+'\n')
    lines=['# Approved ANNS measured operating points','',
           'Fastest measured valid point meeting each threshold; actual recalls differ. No numerical interpolation. Values may exceed the plot viewport.','',
           '| Dataset | Batch | Method | Target | Actual recall | QPS | Parameters |',
           '|---|---:|---|---:|---:|---:|---|']
    for item in selected:
        p=item['best']
        tail=f"{p['recall_at_10']:.5f} | {p['qps']:,.0f} | `{json.dumps(p['params'])}`" if p else 'not reached | — | —'
        lines.append(f"| {item['dataset']} | {item['batch_size']} | {LABELS[item['method']]} | {item['target_recall']:.2f} | {tail} |")
    (root/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    print('Wrote QPS_RECALL_CLEAN.png, BUILD_TIME.png and selected raw-point summaries')


if __name__=='__main__':main()
