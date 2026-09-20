"""Report paired build-time and query regressions; PNG only, no faint scatter."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def frontier(rows):
    best=[];qps=-1
    for row in sorted(rows,key=lambda r:(r['recall_at_10'],r['qps']),reverse=True):
        if row['qps']>qps:
            best.append(row);qps=row['qps']
    return sorted(best,key=lambda r:r['recall_at_10'])


def visible_limits(axes):
    # Excluded low-recall points must not set the displayed QPS axis scale.
    for ax in axes.flat:
        values=[]
        for line in ax.lines:
            x=np.asarray(line.get_xdata());y=np.asarray(line.get_ydata())
            values.extend(y[(x>=.85)&(x<=.99)].tolist())
            for bound in [.85,.99]:
                if len(x) and x.min()<=bound<=x.max():values.append(float(np.interp(bound,x,y)))
        if values:ax.set_ylim(0,max(values)*1.08)


def format_qps_as_k(axes):
    """Use a common human-readable thousands scale on every QPS axis."""
    formatter = FuncFormatter(lambda value, _pos: f'{value / 1000:g}k')
    for ax in axes.flat:
        ax.yaxis.set_major_formatter(formatter)


def main():
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path)
    p.add_argument('--qps-k', action='store_true',
                   help='write an additional QPS figure with all y ticks in thousands')
    a=p.parse_args()
    qps_suffix = '_K' if a.qps_k else ''
    data={name:json.loads((a.folder/f'{name}.json').read_text()) for name in ['LAION','SIFT','T2I']}
    if any(r['status']!='complete' for r in data.values()):raise RuntimeError('All paired runs must finish before final report')
    fig,axes=plt.subplots(3,2,figsize=(14,14),squeeze=False)
    names={'reference':'Original','cuda_compatible':'Compatible','cuda_batched':'Ours'}
    colors={'reference':'tab:blue','cuda_compatible':'tab:orange','cuda_batched':'tab:purple'}
    report=['# Index-build optimization regression report','',
            'Same-data, same-GPU paired runs; each version has three fresh builds, then the original independent-query budgets and 2 warmups + 3×3 timing. Query code and GT are unchanged.','',
            'Different datasets ran on separate GPUs concurrently; all versions within each dataset ran sequentially on the same GPU. Shared host load and sequential order can affect timing.','',
            '|Dataset|Backend|Build mean ± sample SD (s)|Speedup vs reference|Search state bitwise equal|',
            '|---|---|---:|---:|---|']
    comparisons=[]
    for row,(dataset,r) in enumerate(data.items()):
        original=r['methods']['reference']
        base={(x['batch_size'],x['top_c']):x for x in original['measurements']}
        for method,item in r['methods'].items():
            mean=item['build_mean_s'];sd=statistics.stdev(b['seconds'] for b in item['builds'])
            exact='reference' if method=='reference' else str(all(v['equal'] for v in item['state_comparison'].values()))
            report.append(f'|{dataset}|{method}|{mean:.3f} ± {sd:.3f}|{original["build_mean_s"]/mean:.2f}×|{exact}|')
            for x in item['measurements']:
                y=base[x['batch_size'],x['top_c']]
                comparisons.append(dict(dataset=dataset,backend=method,batch=x['batch_size'],top_c=x['top_c'],
                    reference_recall=y['recall_at_10'],recall=x['recall_at_10'],recall_delta=x['recall_at_10']-y['recall_at_10'],
                    reference_qps=y['qps'],qps=x['qps'],qps_ratio=x['qps']/y['qps']))
            for col,batch in enumerate([1000,10000]):
                pts=frontier([x for x in item['measurements'] if x['batch_size']==batch])
                axes[row,col].plot([x['recall_at_10'] for x in pts],[x['qps'] for x in pts],
                    '-o',markersize=3,label=names[method],color=colors[method])
                axes[row,col].set(xlabel='recall@10',ylabel='QPS',xlim=(.85,.99),title=f'{dataset}, batch={batch}')
                axes[row,col].grid(alpha=.25);axes[row,col].legend()
    visible_limits(axes)
    format_qps_as_k(axes)
    fig.tight_layout();fig.savefig(a.folder/f'QPS_RECALL_CLEAN{qps_suffix}.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,(dataset,r) in zip(axes,data.items()):
        methods=list(r['methods'])
        ax.bar([names[k] for k in methods],[r['methods'][k]['build_mean_s'] for k in methods],
               yerr=[statistics.stdev(b['seconds'] for b in r['methods'][k]['builds']) for k in methods],
               color=[colors[k] for k in methods],capsize=4)
        ax.set(title=dataset,ylabel='Build time (s)');ax.tick_params(axis='x',labelrotation=15)
    fig.tight_layout();fig.savefig(a.folder/'BUILD_TIME.png',dpi=160);plt.close(fig)
    # Historical graph runs are explicitly labelled by figure title/caption.
    root=Path(__file__).resolve().parents[1]
    graph_data={}
    fig,axes=plt.subplots(3,2,figsize=(14,14),squeeze=False)
    graph_rows=[]
    for row,(dataset,r) in enumerate(data.items()):
        graph_data[dataset]={}
        for method in ['cagra','ggnn']:
            source=(root/'V100/anns_confirmed/LAION/run_20260914_recovery'/f'{method}.json'
                    if dataset=='LAION' else root/f'V100/anns_confirmed/{dataset}/{method}_repeat.json')
            history=json.loads(source.read_text())
            assert history['base_sha256']==r['ground_truth']['base_sha256']
            assert history['query_sha256']==r['ground_truth']['query_sha256']
            graph_data[dataset][method]=history
        series={'Ours':r['methods']['cuda_batched'],'CAGRA':graph_data[dataset]['cagra'],
                'GGNN':graph_data[dataset]['ggnn']}
        for col,batch in enumerate([1000,10000]):
            for label,item in series.items():
                pts=frontier([x for x in item['measurements'] if x['batch_size']==batch])
                axes[row,col].plot([x['recall_at_10'] for x in pts],[x['qps'] for x in pts],'-o',markersize=3,label=label)
            axes[row,col].set(xlabel='recall@10',ylabel='QPS',xlim=(.85,.99),title=f'{dataset}, batch={batch}')
            axes[row,col].grid(alpha=.25);axes[row,col].legend()
        graph_rows.append((dataset,[statistics.mean(b['seconds'] for b in item['builds']) for item in series.values()]))
    visible_limits(axes)
    format_qps_as_k(axes)
    fig.suptitle('Ours: batched build, Sep 19; graph baselines: historical Sep 12/14',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.975));fig.savefig(a.folder/f'QPS_RECALL_BASELINES{qps_suffix}.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,(dataset,means) in zip(axes,graph_rows):
        ax.bar(['Ours','CAGRA','GGNN'],means,color=['tab:blue','tab:orange','tab:green'])
        for i,value in enumerate(means):ax.text(i,value,f'{value:.2f}',ha='center',va='bottom')
        ax.set(title=dataset,ylabel='Build time (s)',ylim=(0,max(means)*1.15))
    fig.suptitle('Ours: batched build, Sep 19; graph baselines: historical Sep 12/14',fontsize=11)
    fig.tight_layout(rect=(0,0,1,.94));fig.savefig(a.folder/'BUILD_TIME_BASELINES.png',dpi=160);plt.close(fig)
    report+=['','## Historical graph baseline comparison','',
             '`Ours` in the figures is the batched experimental path. `Original` and `Compatible` identify the other two build variants. Graph baselines are historical runs (SIFT/T2I September 12, LAION September 14), with matching base/query hashes; they were not rerun in this experiment.','',
             '|Dataset|Ours batched build (s)|CAGRA historical (s)|GGNN historical (s)|',
             '|---|---:|---:|---:|']
    for dataset,means in graph_rows:
        report.append(f'|{dataset}|{means[0]:.3f}|{means[1]:.3f}|{means[2]:.3f}|')
    report+=['','## Query regression details','',
             '|Dataset|Backend|Batch|Changed Recall points|Worst Recall delta|Median QPS ratio|Minimum QPS ratio|',
             '|---|---|---:|---:|---:|---:|---:|']
    for dataset in data:
        for method in ['cuda_compatible','cuda_batched']:
            for batch in [1000,10000]:
                rows=[r for r in comparisons if r['dataset']==dataset and r['backend']==method and r['batch']==batch]
                if not rows:continue
                report.append(f'|{dataset}|{method}|{batch}|{sum(abs(x["recall_delta"])>1e-12 for x in rows)}/{len(rows)}|{min(x["recall_delta"] for x in rows):+.6f}|{statistics.median(x["qps_ratio"] for x in rows):.3f}|{min(x["qps_ratio"] for x in rows):.3f}|')
    report+=['','A bitwise-equal search state is strong evidence that index changes did not change the query inputs. Measured QPS differences still require timing analysis; they are not automatically a pass. The batched path remains experimental if its Recall or query throughput regresses.','',
             'Complete pointwise comparisons: `QUERY_COMPARISON.csv`. Raw timings, source hashes and build stages are preserved in each dataset JSON and manual-result subdirectory.']
    (a.folder/'REPORT.md').write_text('\n'.join(report)+'\n')
    with (a.folder/'QUERY_COMPARISON.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(comparisons[0]),lineterminator='\n');w.writeheader();w.writerows(comparisons)


if __name__=='__main__':main()
