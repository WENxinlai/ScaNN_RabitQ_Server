"""Attribute each actual CUPTI kernel once using its launch correlation ID."""
import json
from pathlib import Path
import numpy as np
from baseline.partition_ablation.common import dump

ROOT=Path('/home/lwx')
RUN=ROOT/'V100/index_build_optimization/20261201_center_update_profile'
GROUPS={
    'grouping':'Group / task preparation','grouping_host':'Group / task preparation',
    'batch_metadata':'Group / task preparation','solve_metadata':'Group / task preparation',
    'gather_weights':'Gather / weight / first-order', 'weighting':'Gather / weight / first-order',
    'first_order':'Gather / weight / first-order','gram_bmm':'Gram matrix',
    'stat_writeback':'Statistics writeback','system_matrix':'System matrix',
    'cholesky':'Cholesky','solve':'Solve',
    'solve_status_fallback':'Other update work','unscoped':'Other update work',
}


def main():
    diag=json.loads((RUN/'diagnostic.json').read_text()); assert diag['matches_formal']
    rows=[]
    for i in (1,2,20,21,50,100):
        meta=json.loads((RUN/f'profiler_iter_{i}.json').read_text())
        events=json.loads(Path(meta['trace']).read_text())['traceEvents']
        scopes=[e for e in events if e.get('cat')=='user_annotation' and e['name'].startswith('center/')]
        launches={e['args']['correlation']:e for e in events if e.get('cat')=='cuda_runtime'
                  and 'correlation' in e.get('args',{})}
        phases={}; total=0.; count=0; unmatched=0
        for e in events:
            if e.get('cat')!='kernel':continue
            launch=launches.get(e.get('args',{}).get('correlation'))
            owners=[]
            if launch:
                owners=[s for s in scopes if s['pid']==launch['pid'] and s['tid']==launch['tid']
                        and s['ts']<=launch['ts']<=s['ts']+s['dur']]
            else: unmatched+=1
            assert len(owners)<=1, 'Nested scopes would double count; choose a single owner explicitly'
            phase=owners[0]['name'].split('/',1)[1] if owners else 'unscoped'
            row=phases.setdefault(phase,dict(kernel_ms=0.,launches=0))
            row['kernel_ms']+=e['dur']/1000; row['launches']+=1
            total+=e['dur']/1000; count+=1
        grouped={g:0. for g in GROUPS.values()}
        for phase,values in phases.items():grouped[GROUPS[phase]]+=values['kernel_ms']
        assert abs(sum(grouped.values())-total)<1e-6
        state=diag['iterations'][i-1]
        rows.append(dict(iteration=i,refresh=state['refresh'],moved=state['changed_points'],
             solved=state['solved_clusters'],kernel_ms=total,kernel_launches=count,
             missing_launch_correlation=unmatched,phases=phases,grouped_ms=grouped,
             diagnostic_wall_ms=state['update_s']*1000))
    formal=[json.loads(p.read_text()) for p in sorted(RUN.glob('formal_*.json'))]
    result=dict(status='complete',formal_mean_s=float(np.mean([r['partition_s'] for r in formal])),
                formal_sd_s=float(np.std([r['partition_s'] for r in formal],ddof=1)),
                samples=rows,note='Actual cat=kernel duration attributed once via CUDA launch correlation. '
                'Excludes memcpy/memset, host gaps and annotation ranges. Profiled kernel durations are '
                'diagnostic observations, not additive fractions of uninstrumented partition time.')
    dump(RUN/'KERNEL_ATTRIBUTION.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(11,5))
    bottom=np.zeros(len(rows)); colors=plt.get_cmap('tab10').colors
    for c,g in enumerate(dict.fromkeys(GROUPS.values())):
        vals=[r['grouped_ms'][g] for r in rows]
        ax.bar(np.arange(len(rows)),vals,bottom=bottom,label=g,color=colors[c]);bottom+=vals
    ax.set_xticks(np.arange(len(rows)),[f"Iter {r['iteration']}\n{'Full refresh' if r['refresh'] else 'Delta update'}" for r in rows])
    ax.set_ylabel('Profiled CUDA kernel time (ms)')
    ax.set_title('T2I 1M: center update kernel breakdown')
    ax.legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False)
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.tight_layout();fig.savefig(RUN/'CENTER_UPDATE_KERNELS.png',dpi=180);plt.close(fig)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
