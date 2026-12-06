"""Post-run W1 audit, paired quality summaries and figures (no GPU work)."""
import csv
import hashlib
import json
from pathlib import Path
import statistics as st
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/home/lwx');OUT=ROOT/'V100/partition_opt/t_sweep'


def csvout(name, rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    zz=[json.loads(p.read_text()) for p in sorted(OUT.glob('*/*/RESULT.json'))]
    assert len(zz)==48 and all(len(z['builds'])==len(z['quality'])==3 for z in zz)
    lookup={(z['dataset'],z['name']):z for z in zz}
    rows=[];by_budget=[];gates=[];inputs={}
    for z in zz:
        ds=z['dataset']; cfg=z['config'];name=z['name']
        inputs.setdefault(ds,set()).add(tuple(z['manifest'][s] for s in ('base_sha256','query_sha256','gt_sha256')))
        centers=[b['initial_ids'] for b in z['builds']]
        assert centers[1:]==centers[:1]*2
        ref=lookup[ds,f"spherical_f{cfg['frac']:g}"]
        assert centers[0]==ref['builds'][0]['initial_ids']
        for b,q in zip(z['builds'],z['quality']):
            assert len(b['history'])==(20 if cfg['method']=='spherical' else 18)
            assert q['audit']['max_scaled_excess']<1e-5
        keys={(p['batch'],p['top_c']) for p in z['quality'][0]['points']}
        gaps=[]
        for batch,tc in sorted(keys):
            def values(a,k):return [p[k] for q in a['quality'] for p in q['points'] if (p['batch'],p['top_c'])==(batch,tc)]
            rr=values(z,'recall_at10');base=values(ref,'recall_at10')
            gaps.append(100*(st.mean(rr)-st.mean(base)))
            by_budget.append(dict(dataset=ds,name=name,batch=batch,top_c=tc,recall_mean=st.mean(rr),
                recall_min=min(rr),recall_max=max(rr),recall_gap_pp=gaps[-1],
                coverage_mean=st.mean(values(z,'candidate_coverage_at10')),
                scan_mean=st.mean(values(z,'mean_scanned_vectors')),
                p95_scan_mean=st.mean(values(z,'p95_scanned_vectors'))))
        rows.append(dict(dataset=ds,name=name,frac=cfg['frac'],T=cfg['threshold'] if cfg['method']=='two_stage' else '',
                    min_mean_recall_gap_pp=min(gaps),max_mean_recall_gap_pp=max(gaps)))
        if ds=='SIFT':
            previous=json.loads((ROOT/'V100/partition_opt/e2e/SIFT/full_scann/RESULT.json').read_text())
            refp={(p['batch'],p['top_c']):p['recall_at10'] for p in previous['points']}
            maxdrop=max(100*(refp[p['batch'],p['top_c']]-p['recall_at10']) for q in z['quality'] for p in q['points'])
            cv=max(q['clusters']['cluster_size_cv'] for q in z['quality']);mx=max(q['clusters']['max_cluster_size'] for q in z['quality'])
            emp=max(q['clusters']['empty_clusters'] for q in z['quality']);ts=[b['times']['total_partition_time'] for b in z['builds']]
            balance=cv<=previous['clusters']['cluster_size_cv'] and mx<=previous['clusters']['max_cluster_size'] and emp<=previous['clusters']['empty_clusters']
            gates.append(dict(name=name,time_mean=st.mean(ts),time_std=st.stdev(ts),time_cv=st.stdev(ts)/st.mean(ts),
                max_full_recall_drop_pp=maxdrop,worst_cv=cv,max_cluster=mx,empty=emp,
                recall_pass=maxdrop<=.15,balance_pass=balance,time_pass=st.mean(ts)<2,
                all_pass=maxdrop<=.15 and balance and st.mean(ts)<2))
    assert all(len(v)==1 for v in inputs.values())
    csvout('MEAN_CONTRASTS.csv',rows);csvout('QUALITY_SUMMARY.csv',by_budget);csvout('SIFT_GATES.csv',gates)
    fig,axes=plt.subplots(3,2,figsize=(14,13))
    colors=['#0072B2','#E69F00','#009E73','#CC79A7']
    for i,ds in enumerate(('SIFT','LAION','GIST')):
        batch=1000 if ds=='GIST' else 10000
        for j,frac in enumerate((.5,1.)):
            ax=axes[i,j]
            for tc,color in zip((32,48,64,96),colors):
                data=sorted([(float(p['name'].split('_t')[-1]),p['recall_mean']) for p in by_budget
                             if p['dataset']==ds and p['name'].startswith(f'cg3_f{frac:g}_') and p['batch']==batch and p['top_c']==tc])
                base=next(p['recall_mean'] for p in by_budget if p['dataset']==ds and p['name']==f'spherical_f{frac:g}' and p['batch']==batch and p['top_c']==tc)
                ax.plot(*zip(*data),'-o',color=color,label=f'CG3, top_c={tc}')
                ax.axhline(base,color=color,ls='--',alpha=.7,label=f'Spherical, top_c={tc}')
            ax.set_xscale('log');ax.set_xticks([.02,.05,.1,.2,.4,.6,.8],labels=['.02','.05','.1','.2','.4','.6','.8'])
            ax.set(title=f'{ds}, frac={frac:g}, queries={batch}',xlabel='T',ylabel='recall@10');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8,ncol=2);fig.tight_layout();fig.savefig(OUT/'T_EFFECT.png',dpi=160);plt.close(fig)
    old=json.loads((OUT/'SOURCE_LOCK.json').read_text())
    unchanged={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in old.items()}
    assert all(unchanged.values())
    gpu6='GPU-022330b5-aa0d-d332-e9b9-37000c182b19'
    monitors=[json.loads(l) for l in (OUT/'GPU_MONITOR.jsonl').read_text().splitlines()]
    max_processes=max(sum(gpu6 in line for line in m['processes'].splitlines()) for m in monitors)
    audit=dict(configurations=48,formal_builds=144,quality_points=sum(len(q['points']) for z in zz for q in z['quality']),
        common_input_hashes=True,common_initial_centers=True,fixed_rounds=True,source_unchanged=all(unchanged.values()),
        gpu_monitor_samples=len(monitors),gpu6_max_processes=max_processes,
        monitor_scope='sampling started during SIFT; does not cover queue startup',
        seed_scope='fixed seed100, not multi-seed validation')
    (OUT/'FINAL_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit))


if __name__=='__main__':main()
