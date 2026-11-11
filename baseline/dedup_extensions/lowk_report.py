"""Audit the unchanged native low-K sweep, including explicit memory skips."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogFormatterMathtext
from baseline.incremental_dedup.common import metrics, sha_file, write_json
from baseline.incremental_dedup.report_formal import table_csv


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);run=p.parse_args().run
    lock=json.loads((run/'LOCK.json').read_text());data=json.loads((run/'DATA.json').read_text())
    for path,digest in lock['source_sha256'].items():assert sha_file(path)==digest,path
    for path,digest in lock['history_sha256'].items():assert sha_file(path)==digest,path
    assert sha_file(data['reference_path'])==data['reference_sha256']
    truth=np.load(data['reference_path'])['truth']
    previous=Path(lock['reuse_run'])
    assert json.loads((previous/'FINAL_AUDIT.json').read_text())['status']=='passed'
    assert json.loads((previous/'DATA.json').read_text())==data
    rows=[];skips=[];audits=[];memory=[];sources=[]
    for job in lock['jobs']:
        folder=run/job['name'];state=json.loads((folder/'RESULTS.json').read_text())
        assert state['status']=='complete' and state['all_batches_static_cache_unchanged']
        assert state['lock_sha256']==sha_file(run/'LOCK.json') and len(state['configs'])==3
        prep=state['preparation'];initial=prep['host_data_load_s']+prep['build_s']
        rss=[json.loads(x) for x in (folder/'RSS.jsonl').read_text().splitlines()]
        owners={state['pid']}
        for sample in rss:owners.update(int(pid) for pid in sample['processes'])
        peak=0;foreign=set()
        for line in (folder/'GPU.jsonl').read_text().splitlines():
            total=0
            for item in json.loads(line)['processes'].splitlines():
                parts=[x.strip() for x in item.split(',')]
                if len(parts)!=3 or parts[0]!=lock['gpu_uuid']:continue
                pid=int(parts[1])
                if pid not in owners:foreign.add(pid)
                else:total+=int(parts[2].split()[0])*(1<<20)
            peak=max(peak,total)
        assert not foreign,(job,foreign)
        memory.append(dict(K=job['parameter'],initial_observed_s=initial,
            cpu_process_tree_sample_peak_bytes=max(x['rss_bytes'] for x in rss),gpu_process_sample_peak_bytes=peak))
        sources.append(dict(path=str(folder/'RESULTS.json'),sha256=sha_file(folder/'RESULTS.json'),preparation=prep))
        for config in state['configs']:
            b=config['batch'];k=config['knob'];guard=config['memory_preflight']
            assert sum(guard['history_cluster_sizes'])==lock['history']
            assert sum(guard['query_cluster_counts'])==b
            from baseline.dedup_extensions.lowk_guard import estimate
            recomputed=estimate(np.array(guard['history_cluster_sizes']),np.array(guard['query_cluster_counts']),128,guard['free_bytes'],lock['gpu_reserve_bytes'])
            for key,value in recomputed.items():assert guard[key]==value,(key,value,guard[key])
            if config['status']=='insufficient_memory':
                assert not guard['fits'] and not config['trials']
                skips.append(dict(K=k,batch=b,status='insufficient_memory',max_combined_cluster=guard['max_combined_cluster'],
                    two_dense_matrices_bytes=guard['two_dense_matrices_bytes'],required_bytes=guard['required_bytes'],
                    free_bytes=guard['free_bytes'],reason='conservative preflight; no query timing or recall measured'))
                continue
            assert config['status']=='complete' and guard['fits']
            assert config['workload']['dense_matrix_entries']==guard['dense_matrix_entries']
            assert config['validation']['all_same_partition_decisions_match_fp64']
            assert config['validation']['static_cache_unchanged']
            assert sorted(t['rep'] for t in config['trials'])==list(range(-2,5))
            for trial in config['trials']:
                path=folder/f'b{b}_k{k}_r{trial["rep"]}.csv'
                with path.open() as f:records=list(csv.DictReader(f))
                assert [int(r['query_row_id']) for r in records]==list(range(b))
                pred=np.array([int(r['delete']) for r in records],dtype=bool)
                ref=np.array([int(r['reference']) for r in records],dtype=bool)
                assert np.array_equal(ref,truth[:b])
                for key,value in metrics(pred,ref).items():assert trial[key]==value
                assert trial['warmup']==(trial['rep']<0)
                assert np.isclose(trial['qps'],b/trial['seconds'])
                audits.append(dict(K=k,batch=b,rep=trial['rep'],path=str(path),sha256=sha_file(path)))
            measured=[t for t in config['trials'] if not t['warmup']];times=[t['seconds'] for t in measured]
            computed=dict(median_s=float(np.median(times)),q1_s=float(np.quantile(times,.25)),q3_s=float(np.quantile(times,.75)),
                qps=b/float(np.median(times)),recall=float(np.median([t['recall'] for t in measured])),
                recall_min=min(t['recall'] for t in measured),recall_max=max(t['recall'] for t in measured),
                precision_min=min(t['precision'] for t in measured))
            for key,value in computed.items():assert np.isclose(value,config[key]),key
            gate=computed['precision_min']>=lock['precision_gate'];assert gate==config['precision_gate_pass']
            rows.append(dict(method='semdedup_reuse',index_parameter=k,batch=b,knob=k,tau=lock['tau'],
                precision_gate_pass=gate,initial_observed_s=initial,**computed))
    assert len(rows)+len(skips)==27 and len(audits)==len(rows)*7
    table_csv(run/'NEW_CONFIGURATIONS.csv',rows);table_csv(run/'MEMORY_SKIPS.csv',skips)
    table_csv(run/'FLAGS_AUDIT.csv',audits);table_csv(run/'MEMORY_COST.csv',memory)
    write_json(run/'SOURCES_AND_PREPARATION.json',sources)
    with (previous/'CONFIGURATIONS.csv').open() as f:old=list(csv.DictReader(f))
    for r in old:
        for key in ['index_parameter','batch','knob']:r[key]=int(r[key])
        for key in ['tau','initial_observed_s','median_s','q1_s','q3_s','qps','recall','recall_min','recall_max','precision_min']:r[key]=float(r[key])
        r['precision_gate_pass']=r['precision_gate_pass']=='True'
    combined=old+rows;table_csv(run/'CONFIGURATIONS.csv',combined)
    cumulative=[dict(K=r['knob'],batch=r['batch'],batches=n,initial_observed_s=r['initial_observed_s'],
        cumulative_s=r['initial_observed_s']+n*r['median_s']) for r in combined if r['method']=='semdedup_reuse' for n in [1,5,10]]
    table_csv(run/'CUMULATIVE_COST.csv',cumulative)
    targets=[]
    for b in lock['batches']:
        for target in [.9,.95,.99]:
            pts=[r for r in combined if r['method']=='semdedup_reuse' and r['batch']==b and r['precision_gate_pass'] and r['recall_min']>=target]
            best=max(pts,key=lambda r:r['qps']) if pts else None
            targets.append(dict(batch=b,target=target,status='reached' if best else 'not_reached',K=best['knob'] if best else None,
                qps=best['qps'] if best else None,recall_min=best['recall_min'] if best else None,precision_min=best['precision_min'] if best else None))
    table_csv(run/'TARGETS.csv',targets)
    from baseline.dedup_extensions.retest_report import LABELS,COLORS
    for detailed in [True,False]:
        fig,axes=plt.subplots(1,3,figsize=(17,6))
        methods=['semdedup_reuse'] if detailed else list(LABELS)
        for ax,b in zip(axes,lock['batches']):
            for method in methods:
                pts=sorted([r for r in combined if r['method']==method and r['batch']==b],key=lambda r:r['recall'])
                for gate in [True,False]:
                    pp=[r for r in pts if r['precision_gate_pass']==gate]
                    if not pp:continue
                    y=np.array([r['qps'] for r in pp])
                    label='Ours' if method=='ours' else LABELS[method]
                    ax.errorbar([r['recall'] for r in pp],y,yerr=[y-np.array([b/r['q3_s'] for r in pp]),np.array([b/r['q1_s'] for r in pp])-y],
                        color=COLORS[method],marker='o' if gate else 'x',linestyle='-' if gate else 'none',capsize=2,ms=4,
                        label=label+('' if gate else ' (precision gate unmet)'))
                    if detailed:
                        for r in pp:ax.annotate(f"K={r['knob']}",(r['recall'],r['qps']),xytext=(4,5),textcoords='offset points',fontsize=8)
            ax.set_title(f'SIFT | S=1M | Q={b:,} | tau=0.95');ax.set_xlabel('Query-level duplicate recall');ax.set_ylabel('QPS')
            ax.set_yscale('log');ax.yaxis.set_major_locator(LogLocator(base=10,subs=(1.,)));ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
            ax.grid(alpha=.18);ax.set_xlim(0,1.02)
            ax.text(.02,.02,'VRAM preflight skips: '+', '.join(str(s['K']) for s in skips if s['batch']==b),transform=ax.transAxes,fontsize=8)
        handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.95),ncol=3,frameon=False)
        fig.suptitle('Native cached SemDeDup: lower cluster counts')
        fig.text(.5,.02,'Host Q to host flags; 5 measured trials, time IQR; preparation separate. K>=500 and other methods reused from prior run.',ha='center',fontsize=9)
        fig.tight_layout(rect=[0,.05,1,.85]);fig.savefig(run/('SEMDEDUP_LOW_K.png' if detailed else 'QPS_RECALL.png'),dpi=180);plt.close(fig)
    lines=['# SemDeDup 小簇数扩展结果','',f'新配置已测 {len(rows)}，显存预检跳过 {len(skips)}；共27档。',
        '沿用原完整矩阵实现及既有Q–S适配，未引入分块；各K独立建S索引后复用。',
        '历史K≥500及其他方法只读复用；时间IQR，质量门槛99.9%，未达标点单独显示。',
        '显存不足为实际簇大小与可用显存的保守预检结论，未强行分配；没有测量的配置不提供QPS或召回推测。',
        '初始准备为单次观察；累计成本为初始+批数×中位时间估算。CPU RSS可能重复共享页；GPU/CPU采样可能漏峰值。','',
        '|K|Q|中位秒|QPS|召回率|最低精确率|','|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"|{r['knob']}|{r['batch']}|{r['median_s']:.6f}|{r['qps']:.2f}|{r['recall']:.6f}|{r['precision_min']:.6f}|")
    lines+=['','跳过配置见 MEMORY_SKIPS.csv；所有实测标记见 FLAGS_AUDIT.csv，目标门槛见 TARGETS.csv。']
    (run/'REPORT.md').write_text('\n'.join(lines)+'\n')
    write_json(run/'FINAL_AUDIT.json',dict(status='passed',new_configs=len(rows),new_trials=len(audits),memory_skips=len(skips),
        all_saved_flags_recomputed=True,gpu_ownership_verified=True,baseline_implementation_unchanged=True,
        figure_sha256=sha_file(run/'QPS_RECALL.png')))


if __name__=='__main__':main()
