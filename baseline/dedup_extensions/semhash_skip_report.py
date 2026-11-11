"""Audit new retest decisions and compare with unchanged historical Ours."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator,LogFormatterMathtext
from baseline.incremental_dedup.common import metrics,sha_file,write_json
from baseline.incremental_dedup.report_formal import table_csv

LABELS={'ours':'Ours','semdedup_reuse':'SemDeDup (cached S)',
        'semhash_m4':'SemHash (M=4, CPU)','semhash_m8':'SemHash (M=8, CPU)','semhash_m16':'SemHash (M=16, CPU)'}
COLORS={'ours':'#0072B2','semdedup_reuse':'#CC79A7','semhash_m4':'#009E73','semhash_m8':'#E69F00','semhash_m16':'#56B4E9'}

for degree in [4,8,16]:
    LABELS[f'semhash_skip_m{degree}']=f'SemHash skip exact (M={degree}, CPU)'
    LABELS[f'semhash_m{degree}']=f'SemHash original (M={degree}, CPU)'
    COLORS[f'semhash_skip_m{degree}']=COLORS[f'semhash_m{degree}']


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();run=a.run
    lock=json.loads((run/'LOCK.json').read_text());data=json.loads((run/'DATA.json').read_text())
    assert sha_file(data['reference_path'])==data['reference_sha256']
    truth=np.load(data['reference_path'])['truth']
    for path,digest in lock['source_sha256'].items():assert sha_file(path)==digest,path
    for path,digest in lock['history_sha256'].items():assert sha_file(path)==digest,path
    previous=Path(lock['previous_run'])
    assert json.loads((previous/'FINAL_AUDIT.json').read_text())['status']=='passed'
    assert sha_file(previous/'ours/RESULTS.json')==lock['ours_results_sha256']
    assert json.loads((previous/'DATA.json').read_text())==data
    entries=[(run/job['name'],job['name'] if job['method']=='semhash' else 'semdedup_reuse',job['parameter']) for job in lock['jobs']]
    entries.append((previous/'ours','ours',2000))
    rows=[];audits=[];memory=[];sources=[]
    for folder,method,index_parameter in entries:
        state=json.loads((folder/'RESULTS.json').read_text());assert state['status']=='complete'
        expected_lock=previous/'LOCK.json' if method=='ours' else run/'LOCK.json'
        assert state['lock_sha256']==sha_file(expected_lock)
        if method=='semdedup_reuse':assert state['all_batches_static_cache_unchanged']
        if method.startswith('semhash'):assert state['preparation']['connectivity']==index_parameter
        prep=state['preparation']
        initial=prep['host_data_load_s']+prep['build_s']
        if method=='ours':initial+=prep['init_including_import_jit_upload_s']+prep['static_context_s']
        sources.append(dict(method=method,index_parameter=index_parameter,path=str(folder/'RESULTS.json'),
            sha256=sha_file(folder/'RESULTS.json'),preparation=prep))
        rss=[json.loads(x) for x in (folder/'RSS.jsonl').read_text().splitlines()]
        owners={state['pid']}
        for sample in rss:owners.update(int(pid) for pid in sample['processes'])
        gpu_peak=0;foreign=set()
        for line in (folder/'GPU.jsonl').read_text().splitlines():
            total=0
            for item in json.loads(line)['processes'].splitlines():
                parts=[x.strip() for x in item.split(',')]
                if len(parts)!=3 or parts[0]!=lock['gpu_uuid']:continue
                pid=int(parts[1])
                if pid in owners:total+=int(parts[2].split()[0])*(1<<20)
                elif not method.startswith('semhash'):foreign.add(pid)
            gpu_peak=max(gpu_peak,total)
        assert not foreign,(method,foreign)
        memory.append(dict(method=method,index_parameter=index_parameter,initial_observed_s=initial,
            cpu_process_tree_sample_peak_bytes=max(s['rss_bytes'] for s in rss),gpu_process_sample_peak_bytes=gpu_peak,
            original_vectors_bytes=prep.get('original_vectors_bytes',prep.get('original_vectors_host_bytes',0)),
            partition_vectors_bytes=prep.get('partition_vectors_bytes',0),index_bytes=prep.get('index_bytes',0)))
        for config in state['configs']:
            b=config['batch'];k=config['knob']
            assert config['status']=='complete' and len(config['trials'])==7
            assert sorted(t['rep'] for t in config['trials'])==list(range(-2,5))
            for trial in config['trials']:
                file=folder/f'b{b}_k{k}_r{trial["rep"]}.csv'
                with file.open() as stream:records=list(csv.DictReader(stream))
                assert [int(r['query_row_id']) for r in records]==list(range(b))
                pred=np.array([int(r['delete']) for r in records],dtype=bool)
                ref=np.array([int(r['reference']) for r in records],dtype=bool)
                assert np.array_equal(ref,truth[:b])
                if method.startswith('semhash_skip'):
                    native_file=folder/f'b{b}_k{k}_native_check.csv'
                    with native_file.open() as f:native=list(csv.DictReader(f))
                    assert records==native,'Same-graph native and skip outputs differ'
                    assert trial['audit']['same_graph_original_flags_equal']
                    assert trial['audit']['witness_ids_equal'] and trial['audit']['exact_scores_equal']
                for key,value in metrics(pred,ref).items():assert value==trial[key]
                assert np.isclose(trial['qps'],b/trial['seconds'])
                audits.append(dict(method=method,index_parameter=index_parameter,batch=b,knob=k,
                    rep=trial['rep'],path=str(file),sha256=sha_file(file)))
            timed=[t for t in config['trials'] if not t['warmup']];assert len(timed)==5
            times=[t['seconds'] for t in timed]
            computed=dict(median_s=float(np.median(times)),q1_s=float(np.quantile(times,.25)),
                q3_s=float(np.quantile(times,.75)),qps=b/float(np.median(times)),
                recall=float(np.median([t['recall'] for t in timed])),recall_min=min(t['recall'] for t in timed),
                recall_max=max(t['recall'] for t in timed),precision_min=min(t['precision'] for t in timed))
            for key,value in computed.items():assert np.isclose(config[key],value),(method,b,k,key)
            gate=computed['precision_min']>=lock['precision_gate'];assert gate==config['precision_gate_pass']
            rows.append(dict(method=method,index_parameter=index_parameter,batch=b,knob=k,tau=lock['tau'],
                precision_gate_pass=gate,initial_observed_s=initial,**computed))
    assert len(rows)==66 and len(audits)==462
    history=Path(lock['comparison_run'])
    assert json.loads((history/'FINAL_AUDIT.json').read_text())['status']=='passed'
    assert json.loads((history/'DATA.json').read_text())==data
    with (history/'CONFIGURATIONS.csv').open() as f:historical=list(csv.DictReader(f))
    for r in historical:
        if r['method']=='ours':continue
        for key in ['index_parameter','batch','knob']:r[key]=int(r[key])
        for key in ['tau','initial_observed_s','median_s','q1_s','q3_s','qps','recall','recall_min','recall_max','precision_min']:r[key]=float(r[key])
        r['precision_gate_pass']=r['precision_gate_pass']=='True'
        rows.append(r)
    assert len(rows)==135
    sources.append(dict(historical_comparison=str(history/'CONFIGURATIONS.csv'),sha256=sha_file(history/'CONFIGURATIONS.csv'),
        note='69 previously audited points: original SemHash45 and cached SemDeDup24; no new timing'))
    table_csv(run/'CONFIGURATIONS.csv',rows);table_csv(run/'FLAGS_AUDIT.csv',audits)
    table_csv(run/'MEMORY_COST.csv',memory);write_json(run/'SOURCES_AND_PREPARATION.json',sources)
    cumulative=[dict(method=r['method'],index_parameter=r['index_parameter'],batch=r['batch'],knob=r['knob'],
        batches=n,initial_observed_s=r['initial_observed_s'],cumulative_s=r['initial_observed_s']+n*r['median_s']) for r in rows for n in [1,5,10]]
    table_csv(run/'CUMULATIVE_COST.csv',cumulative)
    targets=[]
    for b in lock['batches']:
        for target in [.9,.95,.99]:
            for method in LABELS:
                choices=[r for r in rows if r['method']==method and r['batch']==b and r['precision_gate_pass'] and r['recall_min']>=target]
                best=max(choices,key=lambda r:r['qps']) if choices else None
                targets.append(dict(method=method,batch=b,target=target,status='reached' if best else 'not_reached',
                    index_parameter=best['index_parameter'] if best else None,knob=best['knob'] if best else None,
                    recall_min=best['recall_min'] if best else None,precision_min=best['precision_min'] if best else None,
                    qps=best['qps'] if best else None))
    table_csv(run/'TARGETS.csv',targets)
    fig,axes=plt.subplots(1,3,figsize=(16,5.8))
    for ax,b in zip(axes,lock['batches']):
        for method in LABELS:
            pts=sorted([r for r in rows if r['method']==method and r['batch']==b],key=lambda r:r['recall'])
            for valid in [True,False]:
                pp=[r for r in pts if r['precision_gate_pass']==valid]
                if not pp:continue
                x=np.array([r['recall'] for r in pp]);y=np.array([r['qps'] for r in pp])
                ax.errorbar(x,y,xerr=[x-np.array([r['recall_min'] for r in pp]),np.array([r['recall_max'] for r in pp])-x],
                    yerr=[y-np.array([b/r['q3_s'] for r in pp]),np.array([b/r['q1_s'] for r in pp])-y],
                    color=COLORS[method],marker='o' if valid else 'x',linestyle=('--' if method.startswith('semhash_m') else '-') if valid else 'none',capsize=2,markersize=4,
                    label=LABELS[method]+('' if valid else ' (precision gate unmet)'))
        ax.set_title(f'SIFT | S=1M | Q={b:,} | tau=0.95');ax.set_xlabel('Query-level duplicate recall');ax.set_ylabel('QPS')
        ax.set_xlim(-.02,1.02);ax.set_yscale('log',base=10)
        ax.yaxis.set_major_locator(LogLocator(base=10,subs=(1.,)));ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
        ax.grid(alpha=.18)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.94),ncol=4,fontsize=8,frameon=False)
    fig.suptitle('Fixed-history deduplication | SemHash skip record exact matching')
    fig.text(.5,.025,'Host FP32 Q to host flags; 5 timed trials; time IQR / recall range. Initial preparation separate. Precision gate 99.9%.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.055,1,.84]);fig.savefig(run/'QPS_RECALL.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(16,5.8))
    for ax,b in zip(axes,lock['batches']):
        for method in [m for m in LABELS if m.startswith('semhash')]:
            pp=sorted([r for r in rows if r['method']==method and r['batch']==b and r['precision_gate_pass']],key=lambda r:r['recall'])
            y=np.array([r['qps'] for r in pp])
            ax.errorbar([r['recall'] for r in pp],y,
                yerr=[y-np.array([b/r['q3_s'] for r in pp]),np.array([b/r['q1_s'] for r in pp])-y],
                color=COLORS[method],linestyle='-' if 'skip' in method else '--',marker='o',ms=4,capsize=2,label=LABELS[method])
        ax.set_title(f'SIFT | Q={b:,} | tau=0.95');ax.set_xlabel('Query-level duplicate recall');ax.set_ylabel('QPS')
        ax.set_yscale('log');ax.yaxis.set_major_locator(LogLocator(base=10,subs=(1.,)));ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
        ax.set_xlim(.9,1.005);ax.grid(alpha=.18)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.95),ncol=3,fontsize=9,frameon=False)
    fig.suptitle('SemHash | solid: skip exact matching | dashed: original API (previous run)')
    fig.text(.5,.02,'Same SIFT inputs and threshold; full host-to-host output; initial preparation separate; 5 measured trials, time IQR.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.05,1,.82]);fig.savefig(run/'SEMHASH_ABLATION.png',dpi=180);plt.close(fig)
    lines=['# SIFT SemHash 跳过记录完全匹配','','45个新配置/315次含预热运行完成；逐配置和同一图上的原版调用比较flags/witness/scores。叠加历史Ours21、原版SemHash45、SemDeDup24，共135点。',
        '查询级删除召回，tau=.95；主存Q至主存完整删除标记，构建单列。',
        '唯一消融是跳过每批记录完全匹配。实例绑定原deduplicate字节码的私有globals副本，只替换remove_exact_duplicates为透传；安装包、全局函数及其他流程不变。',
        '每M新建同参数图，预热前在同图调用原版作正确性核验，不把该单次调用计为原版性能重测。候选100→1000、BF16图、FP32复算、完整主存输出全部保留。',
        '原版SemHash、Ours和SemDeDup均为此前实测；新图不保证和旧图逐条近邻一致，跨轮速度差没有同轮配对重复统计。SemHash使用CPU8核。',
        'CPU进程树RSS可能重复计算共享页，CPU/GPU采样会漏瞬时峰值；构建单次观察值，累计成本为重复同类批次估算。','',
        '|方法|Q|目标|状态|索引参数|搜索参数|最小实测召回|QPS|','|---|---:|---:|---|---:|---:|---:|---:|']
    for t in targets:lines.append(f"|{t['method']}|{t['batch']}|{t['target']}|{t['status']}|{t['index_parameter']}|{t['knob']}|{t['recall_min']}|{t['qps']}|")
    (run/'REPORT.md').write_text('\n'.join(lines)+'\n')
    write_json(run/'FINAL_AUDIT.json',dict(status='passed',new_configs=45,new_trials=315,historical_points=90,same_graph_original_outputs_equal=True,
        reused_ours_configs=21,reused_ours_trials=147,all_saved_flags_recomputed=True,
        gpu_ownership_verified=True,installed_semhash_unchanged=True,figure_sha256=sha_file(run/'QPS_RECALL.png')))


if __name__=='__main__':main()
