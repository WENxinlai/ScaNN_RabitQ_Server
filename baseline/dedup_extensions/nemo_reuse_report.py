"""Audit cached-NeMo trials and plot four methods on SIFT or LAION."""
import csv
import gzip
import json
import numpy as np
from baseline.incremental_dedup.common import ROOT, metrics, sha_file, write_json
from baseline.dedup_extensions.nemo_reuse_suite import RUN, check, read
from pathlib import Path
import argparse


def table(path,rows):
    if not rows:path.write_text('');return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def main(partial=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator,LogFormatterMathtext
    lock=check();data=read(RUN/'DATA.json')
    assert sha_file(lock['historical_csv'])==lock['historical_csv_sha256']
    assert sha_file(RUN/'DATA.json')==lock['original_data_sha256']
    assert sha_file(data['reference_path'])==data['reference_sha256']
    reference=np.load(data['reference_path']);truths=reference['truth'];truths=truths[:,None] if truths.ndim==1 else truths
    query_ids=np.load(data['query_ids_path']) if 'query_ids_path' in data else np.arange(len(truths))
    base_ids=np.load(data['base_ids_path']) if 'base_ids_path' in data else np.arange(1000000)
    new=[];skips=[];audits=[];costs=[];sources=[]
    for k in lock['clusters']:
        folder=RUN/f'nemo_k{k}'
        if partial and (not (folder/'RESULTS.json').exists() or read(folder/'RESULTS.json')['status']!='complete'):continue
        state=read(folder/'RESULTS.json')
        assert state['status']=='complete' and state['static_cache_unchanged']
        assert {(c['batch'],c['tau']) for c in state['configs']}=={(b,t) for b in lock['batches'] for t in lock['taus']}
        assert len(state['configs'])==3*len(lock['taus'])
        prep=state['preparation'];assert prep['all_history_routing_matches_saved_labels']
        sources.append(dict(path=str(folder/'RESULTS.json'),sha256=sha_file(folder/'RESULTS.json'),preparation=prep))
        rss=[json.loads(x) for x in (folder/'RSS.jsonl').read_text().splitlines()]
        owners={state['pid']}|{int(pid) for sample in rss for pid in sample['processes']}
        gpu_peak=0;foreign=set()
        for line in (folder/'GPU.jsonl').read_text().splitlines():
            used=0
            for process in json.loads(line)['processes'].splitlines():
                p=[s.strip() for s in process.split(',')]
                if len(p)!=3 or p[0]!=lock['gpu_uuid']:continue
                if int(p[1]) in owners:used+=int(p[2].split()[0])*1024**2
                else:foreign.add(int(p[1]))
            gpu_peak=max(gpu_peak,used)
        costs.append(dict(clusters=k,initial_observed_s=prep['initial_observed_s'],
            official_kmeans_stage_s=prep['official_kmeans_stage_s'],static_layout_s=prep['static_layout_and_router_s'],
            cpu_sample_peak_bytes=max(s['rss_bytes'] for s in rss),gpu_sample_peak_bytes=gpu_peak,
            foreign_gpu_pids=','.join(map(str,sorted(foreign)))))
        for c in state['configs']:
            b=c['batch'];tau=c['tau'];truth=truths[:,lock['taus'].index(tau)]
            if c['status']=='insufficient_memory':
                assert not c['trials'];skips.append(dict(clusters=k,batch=b,tau=tau,**c['memory_preflight']));continue
            assert c['status']=='complete' and len(c['trials'])==7
            assert [t['rep'] for t in c['trials']]==list(range(-2,5))
            assert c['validation']['all_same_partition_decisions_match_fp64']
            for t in c['trials']:
                p=folder/t['flags_file'];assert sha_file(p)==t['flags_sha256']
                with gzip.open(p,'rt') as f:records=list(csv.DictReader(f))
                assert [int(r['query_row_id']) for r in records]==list(range(b))
                assert [int(r['query_original_id']) for r in records]==query_ids[:b].tolist()
                for r in records:
                    wi=int(r['witness_id']);assert wi==-1 or 0<=wi<len(base_ids)
                    assert int(r['witness_original_id'])==(int(base_ids[wi]) if wi>=0 else -1)
                reference=np.array([int(r['reference']) for r in records],dtype=bool)
                flags=np.array([int(r['delete']) for r in records],dtype=bool)
                assert np.array_equal(reference,truth[:b])
                for key,value in metrics(flags,reference).items():assert value==t[key]
                assert np.isclose(t['qps'],b/t['seconds'])
                audits.append(dict(clusters=k,batch=b,tau=tau,rep=t['rep'],path=str(p),sha256=sha_file(p),**metrics(flags,reference)))
            measured=[t for t in c['trials'] if not t['warmup']];tt=[t['seconds'] for t in measured]
            for key,value in [('median_s',np.median(tt)),('q1_s',np.quantile(tt,.25)),('q3_s',np.quantile(tt,.75))]:assert np.isclose(c[key],value)
            rr=[t['recall'] for t in measured];pp=[t['precision'] for t in measured]
            for key,value in [('recall',float(np.median(rr)) if None not in rr else None),
                ('recall_min',min(rr) if None not in rr else None),('recall_max',max(rr) if None not in rr else None),
                ('precision_min',min(pp) if None not in pp else None)]:assert c[key]==value
            assert c['precision_gate_pass']==all(p is not None and p>=lock['precision_gate'] for p in pp)
            assert np.isclose(c['qps'],b/c['median_s'])
            row=dict(method='nemo_cached',batch=b,knob=k,tau=tau,
                **{key:c[key] for key in ['median_s','q1_s','q3_s','qps','recall','recall_min','recall_max','precision_min','precision_gate_pass']},
                initial_observed_s=prep['initial_observed_s'],source=str(folder/'RESULTS.json'))
            new.append(row)
    if not partial:assert len(new)+len(skips)==lock['configurations_upper_bound']
    assert len(audits)==7*len(new)
    historical=ROOT/'V100/semantic_dedup_incremental'/('20261112_sift_four_latest_v1' if lock['dataset']=='SIFT' else '20261112_laion_image_dual_tau_v1')
    assert read(historical/('AUDIT.json' if lock['dataset']=='SIFT' else 'FINAL_AUDIT.json'))['status']=='passed'
    assert read(Path(lock['historical_run'])/'DATA.json')==data
    with (historical/'CONFIGURATIONS.csv').open() as f:old=list(csv.DictReader(f))
    rows=list(new)
    keys=['method','batch','knob','tau','median_s','q1_s','q3_s','qps','recall','recall_min','recall_max','precision_min','precision_gate_pass','initial_observed_s','source']
    for r in old:
        if lock['dataset']=='LAION':
            if r['method']=='semhash' and r['job']!='semhash_m4':continue
            r=dict(r,method={'semhash':'semhash_skip_m4','semdedup':'semdedup_reuse'}.get(r['method'],r['method']),
                   initial_observed_s=r['fresh_preparation_s'],source=str(historical/r['job']/'RESULTS.json'))
        row={key:r[key] for key in keys}
        for key in ['batch','knob']:row[key]=int(row[key])
        for key in ['tau','median_s','q1_s','q3_s','qps','recall','recall_min','recall_max','precision_min','initial_observed_s']:
            row[key]=float(row[key]) if row[key] not in ['', 'None'] else None
        row['precision_gate_pass']=row['precision_gate_pass']=='True'
        if row['method']!='nemo':rows.append(row)
    table(RUN/'NEW_CONFIGURATIONS.csv',new);table(RUN/'CONFIGURATIONS.csv',rows);table(RUN/'FLAGS_AUDIT.csv',audits)
    table(RUN/'MEMORY_COST.csv',costs);table(RUN/'MEMORY_SKIPS.csv',skips);write_json(RUN/'SOURCES_AND_PREPARATION.json',sources)
    methods=['ours','semhash_skip_m4','semdedup_reuse','nemo_cached']
    labels=dict(zip(methods,['Ours','semhash','semdedup','NeMo (cached S)']))
    colors=dict(zip(methods,['#0072B2','#009E73','#CC79A7','#D55E00']))
    targets=[]
    for tau,b in [(t,b) for t in lock['taus'] for b in lock['batches']]:
        for target in [.9,.95,.99]:
            for method in methods:
                choices=[r for r in rows if r['tau']==tau and r['batch']==b and r['method']==method and r['precision_gate_pass'] and r['recall_min'] is not None and r['recall_min']>=target]
                best=max(choices,key=lambda r:r['qps']) if choices else None
                targets.append(dict(method=method,batch=b,tau=tau,target=target,status='reached' if best else 'not_reached',
                    knob=best['knob'] if best else None,qps=best['qps'] if best else None,
                    recall=best['recall_min'] if best else None,precision=best['precision_min'] if best else None))
    table(RUN/'TARGETS.csv',targets)
    table(RUN/'CUMULATIVE_COST.csv',[dict(method=r['method'],batch=r['batch'],knob=r['knob'],tau=r['tau'],batches=n,
        initial_observed_s=r['initial_observed_s'],total_s=r['initial_observed_s']+n*r['median_s']) for r in rows for n in [1,10,100,1000]])
    for tau in lock['taus']:
        selected=methods
        filename='QPS_RECALL.png' if lock['dataset']=='SIFT' else f'QPS_RECALL_tau{round(tau*100)}.png'
        fig,axes=plt.subplots(1,3,figsize=(17,5.6))
        for ax,b in zip(axes,lock['batches']):
            for method in selected:
                pp=sorted([r for r in rows if r['tau']==tau and r['method']==method and r['batch']==b and r['recall'] is not None],key=lambda r:r['knob'],reverse=method in ['nemo','nemo_cached','semdedup_reuse'])
                for gate in [True,False]:
                    p=[r for r in pp if r['precision_gate_pass']==gate]
                    if not p:continue
                    x=np.array([r['recall'] for r in p]);y=np.array([r['qps'] for r in p])
                    ax.errorbar(x,y,xerr=[x-[r['recall_min'] for r in p],np.array([r['recall_max'] for r in p])-x],
                        yerr=[y-[b/r['q3_s'] for r in p],np.array([b/r['q1_s'] for r in p])-y],
                        marker='o' if gate else 'x',markersize=4,capsize=2,color=colors[method],
                        linestyle=('--' if method=='nemo' else '-') if gate else 'none',label=labels[method]+('' if gate else ' (precision unmet)'))
            ax.set_title(f"{lock['dataset']} | S={'1M' if lock['dataset']=='SIFT' else '900K'} | Q={b:,} | tau={tau:g}");ax.set_xlabel('Query-level duplicate recall');ax.set_ylabel('QPS')
            ax.set_xlim(0,1.025);ax.set_yscale('log');ax.yaxis.set_major_locator(LogLocator(base=10));ax.yaxis.set_major_formatter(LogFormatterMathtext());ax.grid(alpha=.18)
        h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=4,frameon=False)
        fig.text(.5,.87,('PARTIAL: ' if partial else '')+f"NeMo {len(new)} measured configurations / {lock['configurations_upper_bound']} planned; {len(skips)} memory skips",ha='center',fontsize=11)
        fig.text(.5,.055,'SemHash: skip exact, M=4, CPU. SemDeDup / NeMo: cached S, official within-cluster comparison, Q-Q decision mask.',ha='center',fontsize=9)
        fig.text(.5,.02,'Host Q to host flags; initial preparation separate; 5 measured trials; time IQR / recall range. All markers measured, no smoothing.',ha='center',fontsize=9)
        fig.tight_layout(rect=[0,.1,1,.84]);fig.savefig(RUN/filename,dpi=180);plt.close(fig)
        snapshots=RUN/'plot_snapshots';snapshots.mkdir(exist_ok=True)
        snapshot=snapshots/f'c{len(new):03d}_s{len(skips):03d}_{filename}'
        if not snapshot.exists():snapshot.write_bytes((RUN/filename).read_bytes())
    write_json(RUN/('PARTIAL_AUDIT.json' if partial else 'FINAL_AUDIT.json'),dict(status='partial_passed' if partial else 'passed',new_configs=len(new),new_trials=len(audits),memory_skipped=len(skips),
        all_flags_recomputed=True,same_partition_fp64_verified=True,historical_configs=len(old),
        historical_csv=str(historical/'CONFIGURATIONS.csv'),historical_sha256=sha_file(historical/'CONFIGURATIONS.csv'),
        foreign_gpu_pids={r['clusters']:r['foreign_gpu_pids'] for r in costs if r['foreign_gpu_pids']},
        note='RSS includes build/validation; sampled GPU memory can miss peaks; stage I/O and native matrix blocks are preserved as documented'))
    (RUN/'RESULTS_SUMMARY.md').write_text(f"# {lock['dataset']} NeMo固定历史复用结果（{'部分' if partial else '完整'}）\n\n"
        f'完成{len(new)}配置/{len(audits)}次含预热调用；显存预检跳过{len(skips)}配置。逐条删除标记和共同参考核验通过。\n\n'
        'QPS_RECALL图汇总Ours、SemHash skip exact/M4、cached SemDeDup与新cached NeMo四方法；历史完整NeMo保留在原目录。部分结果图只显示已经完成并通过审计的NeMo配置。\n\n'
        '新版本使用官方S-only KMeans构建、恢复cuML predict、缓存按source/id排序的CPU历史分区，直接调用原官方分块核和既有Q来源屏蔽。每批不再启动Ray流程或序列化历史parquet；这些变化与聚类复用共同构成此适配，速度差不能全部归因于聚类单项。官方核仍执行S-S和Q-Q矩阵计算，Q-Q不会影响删除。\n\n'
        'NeMo为原L2 KMeans分簇，SemDeDup为球面KMeans；同K不保证相同分区。K改变时独立构建S索引，跨批复用。构建单次观察/累计成本估算见SOURCES_AND_PREPARATION.json及CUMULATIVE_COST.csv。\n\n'
        'TARGETS.csv以每次正式重复均达到召回目标且精确率满足99.9%筛选最快实测配置；未达记录not_reached。历史结果来自不同轮次，无同轮配对显著性检验。\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--partial',action='store_true');main(parser.parse_args().partial)
