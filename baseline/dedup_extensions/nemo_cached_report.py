"""Audit cached-NeMo trials and compare with immutable SIFT baselines."""
import csv
import gzip
import json
import numpy as np
from baseline.incremental_dedup.common import ROOT, metrics, sha_file, write_json
from baseline.dedup_extensions.nemo_cached_run import RUN, check, read


def table(path,rows):
    if not rows:path.write_text('');return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator,LogFormatterMathtext
    lock=check();data=read(RUN/'DATA.json')
    assert sha_file(data['reference_path'])==data['reference_sha256']
    truth=np.load(data['reference_path'])['truth'];new=[];skips=[];audits=[];costs=[];sources=[]
    for k in lock['clusters']:
        folder=RUN/f'nemo_k{k}';state=read(folder/'RESULTS.json')
        assert state['status']=='complete' and state['static_cache_unchanged']
        assert {c['batch'] for c in state['configs']}==set(lock['batches']) and len(state['configs'])==3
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
            b=c['batch']
            if c['status']=='insufficient_memory':
                assert not c['trials'];skips.append(dict(clusters=k,batch=b,**c['memory_preflight']));continue
            assert c['status']=='complete' and len(c['trials'])==7
            assert [t['rep'] for t in c['trials']]==list(range(-2,5))
            assert c['validation']['all_same_partition_decisions_match_fp64']
            for t in c['trials']:
                p=folder/t['flags_file'];assert sha_file(p)==t['flags_sha256']
                with gzip.open(p,'rt') as f:records=list(csv.DictReader(f))
                assert [int(r['query_row_id']) for r in records]==list(range(b))
                reference=np.array([int(r['reference']) for r in records],dtype=bool)
                flags=np.array([int(r['delete']) for r in records],dtype=bool)
                assert np.array_equal(reference,truth[:b])
                for key,value in metrics(flags,reference).items():assert value==t[key]
                assert np.isclose(t['qps'],b/t['seconds'])
                audits.append(dict(clusters=k,batch=b,rep=t['rep'],path=str(p),sha256=sha_file(p),**metrics(flags,reference)))
            measured=[t for t in c['trials'] if not t['warmup']];tt=[t['seconds'] for t in measured]
            for key,value in [('median_s',np.median(tt)),('q1_s',np.quantile(tt,.25)),('q3_s',np.quantile(tt,.75))]:assert np.isclose(c[key],value)
            row=dict(method='nemo_cached',batch=b,knob=k,tau=.95,
                **{key:c[key] for key in ['median_s','q1_s','q3_s','qps','recall','recall_min','recall_max','precision_min','precision_gate_pass']},
                initial_observed_s=prep['initial_observed_s'],source=str(folder/'RESULTS.json'))
            new.append(row)
    assert len(new)+len(skips)==42 and len(audits)==7*len(new)
    historical=ROOT/'V100/semantic_dedup_incremental/20261112_sift_four_latest_v1'
    assert read(historical/'AUDIT.json')['status']=='passed'
    assert read(ROOT/'V100/semantic_dedup_incremental/20261111_sift_four_methods_v1/DATA.json')==data
    with (historical/'CONFIGURATIONS.csv').open() as f:old=list(csv.DictReader(f))
    rows=list(new)
    for r in old:
        row={key:r[key] for key in new[0]}
        for key in ['batch','knob']:row[key]=int(row[key])
        for key in ['tau','median_s','q1_s','q3_s','qps','recall','recall_min','recall_max','precision_min','initial_observed_s']:row[key]=float(row[key])
        row['precision_gate_pass']=row['precision_gate_pass']=='True';rows.append(row)
    table(RUN/'NEW_CONFIGURATIONS.csv',new);table(RUN/'CONFIGURATIONS.csv',rows);table(RUN/'FLAGS_AUDIT.csv',audits)
    table(RUN/'MEMORY_COST.csv',costs);table(RUN/'MEMORY_SKIPS.csv',skips);write_json(RUN/'SOURCES_AND_PREPARATION.json',sources)
    methods=['ours','semhash_skip_m4','semdedup_reuse','nemo_cached','nemo']
    labels=dict(zip(methods,['Ours','SemHash skip exact (M=4, CPU)','SemDeDup (cached S)','NeMo (cached S)','NeMo (recluster S+Q)']))
    colors=dict(zip(methods,['#0072B2','#009E73','#CC79A7','#D55E00','#888888']))
    targets=[]
    for b in lock['batches']:
        for target in [.9,.95,.99]:
            for method in methods:
                choices=[r for r in rows if r['batch']==b and r['method']==method and r['precision_gate_pass'] and r['recall_min'] is not None and r['recall_min']>=target]
                best=max(choices,key=lambda r:r['qps']) if choices else None
                targets.append(dict(method=method,batch=b,target=target,status='reached' if best else 'not_reached',
                    knob=best['knob'] if best else None,qps=best['qps'] if best else None,
                    recall=best['recall_min'] if best else None,precision=best['precision_min'] if best else None))
    table(RUN/'TARGETS.csv',targets)
    table(RUN/'CUMULATIVE_COST.csv',[dict(method=r['method'],batch=r['batch'],knob=r['knob'],batches=n,
        initial_observed_s=r['initial_observed_s'],total_s=r['initial_observed_s']+n*r['median_s']) for r in rows for n in [1,10,100,1000]])
    for filename,selected in [('QPS_RECALL.png',methods),('NEMO_REUSE_COMPARISON.png',['nemo_cached','nemo'])]:
        fig,axes=plt.subplots(1,3,figsize=(17,5.6))
        for ax,b in zip(axes,lock['batches']):
            for method in selected:
                pp=sorted([r for r in rows if r['method']==method and r['batch']==b and r['recall'] is not None],key=lambda r:r['knob'],reverse=method in ['nemo','nemo_cached','semdedup_reuse'])
                for gate in [True,False]:
                    p=[r for r in pp if r['precision_gate_pass']==gate]
                    if not p:continue
                    x=np.array([r['recall'] for r in p]);y=np.array([r['qps'] for r in p])
                    ax.errorbar(x,y,xerr=[x-[r['recall_min'] for r in p],np.array([r['recall_max'] for r in p])-x],
                        yerr=[y-[b/r['q3_s'] for r in p],np.array([b/r['q1_s'] for r in p])-y],
                        marker='o' if gate else 'x',markersize=4,capsize=2,color=colors[method],
                        linestyle=('--' if method=='nemo' else '-') if gate else 'none',label=labels[method]+('' if gate else ' (precision unmet)'))
            ax.set_title(f'SIFT | S=1M | Q={b:,} | tau=0.95');ax.set_xlabel('Query-level duplicate recall');ax.set_ylabel('QPS')
            ax.set_xlim(0,1.025);ax.set_yscale('log');ax.yaxis.set_major_locator(LogLocator(base=10));ax.yaxis.set_major_formatter(LogFormatterMathtext());ax.grid(alpha=.18)
        h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=3,frameon=False)
        fig.text(.5,.055,'NeMo cached S: official S-only KMeans, fixed cuML routing, official batched within-cluster comparison; Q-Q decision mask retained.',ha='center',fontsize=9)
        fig.text(.5,.02,'Host Q to host flags; initial preparation separate; 5 measured trials; time IQR / recall range. All markers measured, no smoothing.',ha='center',fontsize=9)
        fig.tight_layout(rect=[0,.1,1,.84]);fig.savefig(RUN/filename,dpi=180);plt.close(fig)
    write_json(RUN/'FINAL_AUDIT.json',dict(status='passed',new_configs=len(new),new_trials=len(audits),memory_skipped=len(skips),
        all_flags_recomputed=True,same_partition_fp64_verified=True,historical_configs=len(old),
        historical_csv=str(historical/'CONFIGURATIONS.csv'),historical_sha256=sha_file(historical/'CONFIGURATIONS.csv'),
        foreign_gpu_pids={r['clusters']:r['foreign_gpu_pids'] for r in costs if r['foreign_gpu_pids']},
        note='RSS includes build/validation; sampled GPU memory can miss peaks; stage I/O and native matrix blocks are preserved as documented'))
    (RUN/'RESULTS_SUMMARY.md').write_text('# SIFT NeMo固定历史复用结果\n\n'
        f'完成{len(new)}配置/{len(audits)}次含预热调用；显存预检跳过{len(skips)}配置。逐条删除标记和共同参考核验通过。\n\n'
        'QPS_RECALL.png叠加历史Ours、SemHash skip exact/M4、cached SemDeDup及旧NeMo；NEMO_REUSE_COMPARISON.png单独比较两种NeMo执行版本。\n\n'
        '新版本使用官方S-only KMeans构建、恢复cuML predict、缓存按source/id排序的CPU历史分区，直接调用原官方分块核和既有Q来源屏蔽。每批不再启动Ray流程或序列化历史parquet；这些变化与聚类复用共同构成此适配，速度差不能全部归因于聚类单项。官方核仍执行S-S和Q-Q矩阵计算，Q-Q不会影响删除。\n\n'
        'NeMo为原L2 KMeans分簇，SemDeDup为球面KMeans；同K不保证相同分区。K改变时独立构建S索引，跨批复用。构建单次观察/累计成本估算见SOURCES_AND_PREPARATION.json及CUMULATIVE_COST.csv。\n\n'
        'TARGETS.csv以每次正式重复均达到召回目标且精确率满足99.9%筛选最快实测配置；未达记录not_reached。历史结果来自不同轮次，无同轮配对显著性检验。\n')


if __name__=='__main__':main()
