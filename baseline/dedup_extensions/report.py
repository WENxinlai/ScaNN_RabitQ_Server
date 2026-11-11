"""Audit every saved decision and produce measured-only four-method figures."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, LogLocator

from baseline.incremental_dedup.common import metrics, sha_file, write_json
from baseline.incremental_dedup.report_formal import table_csv

LABELS={'ours':'Ours','semhash':'SemHash / USearch (CPU)',
        'semdedup':'SemDeDup (Q-to-S adapted)','nemo':'NeMo Curator (Q-to-S adapted)'}
COLORS={'ours':'#0072B2','semhash':'#009E73','semdedup':'#CC79A7','nemo':'#D55E00'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();run=a.run
    lock=json.loads((run/'LOCK.json').read_text());data=json.loads((run/'DATA.json').read_text())
    assert sha_file(data['reference_path'])==data['reference_sha256']
    truth=np.load(data['reference_path'])['truth'];rows=[];cost=[];memory=[];audit=[];prep={}
    for method in lock['order']:
        state=json.loads((run/method/'RESULTS.json').read_text());assert state['status']=='complete'
        assert state['lock_sha256']==sha_file(run/'LOCK.json')
        prep[method]=state['preparation']
        # Include each preparation stage exactly once; serialization is a separate
        # optional deployment artifact when not required for subsequent queries.
        keys={'ours':['host_data_load_s','init_including_import_jit_upload_s','build_s','static_context_s'],
              'semhash':['host_data_load_s','build_s'],
              'semdedup':['host_data_load_s','build_s'],
              'nemo':['host_data_load_s','ray_initialization_s','history_serialization_s']}[method]
        initial=sum(state['preparation'].get(k,0.) for k in keys)
        rss=[json.loads(x) for x in (run/method/'RSS.jsonl').read_text().splitlines()]
        owners={state['pid']}
        for sample in rss:owners.update(int(pid) for pid in sample['processes'])
        gpu_peak=0;foreign=set()
        for line in (run/method/'GPU.jsonl').read_text().splitlines():
            sample=json.loads(line);allocated=0
            for item in sample['processes'].splitlines():
                parts=[x.strip() for x in item.split(',')]
                if len(parts)!=3 or parts[0]!=lock['gpu_uuid']:continue
                pid=int(parts[1])
                if pid in owners:allocated+=int(parts[2].split()[0])*(1<<20)
                elif method!='semhash':foreign.add(pid)
            gpu_peak=max(gpu_peak,allocated)
        assert not foreign, f'{method}: foreign GPU processes {foreign}'
        memory.append(dict(method=method,initial_observed_s=initial,
            process_tree_rss_sampled_peak_bytes=max(s['rss_bytes'] for s in rss),
            gpu_process_sampled_peak_bytes=gpu_peak,
            original_vectors_bytes=state['preparation'].get('original_vectors_bytes',state['preparation'].get('original_vectors_host_bytes',0)),
            index_serialized_bytes=state['preparation'].get('index_bytes'),
            note='RSS sums shared pages; samples may miss transient peaks; whole build+query process lifetime'))
        for config in state['configs']:
            assert config['status']=='complete' and len(config['trials'])==7
            batch=config['batch'];knob=config['knob']
            for trial in config['trials']:
                path=run/method/f'b{batch}_k{knob}_r{trial["rep"]}.csv'
                records=list(csv.DictReader(path.open()))
                ids=np.array([int(r['query_row_id']) for r in records]);assert np.array_equal(ids,np.arange(batch))
                pred=np.array([int(r['delete']) for r in records],dtype=bool)
                reference=np.array([int(r['reference']) for r in records],dtype=bool)
                assert np.array_equal(reference,truth[:batch])
                got=metrics(pred,reference)
                for key,val in got.items():assert val==trial[key],(method,batch,knob,key)
                assert np.isclose(batch/trial['seconds'],trial['qps'])
                audit.append(dict(method=method,batch=batch,knob=knob,rep=trial['rep'],flags_sha256=sha_file(path)))
            measured=[t for t in config['trials'] if not t['warmup']]
            assert len(measured)==5
            for key,value in [('median_s',np.median([t['seconds'] for t in measured])),
                              ('q1_s',np.quantile([t['seconds'] for t in measured],.25)),
                              ('q3_s',np.quantile([t['seconds'] for t in measured],.75))]:
                assert config[key]==value
            row={k:v for k,v in config.items() if k not in {'trials','status'}};row['method']=method;rows.append(row)
            for batches in [1,5,10]:cost.append(dict(method=method,batch=batch,knob=knob,batches=batches,
                initial_observed_s=initial,cumulative_s=initial+batches*config['median_s']))
    assert len(rows)==66 and len(audit)==462
    # Config dictionaries contain method-specific audit fields; normalize columns.
    fields=['method','batch','knob','tau','median_s','q1_s','q3_s','qps','recall','recall_min','recall_max','precision_min','precision_gate_pass']
    table_csv(run/'CONFIGURATIONS.csv',[{k:r[k] for k in fields} for r in rows])
    table_csv(run/'FLAGS_AUDIT.csv',audit);table_csv(run/'CUMULATIVE_COST.csv',cost);table_csv(run/'MEMORY_COST.csv',memory)
    write_json(run/'INITIAL_PREPARATION.json',prep)
    targets=[]
    for batch in lock['batches']:
        for target in [.9,.95,.99]:
            for method in LABELS:
                p=[r for r in rows if r['method']==method and r['batch']==batch and r['precision_gate_pass'] and r['recall_min']>=target]
                best=min(p,key=lambda r:r['median_s']) if p else None
                targets.append(dict(method=method,batch=batch,target=target,status='reached' if best else 'not_reached',
                    knob=best['knob'] if best else None,recall_min=best['recall_min'] if best else None,
                    precision_min=best['precision_min'] if best else None,qps=best['qps'] if best else None,
                    median_s=best['median_s'] if best else None))
    table_csv(run/'TARGETS.csv',targets)
    fig,axes=plt.subplots(1,3,figsize=(16,5.4))
    for ax,batch in zip(axes,lock['batches']):
        for method in LABELS:
            p=sorted([r for r in rows if r['method']==method and r['batch']==batch],key=lambda r:r['recall'])
            for valid in [True,False]:
                pp=[r for r in p if r['precision_gate_pass']==valid]
                if not pp:continue
                x=np.array([r['recall'] for r in pp]);y=np.array([r['qps'] for r in pp])
                ax.errorbar(x,y,yerr=[y-np.array([batch/r['q3_s'] for r in pp]),np.array([batch/r['q1_s'] for r in pp])-y],
                    xerr=[x-np.array([r['recall_min'] for r in pp]),np.array([r['recall_max'] for r in pp])-x],
                    color=COLORS[method],marker='o' if valid else 'x',linestyle='-' if valid else 'none',
                    markersize=4,capsize=2,label=LABELS[method]+('' if valid else ' (precision gate unmet / N/A)'))
        ax.set_title(f'SIFT | S=1M | Q={batch:,} | tau=0.95');ax.set_xlabel('Duplicate recall');ax.set_ylabel('QPS')
        ax.set_xlim(-.02,1.02);ax.set_yscale('log',base=10);ax.yaxis.set_major_locator(LogLocator(base=10,subs=(1.,)))
        ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10));ax.grid(alpha=.18);ax.legend(fontsize=7)
    fig.suptitle('Fixed-history cross-set deduplication | host FP32 Q to host flags | 5 timed trials')
    fig.text(.5,.015,'SemHash: CPU / 8 logical cores; GPU methods: same V100 + CPU. Precision gate 99.9%; initial preparation separate.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.04,1,.95]);fig.savefig(run/'QPS_RECALL.png',dpi=180);plt.close(fig)
    lines=['# SIFT 四方法固定历史增量查重结果','','全部66配置、462次含预热结果完成；仅使用本轮同一份原始Q，不包含旧外推点。',
        'QPS为实际Q除以完整主存到主存批时间；原始FP32向量、tau=.95、精确率门槛99.9%。',
        'SemHash官方CPU/USearch复用索引；SemDeDup/NeMo按披露补丁屏蔽Q–Q删除依据，原全簇计算保留。','',
        '|方法|Q|召回目标|状态|参数|实际最小召回|QPS|','|---|---:|---:|---|---:|---:|---:|']
    for t in targets:lines.append(f"|{t['method']}|{t['batch']}|{t['target']:.0%}|{t['status']}|{t['knob']}|{t['recall_min']}|{t['qps']}|")
    lines+=['','构建/静态准备见INITIAL_PREPARATION，内存和单次初始成本见MEMORY_COST，累计成本见CUMULATIVE_COST。',
        'CPU RSS含进程树共享页重复计数，CPU/GPU采样都可漏瞬时峰值；它们是全流程进程级观察值，不代表精确分配器峰值或独占物理内存。',
        'SIFT为向量系统评测，结果不外推文本/图片语义重复质量；参考为完整S阈值匹配，非ANN Recall@10。','']
    (run/'REPORT.md').write_text('\n'.join(lines))
    write_json(run/'FINAL_AUDIT.json',dict(status='passed',configs=66,trials=462,all_saved_flags_recomputed=True,
        same_gpu_ownership_verified=True,figure_sha256=sha_file(run/'QPS_RECALL.png')))


if __name__=='__main__':main()
