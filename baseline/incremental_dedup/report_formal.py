"""Audit finished runs and export measured decision-quality/time comparisons."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import numpy as np
from baseline.incremental_dedup.common import metrics, sha_file, source_manifest, write_json


def table_csv(path, rows):
    if not rows:
        return
    with path.open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader(); w.writerows(rows)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    a = p.parse_args(); root = a.run
    lock = json.loads((root/'LOCK.json').read_text())
    assert lock['user_confirmed']
    records = {}; datasets = {}; rows = []; costs = []; initial = []; audit_rows = []; stages = []
    for dataset in ['LAION','T2I','SIFT']:
        data = json.loads((root/dataset/'data/DATA.json').read_text())
        assert data['status']=='complete'
        datasets[dataset] = data
        reference = list(csv.DictReader((root/dataset/'data/REFERENCE.csv').open()))
        truth = np.array([r['delete']=='True' for r in reference])
        ref_ids = np.array([int(r['query_row_id']) for r in reference])
        for method in ['ours','nemo']:
            rec = json.loads((root/dataset/method/'RESULTS.json').read_text())
            assert rec['status']=='complete'
            assert rec['lock']==lock
            assert rec['data_manifest_sha256']==sha_file(root/dataset/'data/DATA.json')
            records[dataset,method]=rec
            initial.append(dict(dataset=dataset, method=method, **rec['preparation']))
            expected_knobs = lock['top_c' if method=='ours' else 'n_clusters']
            expected = {(b['requested'],k) for b in data['batches'] if b['status']=='ready' for k in expected_knobs}
            assert {(c['batch'],c['knob']) for c in rec['configs']}==expected
            for config in rec['configs']:
                assert config['status']=='complete'
                batch, knob = config['batch'], config['knob']
                assert [x['rep'] for x in config['trials']]==list(range(-lock['warmups'],lock['repeats']))
                for trial in config['trials']:
                    path = root/dataset/method/f'b{batch}_k{knob}_r{trial["rep"]}.csv'
                    flags = list(csv.DictReader(path.open()))
                    assert np.array_equal([int(r['query_row_id']) for r in flags], ref_ids[:batch])
                    pred = np.array([r['delete']=='1' for r in flags])
                    assert np.array_equal([r['reference']=='1' for r in flags], truth[:batch])
                    quality = metrics(pred,truth[:batch])
                    assert all(trial[k]==v for k,v in quality.items())
                    assert abs(trial['qps']-batch/trial['seconds'])<1e-6
                    if method=='nemo':
                        assert trial['audit']['status']=='passed' and trial['audit']['queries_present_once']==batch
                    audit_rows.append(dict(dataset=dataset,method=method,batch=batch,knob=knob,rep=trial['rep'],
                                           flags_sha256=sha_file(path),status='passed'))
                measured = [t for t in config['trials'] if not t['warmup']]
                sec = [t['seconds'] for t in measured]
                assert statistics.median(sec)==config['median_s']
                quality = measured[0]
                gate = config['precision_min'] is not None and config['precision_min']>=lock['precision_gate']
                row = dict(dataset=dataset,method=method,batch=batch,knob=knob,tau=config['tau'],
                    median_s=config['median_s'],q1_s=config['q1_s'],q3_s=config['q3_s'],qps=config['median_qps'],
                    recall_median=config['recall_median'],recall_min=config['recall_min'],recall_max=config['recall_max'],
                    precision_min=config['precision_min'],precision_gate_pass=gate,
                    tp_first=quality['tp'],fp_first=quality['fp'],fn_first=quality['fn'],tn_first=quality['tn'],
                    positive_fraction=quality['positive_fraction'],
                    repeat_decisions_same=all(sha_file(root/dataset/method/f'b{batch}_k{knob}_r{i}.csv')==
                        sha_file(root/dataset/method/f'b{batch}_k{knob}_r0.csv') for i in range(lock['repeats'])))
                rows.append(row)
                if method=='ours':
                    stages.append(dict(dataset=dataset,batch=batch,top_c=knob,
                        query_upload_bytes=batch*data['source_dimension']*4 if 'source_dimension' in data else
                            batch*{'LAION':512,'T2I':200,'SIFT':128}[dataset]*4,
                        decision_download_bytes=batch,per_request_original_vector_transfer_bytes=0,
                        **config['separate_event_diagnosis']))
                total = rec['preparation']['fresh_start_s']
                for count, t in enumerate(measured,1):
                    total += t['seconds']
                    costs.append(dict(dataset=dataset,method=method,batch=batch,knob=knob,measured_batches=count,
                        initial_preparation_s=rec['preparation']['fresh_start_s'],
                        sum_measured_requests_s=total-rec['preparation']['fresh_start_s'],total_s=total))
    table_csv(root/'CONFIGURATIONS.csv',rows)
    table_csv(root/'CUMULATIVE_COST.csv',costs)
    table_csv(root/'FLAGS_AUDIT.csv',audit_rows)
    table_csv(root/'STAGE_DIAGNOSTICS.csv',stages)
    write_json(root/'INITIAL_COST.json',initial)
    initial_table=[]
    for r in initial:
        initial_table.append(dict(dataset=r['dataset'],method=r['method'],fresh_start_s=r['fresh_start_s'],
            base_host_load_s=r['base_host_load_s'],index_build_s=r.get('build_s'),
            index_load_upload_s=r.get('index_load_and_upload_s'),context_s=r.get('static_context_s'),
            original_gpu_bytes=r.get('original_vectors_gpu_bytes'),original_host_bytes=r.get('original_vectors_host_bytes'),
            history_serialization_s=r.get('history_serialization_s'),ray_initialization_s=r.get('ray_initialization_s')))
    table_csv(root/'INITIAL_COST.csv',initial_table)
    targets = []
    for dataset,data in datasets.items():
        for entry in data['batches']:
            b=entry['requested']
            for target in [.90,.95,.99]:
                selected={}
                for method in ['ours','nemo']:
                    eligible=[r for r in rows if r['dataset']==dataset and r['batch']==b and r['method']==method
                              and r['precision_gate_pass'] and r['recall_min'] is not None and r['recall_min']>=target]
                    selected[method]=min(eligible,key=lambda r:r['median_s']) if eligible else None
                for method,row in selected.items():
                    targets.append(dict(dataset=dataset,batch=b,target_recall=target,method=method,
                        status='insufficient_samples' if entry['status']!='ready' else ('reached' if row else 'not_reached'),
                        knob=row['knob'] if row else None,actual_recall_min=row['recall_min'] if row else None,
                        actual_precision_min=row['precision_min'] if row else None,
                        median_s=row['median_s'] if row else None,qps=row['qps'] if row else None,
                        nemo_over_ours_time=(selected['nemo']['median_s']/selected['ours']['median_s'])
                            if all(selected.values()) else None))
    table_csv(root/'TARGETS.csv',targets)
    for metric in ['time','qps']:
        fig, axes=plt.subplots(3,3,figsize=(14,11),squeeze=False)
        for i,dataset in enumerate(datasets):
            for j,b in enumerate([100,1000,10000]):
                ax=axes[i,j]; ax.set_title(f'{dataset}, Q={b:,}')
                points=[r for r in rows if r['dataset']==dataset and r['batch']==b]
                if not points:
                    ax.text(.5,.5,'Insufficient independent samples' if dataset=='LAION' else 'Outside approved workload',
                            transform=ax.transAxes,ha='center',va='center',wrap=True)
                    ax.set_axis_off(); continue
                for method,color,label in [('ours','#0072B2','Ours'),('nemo','#D55E00','NeMo Curator')]:
                    pp=sorted([r for r in points if r['method']==method and r['recall_median'] is not None],key=lambda r:r['recall_median'])
                    good=[r for r in pp if r['precision_gate_pass']]
                    if good:
                        x=np.array([r['recall_median'] for r in good]); y=np.array([r['median_s'] if metric=='time' else r['qps'] for r in good])
                        low=np.array([r['q1_s'] if metric=='time' else b/r['q3_s'] for r in good])
                        high=np.array([r['q3_s'] if metric=='time' else b/r['q1_s'] for r in good])
                        ax.errorbar(x,y,yerr=[y-low,high-y],xerr=[x-np.array([r['recall_min'] for r in good]),np.array([r['recall_max'] for r in good])-x],
                                    color=color,marker='o',markersize=4,capsize=3,label=label)
                    bad=[r for r in pp if not r['precision_gate_pass']]
                    if bad:
                        ax.plot([r['recall_median'] for r in bad],[r['median_s'] if metric=='time' else r['qps'] for r in bad],
                                linestyle='none',marker='x',color=color,label=label+' (precision < gate or N/A)')
                ax.set_xlabel('Duplicate recall'); ax.set_ylabel('Batch processing time (s)' if metric=='time' else 'QPS')
                ax.set_xlim(-.03,1.03); ax.set_yscale('log'); ax.grid(True,alpha=.2); ax.legend(fontsize=8)
        fig.suptitle('Fixed history 1M | host FP32 Q to host deletion flags | precision gate 99.9%',fontsize=12)
        fig.tight_layout(rect=[0,0,1,.97]); fig.savefig(root/f'{metric.upper()}_RECALL.png',dpi=180); plt.close(fig)
    lines=['# 固定历史库增量阈值去重：正式评测','',
        '同一V100串行，固定历史1M；主时间为主存规范化FP32 Q到主存完整删除标记，每配置2预热+5次完整重算。',
        '图和表使用删除决策的重复召回率，不是ANN Recall@10。所有结果均保留，未达到目标不外推。','',
        '## 数据与验证','',
        'tau固定LAION .35、T2I .55、SIFT .95；NeMo计算batch分别1024/4096/1024，官方流程与排序保持不变。',
        'LAION/T2I使用用户确认的现有跨模态base/query；SIFT是向量系统测试。这些阈值标签不等于人工语义重复。',
        'LAION独立候选池990448条精确批内去重后1739条，10000档不可用。T2I三档、SIFT100/1000可用。',
        '所有拒绝witness和保留样本对均做FP64核验；每条评测Q参考穷举完整S，阈值附近完整S FP64复核。',
        'FLAGS_AUDIT.csv逐次从落盘删除标记重新核算计数和指标；官方Q覆盖及原向量得分检查通过，Ours各batch/top_c与reference输出一致。','',
        '## 目标质量下最快实测配置','',
        '要求5次测量均满足目标召回和99.9%精确率，以完整请求中位数选最快配置；以下质量为各次最小值。',
        '|数据|Q|目标召回|方法|状态|参数|实际召回|精确率|中位数秒|QPS|',
        '|---|---:|---:|---|---|---:|---:|---:|---:|---:|']
    fmt=lambda v: 'N/A' if v is None else f'{v:.6g}'
    for r in targets:
        lines.append(f"|{r['dataset']}|{r['batch']}|{r['target_recall']:.0%}|{r['method']}|{r['status']}|{r['knob'] or '—'}|{fmt(r['actual_recall_min'])}|{fmt(r['actual_precision_min'])}|{fmt(r['median_s'])}|{fmt(r['qps'])}|")
    lines += ['', '## 计时与累计成本说明','',
        'CONFIGURATIONS.csv保存全部配置中位数、IQR、质量范围和QPS；逐次原始时间/TP/FP/FN/TN在各方法RESULTS.json，预热也保留。',
        'TIME_RECALL.png / QPS_RECALL.png只画配置汇总与IQR；不满足精确率门槛或精确率N/A的点用叉号单列。',
        'INITIAL_COST.json分别记录Ours初建、主存读取、原向量/索引上传、静态context、额外序列化与重载校验；NeMo记录首次历史持久化和Ray初始化。',
        'CUMULATIVE_COST.csv为初始准备加连续1至5次实测请求时间。这里重复处理同一个固定Q，是请求累计计费；不声称已测不同到达批次。',
        'Ours fresh_start包括读取、初始导入/JIT/上传、建索引、context；额外保存/重载校验是独立费用，不重复计入fresh_start。',
        '每批NeMo包括必要输入组织、读取完整S、重聚类、排序、官方pairwise、阈值识别与结果读取；没有用cross-only GEMM代替。',
        '双方每配置预热排除在正式请求统计外；使用自然暖文件缓存。阶段诊断另跑，不能替代主时间。',
        '同batch两法质量目标都达到时TARGETS.csv才给耗时比；未达到目标不生成推算加速比。', '',
        '## 产物与局限','',
        'LOCK.json、数据/源码SHA、环境校准记录、参考标签、每次删除标记、官方Q得分和GPU采样均可追溯；大向量和索引仅在忽略缓存。',
        '仅代表本机、冻结阈值、现有参数网格与固定查询前缀；小batch正例数量有限，99.9%是实测门槛，不是总体精确率置信保证。',
        '不同batch使用嵌套查询前缀，不能将曲线差异全部归因于batch大小。', '']
    provenance=json.loads((root/'PROVENANCE.json').read_text())
    parallel=provenance.get('parallel_validation')
    if parallel:
        lines += ['## 用户授权的并行验证记录', '',
            f"期间在GPU{parallel['gpu']}另行执行了Ours提前验证，产物位于 `{parallel['run']}`。主图仍只使用本目录GPU0双方结果。",
            '并行验证与主实验共享主机CPU和文件系统；开始/结束时间记录在PROVENANCE.json，不能宣称整个测量期间主机上没有其他计算。', '']
    for recovery in provenance.get('recoveries', []):
        lines += ['## 中断恢复记录', '',
            f"原队列中断后按原协议在GPU0恢复，证据及不完整配置位于 `{recovery['archive']}`。完整配置保留，不完整配置重新预热并测量。",
            '恢复启动成本另存对应RESULTS.json的resumptions/recovery_preparation，不混入请求计时；原始初始成本表保留。跨重启测量可能受主机状态变化影响。', '']
    (root/'REPORT.md').write_text('\n'.join(lines))
    write_json(root/'FINAL_AUDIT.json',dict(status='passed',configurations=len(rows),trials=len(audit_rows),
        all_flags_recomputed=True,all_configurations_complete=True,source_sha256=source_manifest()))


if __name__=='__main__':
    main()
