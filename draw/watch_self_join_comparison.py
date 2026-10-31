"""Wait for the three authorized GPU queues, audit, then summarize all repeats.

Runs on CPU only. Separate from frozen worker sources and previous pilot plots.
"""
import argparse
import csv
import json
import statistics
import time
from pathlib import Path
import numpy as np
from draw_self_join_l2 import HOME,HISTORY,write,sha_file,sha_array,audit_result

OURS=HOME/'V100/similarity_join_analysis/20261031_self_join_l2_formal'
BASE=HOME/'V100/similarity_join_analysis/20261031_self_join_baselines_parallel'


def summarize(out):
    with np.load(HISTORY/'1000000/GT.npz') as f:gt={k:f[k] for k in f.files}
    gt['meta']=json.loads((HISTORY/'1000000/GT.json').read_text())
    raw=np.memmap(HOME/'SIFT/sift_base.fbin',mode='r',offset=8,dtype=np.float32,shape=(1000000,128))
    assert sha_array(raw)==gt['meta']['input_sha256']
    results=[];checks=[]
    paths=list((OURS/'1000000/ours').glob('*/*/RESULT.json'))
    paths+=list((BASE/'cuvs_gpu4/1000000/cuvs').glob('*/*/RESULT.json'))
    paths+=list((BASE/'tagore_gpu5/1000000/tagore').glob('*/*/RESULT.json'))
    assert len(paths)==90,len(paths)
    for path in sorted(paths):
        r,check=audit_result(path,gt,raw)
        if r['method']!='ours':
            source=json.loads((path.parents[4]/'SOURCE.json').read_text())
            assert all(source[k]==v for k,v in r['source_sha256'].items())
            assert r['quality'].get('all_scores_fp64_max_error')==0 or not r['quality']['valid']
            assert abs(r['total_s']-sum(r[k] for k in ['input_prepare_s','graph_and_api_export_s','completion_and_output_s']))<1e-8
        r['gpu']={'ours':0,'cuvs':4,'tagore':5}[r['method']]
        r['config']=f"b{r['batch']}_c{r['top_c']}" if r['method']=='ours' else f"iter{r['max_iterations']}"
        results.append(r);checks.append(check)
    assert [sum(r['method']==m for r in results) for m in ['ours','cuvs','tagore']]==[60,15,15]
    groups=[]
    for method,config in sorted({(r['method'],r['config']) for r in results}):
        rows=[r for r in results if (r['method'],r['config'])==(method,config)]
        assert sorted(r['repeat'] for r in rows)==[0,1,2]
        groups.append(dict(method=method,config=config,gpu=rows[0]['gpu'],
            batch=rows[0].get('batch',0),budget=rows[0].get('top_c',rows[0].get('max_iterations')),
            valid=all(r['quality']['valid'] for r in rows),
            median_s=statistics.median(r['total_s'] for r in rows),
            min_s=min(r['total_s'] for r in rows),max_s=max(r['total_s'] for r in rows),
            median_recall=statistics.median(r['recall_at10'] for r in rows),
            min_recall=min(r['recall_at10'] for r in rows),max_recall=max(r['recall_at10'] for r in rows)))
    with (out/'SUMMARY.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(groups[0]),lineterminator='\n');w.writeheader();w.writerows(groups)
    with (out/'ALL_RUNS.csv').open('w') as f:
        keys=['method','config','gpu','repeat','total_s','recall_at10','input_upload_s','build_s','all_query_completion_output_s','input_prepare_s','graph_and_api_export_s','completion_and_output_s']
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader()
        w.writerows({k:r.get(k,'') for k in keys} for r in results)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names={'ours':'Ours','cuvs':'cuVS NN-Descent','tagore':'Tagore GNN-Descent'}
    colors={'ours':'#0072b2','cuvs':'#d55e00','tagore':'#009e73'}
    for low,suffix in [(0,'FULL'),(.85,'HIGH_RECALL')]:
        fig,axes=plt.subplots(1,2,figsize=(12,4.7))
        for ax,batch in zip(axes,[1000,10000]):
            for method in names:
                gs=sorted([g for g in groups if g['method']==method and g['valid'] and (method!='ours' or g['batch']==batch)],key=lambda g:g['median_recall'])
                x=np.array([g['median_recall'] for g in gs]);y=np.array([g['median_s'] for g in gs])
                ax.errorbar(x,y,yerr=[y-[g['min_s'] for g in gs],[g['max_s'] for g in gs]-y],
                    fmt={'ours':'o-','cuvs':'s--','tagore':'^-.'}[method],color=colors[method],
                    markerfacecolor='white',capsize=3,label=names[method])
            ax.set(xlabel='recall@10',ylabel='Complete self-join time (s)',xlim=(low,1.002),ylim=(0,None),title=f'SIFT 1M, Ours batch={batch}')
            ax.grid(alpha=.2);ax.legend(fontsize=9)
        fig.suptitle('Raw L2 self-join | 3 runs: median and range | Ours GPU0, cuVS GPU4, Tagore GPU5')
        fig.tight_layout();fig.savefig(out/f'SELF_JOIN_TIME_RECALL_{suffix}.png',dpi=180);plt.close(fig)
    targets=[]
    for target in [.9,.95,.98,.99,.999]:
        for method,batch in [('ours',1000),('ours',10000),('cuvs',0),('tagore',0)]:
            eligible=[g for g in groups if g['method']==method and g['batch']==batch and g['valid'] and g['min_recall']>=target]
            targets.append(dict(target=target,method=method,batch=batch,best=min(eligible,key=lambda g:g['median_s']) if eligible else None))
    write(out/'RECALL_TARGETS.json',targets)
    launch=json.loads((BASE/'LAUNCH.json').read_text())
    for path,digest in launch['source_sha256'].items():assert sha_file(path)==digest
    write(out/'AUDIT.json',dict(status='passed',new_runs=90,items=checks,hardware=launch,
        timing_note='Different physical V100s, shared host and overlapping queues; not a same-card serial comparison',
        original_baseline_pilots='Retained separately; not included as additional repetitions'))
    lines=['# SIFT 1M self-join：三方法重复评测','',
        '本轮完成Ours60次、cuVS15次、Tagore15次；每配置3次fresh任务。此前单次baseline不混入本轮统计。','',
        '**硬件口径：Ours GPU0、cuVS GPU4、Tagore GPU5，均为V100-SXM2-32GB，按用户要求分卡并行。**',
        'cuVS绑定CPU24–35/72–83，Tagore绑定36–47/84–95，两组不重叠；Ours保持原0–95亲和性。',
        'CPU/主存带宽仍共享，且Ours前部分点在baseline启动前完成。结果不等同于同卡、全程串行对照，小幅差距需谨慎解释。','',
        '## 任务与计时','',
        '原始FP32 SIFT1M，平方L2/k10，全部N×10主存输出，去自身/非法/重复，按原始L2候选重排。',
        '完整时间包含格式准备、传输、构建、Ours全体查询、结果整理及回传；排除IO/GT/JIT和实验核验/压缩。',
        'Recall为固定seed100抽样10K行对全1M的精确GT；所有输出ID核验且全部返回距离在worker用CPU FP64复算。',
        'Ours沿用top_c1–512的10档、两个内部batch；cuVS/Tagore扫描2/4/8/12/20轮，其他参数固定。','',
        '## 达到目标Recall的最快实测配置','',
        '要求同一配置三次Recall均达标；表列中位时间及实际中位Recall。网格稀疏时实际Recall可明显高于门槛，不做插值。','',
        '| 门槛 | 方法 | 内部batch | 配置 | 时间中位(s) | 最小–最大(s) | 实际Recall |',
        '|---|---|---:|---|---:|---:|---:|']
    for t in targets:
        g=t['best'];prefix=f"| {t['target']:.3f} | {names[t['method']]} | {t['batch'] or '—'} | "
        lines.append(prefix+(f"{g['config']} | {g['median_s']:.3f} | {g['min_s']:.3f}–{g['max_s']:.3f} | {g['median_recall']:.6f} |" if g else '未达到 | — | — | — |'))
    lines+=['','## 图和证据','',
        '- FULL图显示全部Recall范围；HIGH_RECALL图裁至0.85以上，所有原始点保留在CSV。线段仅连接实测配置。',
        '- 误差条为3次最小/最大值；同一baseline在两个panel使用同一组结果，batch参数只属于Ours内部执行。',
        '- 低迭代数的Recall可能很低，这是当前参数网格的实测质量；没有为了曲线覆盖人为补点。',
        '- AUDIT重新核对完整数组SHA、GT Recall、全部ID、抽样精确距离、代码来源和GPU竞争记录。',
        '- 所有新完整数组保存在各RESULT.json所列/tmp路径，后续需要迁移到持久空间。','']
    (out/'REPORT.md').write_text('\n'.join(lines))


def main():
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true')
    p.add_argument('--out',type=Path,default=HOME/'V100/similarity_join_analysis/20261031_self_join_comparison')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    paths=[OURS/'STATUS.json',BASE/'cuvs_gpu4/STATUS.json',BASE/'tagore_gpu5/STATUS.json']
    start=time.time()
    try:
        while True:
            states=[json.loads(p.read_text()) for p in paths]
            if any(s['state']=='stopped' for s in states):raise RuntimeError(f'Queue stopped: {states}')
            ready=(states[0]['state']=='complete' and all(s['state'] in ['complete','measurements_complete'] for s in states[1:]))
            if ready:break
            write(a.out/'STATUS.json',dict(state='waiting_for_queues',queues=states,pid=__import__('os').getpid()))
            if not a.watch:raise RuntimeError('Measurements still running; use --watch')
            if time.time()-start>12*3600:raise TimeoutError('12 hour wait exceeded')
            time.sleep(30)
        write(a.out/'STATUS.json',dict(state='auditing_and_plotting',started=start))
        summarize(a.out)
        write(a.out/'STATUS.json',dict(state='complete',started=start,ended=time.time(),report=str(a.out/'REPORT.md')))
    except Exception as error:
        write(a.out/'STATUS.json',dict(state='stopped',error=repr(error),started=start));raise


if __name__=='__main__':main()
