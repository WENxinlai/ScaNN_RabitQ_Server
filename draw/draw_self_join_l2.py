"""Audit Ours repeats and plot complete self-join time with historical pilots.

Never infer a baseline curve or repeat uncertainty from a single pilot point.
Can run after the detached Ours-only queue, without a GPU.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import numpy as np

HOME=Path('/home/lwx')
HISTORY=HOME/'V100/similarity_join_analysis/20261031_self_join_sift'


def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''): h.update(block)
    return h.hexdigest()


def sha_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def write(path,x):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n');temp.replace(path)


def audit_result(path,gt,raw):
    r=json.loads(path.read_text())
    array=Path(r['neighbors_file'])
    assert sha_file(array)==r['neighbors_file_sha256'],array
    with np.load(array) as a: ids,dist=a['ids'],a['distances']
    assert ids.shape==dist.shape==(1000000,10) and sha_array(ids)==r['output_sha256']
    assert r['input_sha256']==gt['meta']['input_sha256']
    valid=(ids>=0)&(ids<1000000)
    own=ids==np.arange(1000000)[:,None]
    dup=np.diff(np.sort(ids,axis=1),axis=1)==0
    assert int((~valid).sum())==r['quality']['invalid']
    assert int(own.sum())==r['quality']['self_ids']
    assert int(dup.sum())==r['quality']['duplicates']
    hit=(ids[gt['rows'],:,None]==gt['ids'][:,None,:]).any(2)
    recall=float(hit.mean())
    assert abs(recall-r['recall_at10'])<1e-12
    if r['quality']['valid']:
        assert valid.all() and not own.any() and not dup.any()
        assert np.isfinite(dist).all() and (np.diff(dist,axis=1)>=0).all()
        checked=np.linspace(0,999999,64,dtype=int)
        exact=((raw[ids[checked]].astype(np.float64)-raw[checked,None,:])**2).sum(2)
        np.testing.assert_array_equal(exact,dist[checked])
    monitor=json.loads((path.parent/'GPU_MONITOR.json').read_text())
    assert monitor and not any(m.get('foreign') or m.get('error') for m in monitor)
    if r['method']=='ours':
        assert r['quality'].get('all_scores_fp64_max_error')==0 or not r['quality']['valid']
        assert abs(r['build_s']-sum(r[k] for k in ['partition_and_input_prepare_s','quantize_s','layout_and_static_s']))<1e-8
        assert r['total_s']>=r['input_upload_s']+r['build_s']+r['all_query_completion_output_s']-1e-8
        source=json.loads((path.parents[4]/'SOURCE.json').read_text())
        assert all(source[k]==v for k,v in r['source_sha256'].items())
    return r,dict(result=str(path),result_sha256=sha_file(path),arrays=str(array),arrays_sha256=sha_file(array),
        recall_recomputed=recall,valid=bool(r['quality']['valid']),gpu_uncontended=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
    gtfile=HISTORY/'1000000/GT.npz'
    with np.load(gtfile) as f: gt={k:f[k] for k in f.files}
    gt['meta']=json.loads((gtfile.parent/'GT.json').read_text())
    assert sha_array(gt['ids'])==gt['meta']['gt_sha256']
    raw=np.memmap(HOME/'SIFT/sift_base.fbin',mode='r',offset=8,dtype=np.float32,shape=(1000000,128))
    assert sha_array(raw)==gt['meta']['input_sha256']
    results=[]; audit=[]
    for batch in [1000,10000]:
        for c in [1,2,4,8,16,32,64,128,256,512]:
            for repeat in range(3):
                path=root/f'1000000/ours/b{batch}_c{c}/rep{repeat}/RESULT.json'
                r,check=audit_result(path,gt,raw)
                assert (r['batch'],r['top_c'],r['repeat'])==(batch,c,repeat)
                results.append(r);audit.append(check)
    baselines=[]
    for method in ['cuvs','tagore']:
        path=HISTORY/f'1000000/{method}/RESULT.json'
        r,check=audit_result(path,gt,raw)
        baselines.append(r);audit.append(check)
    groups=[]
    for batch in [1000,10000]:
        for c in [1,2,4,8,16,32,64,128,256,512]:
            rs=[r for r in results if r['batch']==batch and r['top_c']==c]
            groups.append(dict(batch=batch,top_c=c,repeats=3,
                valid=all(r['quality']['valid'] for r in rs),
                median_s=statistics.median(r['total_s'] for r in rs),
                min_s=min(r['total_s'] for r in rs),max_s=max(r['total_s'] for r in rs),
                median_recall=statistics.median(r['recall_at10'] for r in rs),
                min_recall=min(r['recall_at10'] for r in rs),max_recall=max(r['recall_at10'] for r in rs),
                mean_build_s=statistics.mean(r['total_s']-r['all_query_completion_output_s'] for r in rs),
                mean_query_s=statistics.mean(r['all_query_completion_output_s'] for r in rs),
                output_hashes_identical=len({r['output_sha256'] for r in rs})==1))
    with (root/'ALL_RUNS.csv').open('w') as f:
        columns=['method','batch','top_c','repeat','total_s','recall_at10','valid','input_upload_s','build_s','all_query_completion_output_s','origin']
        w=csv.DictWriter(f,fieldnames=columns,lineterminator='\n');w.writeheader()
        for r in results+baselines:
            row={k:r.get(k,'') for k in columns}
            row.update(valid=r['quality']['valid'],origin='new_3_repeats' if r['method']=='ours' else 'historical_single_run')
            w.writerow(row)
    with (root/'SUMMARY.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(groups[0]),lineterminator='\n');w.writeheader();w.writerows(groups)
    write(root/'AUDIT.json',dict(status='passed',new_runs=60,reference_runs=2,items=audit,
        full_fp64_note='Every valid Ours output audited in worker; aggregation rechecks 64 rows independently',
        arrays_storage='Ours full arrays are on /tmp; transfer to durable storage still required'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names={'cuvs':'cuVS NN-Descent','tagore':'Tagore GNN-Descent'}
    colors={'cuvs':'#d55e00','tagore':'#009e73'}
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,batch in zip(axes,[1000,10000]):
        gs=sorted((g for g in groups if g['batch']==batch and g['valid']),key=lambda g:g['median_recall'])
        xx=[g['median_recall'] for g in gs]; yy=np.array([g['median_s'] for g in gs])
        ax.errorbar(xx,yy,yerr=[yy-[g['min_s'] for g in gs],[g['max_s'] for g in gs]-yy],
            fmt='o-',color='#0072b2',markerfacecolor='white',capsize=3,label='Ours (3 runs, median / range)')
        for r in baselines:
            ax.scatter(r['recall_at10'],r['total_s'],s=85,color=colors[r['method']],
                marker='s' if r['method']=='cuvs' else '^',label=names[r['method']]+' (1 archived run)',zorder=5)
        ax.set(xlabel='recall@10',ylabel='Complete self-join time (s)',xlim=(.85,1.001),ylim=(0,None),title=f'SIFT 1M, Ours batch={batch}')
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Raw L2 kNN self-join: host input to all 1M x 10 host neighbors (lower is better)')
    fig.tight_layout();fig.savefig(root/'SELF_JOIN_TIME_RECALL.png',dpi=180);plt.close(fig)
    targets=[]
    for target in [.9,.95,.98,.99,.999]:
        for batch in [1000,10000]:
            eligible=[g for g in groups if g['batch']==batch and g['valid'] and g['min_recall']>=target]
            best=min(eligible,key=lambda g:g['median_s']) if eligible else None
            targets.append(dict(target=target,batch=batch,best=best))
    write(root/'RECALL_TARGETS.json',targets)
    # Stage averages add exactly; show the >=.99 points, without interpolation.
    chosen=[t['best'] for t in targets if t['target']==.99 and t['best']]
    if chosen:
        labels=[f"Ours\nb={g['batch']}, c={g['top_c']}" for g in chosen]+[names[r['method']]+'\narchived single run' for r in baselines]
        prep=[g['mean_build_s'] for g in chosen]+[r['input_prepare_s']+r['graph_and_api_export_s'] for r in baselines]
        rest=[g['mean_query_s'] for g in chosen]+[r['completion_and_output_s'] for r in baselines]
        fig,ax=plt.subplots(figsize=(10,4.5));ix=np.arange(len(labels))
        ax.bar(ix,prep,label='Input / index or graph preparation',color='#56b4e9')
        ax.bar(ix,rest,bottom=prep,label='Ours all queries / common output completion',color='#e69f00')
        for i,v in enumerate(np.array(prep)+rest):ax.text(i,v+.2,f'{v:.2f}s',ha='center')
        ax.set(xticks=ix,xticklabels=labels,ylabel='Complete task time (s)',title='Recall >= 0.99: stage means (actual recall differs)')
        ax.legend(fontsize=8);ax.set_ylim(0,max(np.array(prep)+rest)*1.3)
        fig.tight_layout();fig.savefig(root/'TIME_COMPONENTS.png',dpi=180);plt.close(fig)
    lines=['# SIFT 1M 原始 L2 self-join：Ours 与历史 baseline 对照','',
        '**已完成 Ours 60 次百万完整任务：20配置×3次；两个baseline复用原单次结果，未重测。**','',
        '共同输入原始FP32 SIFT；输出全部1M×10主存邻居，去自身/非法/重复ID，按原始L2排序。',
        '计时含上传、构建、Ours全体查询、精确候选重排、整理与回传；不含IO/GT/JIT/文件保存及质量审计。',
        '1M质量采用固定seed100抽样10K行对全1M的精确L2 GT。小/大batch是处理全体S的内部批次。','',
        '## 结果表（达到门槛的最快实测配置）','',
        'Ours要求三次Recall均达到门槛，时间为三次中位数；实际Recall为三次中位数，原始范围见SUMMARY.csv。',
        '不同算法的实际Recall仍有差别；baseline单次没有重复误差条或参数曲线。','',
        '| Recall门槛 | Ours batch | top_c | 完整时间中位数(s) | 最小–最大(s) | 实际Recall |',
        '|---|---:|---:|---:|---:|---:|']
    for t in targets:
        g=t['best']
        lines.append(f"| {t['target']:.3f} | {t['batch']} | "+(f"{g['top_c']} | {g['median_s']:.3f} | {g['min_s']:.3f}–{g['max_s']:.3f} | {g['median_recall']:.6f} |" if g else '未达到 | — | — | — |'))
    lines+=['','| 历史方法 | 完整时间(s，单次) | Recall@10 |','|---|---:|---:|']
    for r in baselines:lines.append(f"| {names[r['method']]} | {r['total_s']:.3f} | {r['recall_at10']:.6f} |")
    lines+=['','## 如何解读','',
        '- 主图为完整任务时间，越低越好；两个panel只区分Ours内部batch，baseline参考点相同。',
        '- 横轴显示0.85–1.0，所有更低Recall点仍完整保存在ALL_RUNS.csv中；不完整输出的配置不进入曲线。',
        '- 分项图用三次平均数保证各部分可相加，主图和门槛表用中位数；两者统计口径明确区分。',
        '- 相同索引预算不会保证三种方法相同Recall。门槛表只比较已测配置，不插值或外推。',
        '- Ours使用归一化副本分区、原始SIFT/512编码及L2范数修正，保留原始向量对最多64候选精排。',
        '- Ours局部top-10可能截断正确近邻，量化和选簇也可造成损失；高预算上限以实测为准。',
        '- Tagore沿用已验证V100适配和官方FP16构图，cuVS使用FP32；共同最终候选重排均为原始L2。',
        '- 新结果不直接拼接旧独立query的GPU常驻QPS图，也不直接沿用旧无精排路径的显存结论。','',
        '## 审计与保存','',
        f"- 60次完整输出中有效任务数：{sum(r['quality']['valid'] for r in results)}；有效输出均在worker逐行复算全部距离，FP64最大误差0。",
        f"- 20组中三次最终ID哈希相同：{sum(g['output_hashes_identical'] for g in groups)}组；其余组的Recall范围仍保留。",
        '- 汇总重新核对完整数组SHA、全部ID合法性/去自身/去重、抽样GT Recall、64行CPU FP64距离、源码来源和GPU监控。',
        '- 完整新输出位于每个RESULT.json所记录的/tmp路径；该路径为临时存储，后续需要转存。原baseline输出仍在历史目录。',
        '- AUDIT.json列出每份原始结果和数组的SHA；SOURCE.json及QUEUE_CONFIG.json固定运行来源与队列范围。','']
    (root/'REPORT.md').write_text('\n'.join(lines))
    write(root/'RESULT_POINTER.json',dict(report=str(root/'REPORT.md'),figure=str(root/'SELF_JOIN_TIME_RECALL.png'),
        all_runs=str(root/'ALL_RUNS.csv'),audit=str(root/'AUDIT.json')))
    print(json.dumps(dict(status='report_complete',root=str(root))),flush=True)


if __name__=='__main__':main()
