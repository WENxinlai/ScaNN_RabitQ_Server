"""Auditable A1/A3/A4 tables, acceptance gates and PNG figures."""
import csv,json,hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .bench_solvers import ROOT,OUT,dump
OUT=OUT/'e2e'

def write_csv(name,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with open(OUT/name,'w') as f:
        w=csv.DictWriter(f,keys,lineterminator='\n');w.writeheader();w.writerows(rows)

def main():
    records={};builds=[];points=[];targets=[];summary=[];hashes=defaultdict(set)
    for p in sorted(OUT.glob('*/*/RESULT.json')):
        z=json.loads(p.read_text());ds,name=p.parts[-3:-1]
        if z['status']!='complete':continue
        assert len(z['builds'])==3
        records[ds,name]=z
        hashes[ds].add(tuple(z['manifest'][key] for key in ('base_sha256','query_sha256','gt_sha256')))
        for i,b in enumerate(z['builds']):
            builds.append(dict(dataset=ds,method=name,repeat=i,**b['times'],peak_active_MiB=b['peak_active_bytes']/2**20,
                              extra_peak_MiB=b['incremental_peak_bytes']/2**20,iterations=len(b['history']),
                              reserved_peak_MiB=b.get('reserved_peak_bytes',0)/2**20,
                              memory_backend=b.get('memory_backend','PyTorch allocated'),
                              warm_iterations=sum(r['stage']=='warm' for r in b['history']),
                              refine_iterations=sum(r['stage']=='refine' for r in b['history'])))
        points += [dict(dataset=ds,method=name,**r) for r in z['points']]
        for r in z['targets']:
            best=r['best_measured'];targets.append(dict(dataset=ds,method=name,batch=r['batch'],target=r['target'],
                reached=best is not None,mean_scanned_vectors=best['mean_scanned_vectors'] if best else None,
                actual_recall=best['recall_at10'] if best else None,top_c=best['top_c'] if best else None))
        times=[b['times']['total_partition_time'] for b in z['builds']]
        summary.append(dict(dataset=ds,method=name,total_partition_s=float(np.mean(times)),std_s=float(np.std(times,ddof=1)),
            train_s=float(np.mean([b['times']['train_time'] for b in z['builds']])),
            final_assign_s=float(np.mean([b['times']['final_assign_time'] for b in z['builds']])),
            organize_s=float(np.mean([b['times']['organize_time'] for b in z['builds']])),
            peak_active_MiB=max(b['peak_active_bytes'] for b in z['builds'])/2**20,
            extra_peak_MiB=max(b['incremental_peak_bytes'] for b in z['builds'])/2**20,
            **z['clusters'],anisotropic_loss=z['objective']['anisotropic_loss'],
            iterations=len(z['builds'][-1]['history']),source=str(p.relative_to(ROOT))))
    assert all(len(v)==1 for v in hashes.values())
    sm={(r['dataset'],r['method']):r for r in summary};selected={};checks=[];configuration_gates=[]
    for ds in ('SIFT','LAION','GIST'):
        sp=OUT/ds/'SELECTION.json'
        if not sp.exists():continue
        sel=json.loads(sp.read_text());name=sel['selected']['name'];selected[ds]=name
        ours=sm[ds,name];ref=sm[ds,'full_scann']
        for (d,m),z in records.items():
            if d!=ds:continue
            rr={(r['batch'],r['top_c']):r for r in records[ds,'full_scann']['points']}
            sm[d,m]['max_recall_drop_pp']=100*max(rr[r['batch'],r['top_c']]['recall_at10']-r['recall_at10'] for r in z['points'])
            sm[d,m]['speedup_vs_full']=ref['total_partition_s']/sm[d,m]['total_partition_s']
        ordinary={(r['batch'],r['top_c']):r['recall_at10'] for r in records[ds,'ordinary']['points']}
        balanced={(r['batch'],r['top_c']):r['recall_at10'] for r in records[ds,'balanced']['points']}
        op=records[ds,name]['points']
        gain=min(r['recall_at10']-max(ordinary[r['batch'],r['top_c']],balanced[r['batch'],r['top_c']]) for r in op)
        balance=(ours['cluster_size_cv']<=ref['cluster_size_cv'] and ours['max_cluster_size']<=ref['max_cluster_size'] and ours['empty_clusters']<=ref['empty_clusters'])
        timepass=ours['total_partition_s']<3 if ds=='SIFT' else ref['total_partition_s']/ours['total_partition_s']>=(3 if ds=='LAION' else 5)
        faster=ours['total_partition_s']<min(sm[ds,'ordinary']['total_partition_s'],sm[ds,'balanced']['total_partition_s'])
        own_targets=[r for r in targets if r['dataset']==ds and r['method']==name]
        ref_targets={(r['batch'],r['target']):r for r in targets if r['dataset']==ds and r['method']=='full_scann'}
        scanok=all(r['reached'] and (not ref_targets[r['batch'],r['target']]['reached'] or r['mean_scanned_vectors']<=ref_targets[r['batch'],r['target']]['mean_scanned_vectors']) for r in own_targets)
        checks.append(dict(dataset=ds,selected=name,recall_pass=sel['any_quality_pass'],max_recall_drop_pp=ours['max_recall_drop_pp'],
            no_worse_than_plain_and_cuvs_all_points=gain>=0,min_gain_vs_plain_cuvs_pp=gain*100,balance_all_metrics_no_worse=balance,
            target_scan_no_worse=scanok,time_threshold_pass=timepass,faster_than_plain_and_cuvs=faster,
            speedup_vs_full=ours['speedup_vs_full'],saved_active_peak_GiB=(ref['peak_active_MiB']-ours['peak_active_MiB'])/1024))
        for cc in sel['candidates']:
            mm=cc['name'];ss=sm[ds,mm];pp=records[ds,mm]['points']
            gain=min(r['recall_at10']-max(ordinary[r['batch'],r['top_c']],balanced[r['batch'],r['top_c']]) for r in pp)
            balance=ss['cluster_size_cv']<=ref['cluster_size_cv'] and ss['max_cluster_size']<=ref['max_cluster_size'] and ss['empty_clusters']<=ref['empty_clusters']
            timepass=ss['total_partition_s']<3 if ds=='SIFT' else ss['speedup_vs_full']>=(3 if ds=='LAION' else 5)
            faster=ss['total_partition_s']<min(sm[ds,'ordinary']['total_partition_s'],sm[ds,'balanced']['total_partition_s'])
            mt=[r for r in targets if r['dataset']==ds and r['method']==mm]
            scanpass=all(r['reached'] and (not ref_targets[r['batch'],r['target']]['reached'] or r['mean_scanned_vectors']<=ref_targets[r['batch'],r['target']]['mean_scanned_vectors']) for r in mt)
            configuration_gates.append(dict(dataset=ds,method=mm,refine=cc['config']['refine'],
                target_scan_no_worse_or_newly_reached=scanpass,
                all_with_scan_pass=bool(cc['quality_pass'] and gain>=0 and balance and timepass and faster and scanpass),
                time_s=ss['total_partition_s'],quality_pass=cc['quality_pass'],
                no_worse_than_plain_cuvs=gain>=0,balance_no_worse=balance,
                time_threshold_pass=timepass,faster_than_plain_cuvs=faster,
                e2e_quality_balance_time_pass=bool(cc['quality_pass'] and gain>=0 and balance and timepass and faster)))
    write_csv('BUILD_TRIALS.csv',builds);write_csv('PARTITION_SUMMARY.csv',summary);write_csv('ALL_POINTS.csv',points)
    write_csv('TARGET_SCAN.csv',targets);write_csv('ACCEPTANCE.csv',checks)
    write_csv('CONFIGURATION_GATES.csv',configuration_gates)
    labels={'full_scann':'Full GPU-ScaNN','ordinary':'Plain KMeans','spherical':'Spherical KMeans','balanced':'cuVS balanced','emeans':'E-means'}
    colors=['#666666','#E69F00','#009E73','#CC79A7','#D55E00','#0072B2','#56B4E9']
    def display(ds,m):
        if m in labels:return labels[m]
        cfg=records[ds,m]['builds'][0]['config']
        if cfg['refine']==0:return 'Warm only' if m.endswith('cg3') else 'Warm only (repeat)'
        return 'Ours CG3' if m.endswith('cg3') else 'Ours CG5'
    fig,ax=plt.subplots(2,3,figsize=(17,8))
    for col,ds in enumerate(('SIFT','LAION','GIST')):
        methods=list(labels)+([selected[ds],selected[ds].replace('_cg3','_cg5')] if ds in selected else [])
        methods=[m for m in methods if (ds,m) in sm]
        labs=[display(ds,m) for m in methods]
        for row,key,title in ((0,'total_partition_s','Partition time (s)'),(1,'peak_active_MiB','Active build peak (GiB)')):
            values=[sm[ds,m][key]/(1024 if row else 1) for m in methods]
            bars=ax[row,col].bar(range(len(methods)),values,color=colors[:len(methods)],
                yerr=[sm[ds,m]['std_s'] for m in methods] if row==0 else None, capsize=3)
            ax[row,col].bar_label(bars,fmt='%.2f',fontsize=8,padding=2)
            ax[row,col].margins(y=.15)
            ax[row,col].set_xticks(range(len(methods)),labs,rotation=30,ha='right',fontsize=8);ax[row,col].set_title(ds);ax[row,col].set_ylabel(title);ax[row,col].grid(axis='y',alpha=.2)
    fig.suptitle('Partition construction: same-run baselines and quality-selected configurations')
    fig.tight_layout();fig.savefig(OUT/'BUILD_MEMORY.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(16,4.5))
    for ax,ds in zip(axs,('SIFT','LAION','GIST')):
        methods=list(labels)+([selected[ds],selected[ds].replace('_cg3','_cg5')] if ds in selected else [])
        batch=1000 if ds=='GIST' else 10000
        for i,m in enumerate(methods):
            rr=[r for r in points if r['dataset']==ds and r['method']==m and r['batch']==batch]
            if rr:ax.plot([r['recall_at10'] for r in rr],[r['mean_scanned_vectors'] for r in rr],'-o',color=colors[i],label=display(ds,m),markersize=4)
        ax.set_xlabel('recall@10');ax.set_ylabel('Mean scanned vectors / query');ax.set_title(f'{ds}, queries={batch}');ax.grid(alpha=.25)
        if ax.lines:ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(OUT/'RECALL_SCAN.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(3,2,figsize=(13,13))
    for row,ds in enumerate(('SIFT','LAION','GIST')):
        for col,batch in enumerate((1000,10000)):
            ax=axs[row,col]
            if ds=='GIST' and batch==10000:
                ax.axis('off');ax.text(.5,.5,'GIST: 1,000 independent queries',ha='center');continue
            methods=list(labels)+([selected[ds],selected[ds].replace('_cg3','_cg5')] if ds in selected else [])
            for i,m in enumerate(methods):
                rr=[r for r in points if r['dataset']==ds and r['method']==m and r['batch']==batch]
                if rr:ax.plot([r['recall_at10'] for r in rr],[r['mean_scanned_vectors'] for r in rr],'-o',color=colors[i],label=display(ds,m),markersize=4)
            ax.set_xlabel('recall@10');ax.set_ylabel('Mean scanned vectors / query');ax.set_title(f'{ds}, queries={batch}');ax.grid(alpha=.25)
            if ax.lines:ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'RECALL_SCAN_ALL_BATCHES.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(16,4.5))
    for ax,ds in zip(axs,('SIFT','LAION','GIST')):
        for i,f in enumerate((.25,.5,1.)):
            rr=[sm[ds,f'w{w}_r{r}_f{f:g}_cg3'] for w,r in ((20,0),(15,3),(15,5),(20,5)) if (ds,f'w{w}_r{r}_f{f:g}_cg3') in sm]
            if rr:ax.plot([r['total_partition_s'] for r in rr],[r.get('max_recall_drop_pp',np.nan) for r in rr],'-o',label=f'frac={f}')
            for r in rr:ax.annotate(r['method'].split('_f')[0],(r['total_partition_s'],r.get('max_recall_drop_pp',np.nan)),fontsize=7,xytext=(3,3),textcoords='offset points')
        ax.axhline(.15,color='black',linestyle='--',linewidth=1);ax.set_xlabel('Partition time (s)');ax.set_ylabel('Worst Recall drop vs Full (pp)');ax.set_title(ds);ax.grid(alpha=.25)
        if ax.get_legend_handles_labels()[0]:ax.legend()
    fig.tight_layout();fig.savefig(OUT/'ABLATION_TIME_QUALITY.png',dpi=160);plt.close(fig)
    lines=['# A1/A3/A4 端到端分区消融','',f'完成 {len(records)}/54 组，{len(builds)} 次正式构建。GPU6 V100，单进程串行，每配置完整预热1次＋3次均值。',
        '只计分区训练、最终全量分配与倒排整理；排除量化、查询、IO/H2D/JIT。质量统一全维FP16扫描和FP32内积选簇。','',
        'A3/A4为4个warm/refine × 3个frac的完整交叉；先依据相对Full全部测点Recall损失≤0.15pp选最快者，若无达标者选最大损失最小者作诊断。选择使用本轮查询集，为探索性消融。','',
        '## A1：同期分区时间与活跃峰值','',
        '|数据集|方法|时间均值 s|标准差 s|train s|final assign s|活跃峰值 GiB|CV|最大簇|空簇|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for ds in ('SIFT','LAION','GIST'):
        methods=list(labels)+([selected[ds],selected[ds].replace('_cg3','_cg5')] if ds in selected else [])
        for m in methods:
            if (ds,m) not in sm:continue
            r=sm[ds,m];lines.append(f"|{ds}|{labels.get(m,m)}|{r['total_partition_s']:.3f}|{r['std_s']:.3f}|{r['train_s']:.3f}|{r['final_assign_s']:.3f}|{r['peak_active_MiB']/1024:.3f}|{r['cluster_size_cv']:.3f}|{r['max_cluster_size']}|{r['empty_clusters']}|")
    lines+=['','## 规格3.2验收','', '|数据集|选择配置|最大Recall下降 pp|Recall≤.15pp|快于Full|时间门槛|快于普通/cuVS|均衡三指标不恶化|','|---|---|---:|---|---:|---|---|---|']
    for r in checks:lines.append(f"|{r['dataset']}|{r['selected']}|{r['max_recall_drop_pp']:.3f}|{r['recall_pass']}|{r['speedup_vs_full']:.2f}×|{r['time_threshold_pass']}|{r['faster_than_plain_and_cuvs']}|{r['balance_all_metrics_no_worse']}|")
    lines+=['','最优配置若 refine=0，实际没有调用CG；对应CG5任务是同配置重复运行，不能用于证明CG5精度收益。精修为0的配置仍执行最终一次全量各向异性分配。',
            '', '## 目标Recall的实测扫描成本','',
            '|数据集|方法|query数|目标Recall|实测Recall|top_c|平均扫描量|','|---|---|---:|---:|---:|---:|---:|']
    for ds in ('SIFT','LAION','GIST'):
        methods=list(labels)+([selected[ds],selected[ds].replace('_cg3','_cg5')] if ds in selected else [])
        for r in targets:
            if r['dataset']!=ds or r['method'] not in methods:continue
            actual=f"{100*r['actual_recall']:.3f}%" if r['reached'] else '未达标'
            scan=f"{r['mean_scanned_vectors']:.1f}" if r['reached'] else '—'
            lines.append(f"|{ds}|{r['method']}|{r['batch']}|{r['target']:.2f}|{actual}|{r['top_c'] or '—'}|{scan}|")
    lines+=['','## 全部配置','', '|数据集|配置|时间 s|最大Recall下降 pp|原目标损失|','|---|---|---:|---:|---:|']
    for r in summary:lines.append(f"|{r['dataset']}|{r['method']}|{r['total_partition_s']:.3f}|{r.get('max_recall_drop_pp',float('nan')):.3f}|{r['anisotropic_loss']:.3f}|")
    lines+=['','## 质量原始点与达标扫描量','', '|数据集|方法|query数|top_c|FP16 Recall@10|候选覆盖率@10|平均扫描量|','|---|---|---:|---:|---:|---:|---:|']
    for ds in ('SIFT','LAION','GIST'):
        methods=list(labels)+([selected[ds],selected[ds].replace('_cg3','_cg5')] if ds in selected else [])
        for r in points:
            if r['dataset']==ds and r['method'] in methods:lines.append(f"|{ds}|{r['method']}|{r['batch']}|{r['top_c']}|{r['recall_at10']*100:.3f}%|{r['candidate_coverage_at10']*100:.3f}%|{r['mean_scanned_vectors']:.1f}|")
    lines+=['','所有达标扫描量见 TARGET_SCAN.csv：仅取四个实测预算中达标点，无达标则留空，不进行外推。','','## 范围与复现','',
        '- 质量使用每配置第3次分区；3次原始耗时、训练轨迹、显存都保留。未挑最快构建。',
        '- RESULT.manifest 中继承的旧partition/center/label指纹仅描述数据加载源缓存；本轮实际新分区在partition_cache字段，最终中心/标签指纹见OUTPUT_PARTITION_HASHES.json。输入base/query/GT指纹用于核对三方法共同数据。',
        '- Plain/Spherical是受控GPU实现，cuVS与E-means为原生工程参考；原生初始化/轮数策略不同。',
        '- Full使用现有完整损失缓存＋增量统计＋分组Cholesky。新方法减少样本/轮数且改变求解，速度收益需结合质量判读。',
        '- FP16评分有数值舍入，候选覆盖率与最终Recall分开。GIST零向量按协议保留，方向目标只计非零行。',
        '- PyTorch活跃分配与cuVS RMM/CuPy统一分配器计量分别记录；均排除池预留和未追踪CUDA上下文。',
        '- A2/A5的中心误差不能代替本轮质量；不同完整分区的中心ID无一一对应，不计算跨训练轨迹的直接中心差。',
        '- 历史9.554/24.180秒含其他索引阶段，本报告只用同期纯分区基线。',
        '- 三数据集无OOD T2I。LAION为990448 base，不能标作严格1M。',
        '', '实现与口径：baseline/partition_opt/E2E_PROTOCOL.md、trainer.py、native.py、cuvs_worker.py、bench_partition.py、run_e2e.py。',
        '图：BUILD_MEMORY.png、RECALL_SCAN.png、RECALL_SCAN_ALL_BATCHES.png、ABLATION_TIME_QUALITY.png。',
        'CSV：BUILD_TRIALS.csv、PARTITION_SUMMARY.csv、ALL_POINTS.csv、TARGET_SCAN.csv、ACCEPTANCE.csv、CONFIGURATION_GATES.csv。',
        '原始：<dataset>/<configuration>/RESULT.json 与 RUN.log；分区保存在 .cache/partition_opt/e2e/（不上传）。']
    final_rows=[]
    headline=['## 综合验收后的代表配置','', '下面优先选择同时满足Recall、普通/cuVS对照、均衡、时间及达标扫描量检查的最快配置；无全部通过项则保留原Recall优先选择，并明确标记。此表不改变原SELECTION.json的预定选择规则。','', '|数据集|配置|时间 s|相对Full加速|最大Recall下降 pp|综合通过|','|---|---|---:|---:|---:|---|']
    for ds in ('SIFT','LAION','GIST'):
        if ds not in selected:continue
        eligible=[g for g in configuration_gates if g['dataset']==ds and g['all_with_scan_pass']]
        m=min(eligible,key=lambda g:g['time_s'])['method'] if eligible else selected[ds]
        r=sm[ds,m]
        final_rows.append(dict(dataset=ds,method=m,all_gates_pass=bool(eligible),partition_s=r['total_partition_s'],speedup=r['speedup_vs_full'],max_recall_drop_pp=r['max_recall_drop_pp'],peak_active_GiB=r['peak_active_MiB']/1024))
        headline.append(f"|{ds}|{m}|{r['total_partition_s']:.3f}|{r['speedup_vs_full']:.2f}×|{r['max_recall_drop_pp']:.3f}|{bool(eligible)}|")
    headline+=['','负的Recall下降表示所有测点均有提升。refine=0配置不调用CG；图BUILD_MEMORY和RECALL_SCAN仍展示预定Recall优先选择。详细原因见INTERPRETATION.md。','']
    lines[7:7]=headline
    write_csv('FINAL_REPRESENTATIVES.csv',final_rows)
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    dump(OUT/'AUDIT.json',dict(configs=len(records),builds=len(builds),input_fingerprints_identical=all(len(v)==1 for v in hashes.values()),
        quality_points=len(points),complete=len(records)==54,acceptance=checks))
    positive_rows=[]
    explain=['# A1/A3/A4：实验目的、结果与解释','',
        '## 本轮回答什么问题','',
        'A2/A5已经验证了固定分配下一次CG求解的效率。本轮进一步检查：用较少样本做球面热启动，再用有限次各向异性更新，最后给全部数据重新分簇，是否能同时缩短完整分区时间并保持后续检索质量。',
        '', '每个数据集有5个同期基线、12个CG3参数组合，以及选定参数下的CG5对照。每组从头构建4次，第一次预热、后三次计时；质量使用第三次正式分区。',
        '', '## 各数据集结果','']
    for ch in checks:
        ds=ch['dataset'];m=ch['selected'];z=records[ds,m];cfg=z['builds'][0]['config'];o=sm[ds,m];r=sm[ds,'full_scann']
        explain += [f'### {ds}', '',
            f"选中 frac={cfg['frac']:g}、warm={cfg['warm']}、refine={cfg['refine']}。总分区时间 **{o['total_partition_s']:.3f}±{o['std_s']:.3f}秒**，Full为{r['total_partition_s']:.3f}秒，加速{ch['speedup_vs_full']:.2f}×；活跃峰值{o['peak_active_MiB']/1024:.3f} GiB，Full为{r['peak_active_MiB']/1024:.3f} GiB。",
            '',f"全部同预算测点最大Recall下降为 **{ch['max_recall_drop_pp']:.3f}个百分点**，0.15个百分点门槛{'通过' if ch['recall_pass'] else '未通过'}；相对普通/cuVS最小Recall差为{ch['min_gain_vs_plain_cuvs_pp']:+.3f}个百分点。",
            '',f"簇大小CV {r['cluster_size_cv']:.3f}→{o['cluster_size_cv']:.3f}；最大簇{r['max_cluster_size']}→{o['max_cluster_size']}；空簇{r['empty_clusters']}→{o['empty_clusters']}。规格要求的三个均衡指标同时不恶化：{'通过' if ch['balance_all_metrics_no_worse'] else '未通过'}。",
            '']
        full_points={(p['batch'],p['top_c']):p['recall_at10'] for p in records[ds,'full_scann']['points']}
        spherical_gains=[p['recall_at10']-full_points[p['batch'],p['top_c']] for p in records[ds,'spherical']['points']]
        if min(spherical_gains)>0:
            explain += [f"本轮球面KMeans在全部预算下比Full的Recall高{100*min(spherical_gains):.3f}–{100*max(spherical_gains):.3f}个百分点。相对Full通过质量门槛，只能说明保住这一对照的质量；算法选择还需同时看球面、普通和cuVS曲线。",'']
        if cfg['refine']==0:
            explain += ['该最优项没有执行CG或各向异性中心精修。加速来自子采样、短轮数球面训练，以及取消Full路径的完整损失/二阶统计缓存；最终标签仍用各向异性损失重新计算。匹配CG5任务在此退化为同算法的独立重复，差异反映原子累加及计时波动。','']
        else:
            cg5=m.replace('_cg3','_cg5')
            if (ds,cg5) in sm:
                z5=sm[ds,cg5]
                explain += [f"同参数CG5耗时{z5['total_partition_s']:.3f}秒，最大Recall下降{z5['max_recall_drop_pp']:.3f}个百分点。由此评估增加求解步数的实际质量收益；A1整条流程的加速不能全归因于CG，因为训练样本数与迭代轮数同时改变。",'']
        positive=[(nm,zz) for (dd,nm),zz in records.items() if dd==ds and nm.endswith('_cg3') and zz['builds'][0]['config']['refine']>0 and sm[dd,nm].get('max_recall_drop_pp',1e9)<=.15]
        if positive:
            best=min(positive,key=lambda t:sm[ds,t[0]]['total_partition_s']);v=sm[ds,best[0]]
            gate=next(g for g in configuration_gates if g['dataset']==ds and g['method']==best[0])
            positive_rows.append(dict(dataset=ds,method=best[0],partition_s=v['total_partition_s'],speedup=v['speedup_vs_full'],max_recall_drop_pp=v['max_recall_drop_pp'],peak_active_GiB=v['peak_active_MiB']/1024,all_quality_balance_time_pass=gate['e2e_quality_balance_time_pass']))
            explain += [f"如果限定必须执行各向异性精修，最快达标配置为 `{best[0]}`：{v['total_partition_s']:.3f}秒，最大Recall下降{v['max_recall_drop_pp']:.3f}个百分点。它保留在完整消融表中，未替换预先确定的选择规则。",'']
        elif cfg['refine']==0:
            explain += ['本网格中执行精修的CG3配置没有通过全部测点质量门槛。','']
        allpass=[r for r in configuration_gates if r['dataset']==ds and r['e2e_quality_balance_time_pass']]
        if allpass:
            ap=min(allpass,key=lambda r:r['time_s'])
            explain += [f"进一步逐项检查规格中的Recall、优于普通/cuVS、簇均衡与时间条件，本网格有{len(allpass)}个配置同时通过，最快为 `{ap['method']}`（{ap['time_s']:.3f}秒）。这是完整验收的补充分析，原先仅按Recall选择的结果仍保留。详见CONFIGURATION_GATES.csv；目标扫描量另见TARGET_SCAN.csv。",'']
        else:
            explain += ['本网格暂无同时通过Recall、普通/cuVS对照、簇均衡和时间全部条件的配置。逐项结果见CONFIGURATION_GATES.csv。','']
        strict=[g for g in configuration_gates if g['dataset']==ds and g['all_with_scan_pass']]
        if strict:
            st=min(strict,key=lambda r:r['time_s'])
            explain += [f"若进一步要求实测达标扫描量不增加，最快同时满足项为 `{st['method']}`（{st['time_s']:.3f}秒）。Full在某目标未达标时，只要求新配置达到该目标，不虚构扫描量比值。",'']
        else:
            explain += ['进一步加入达标扫描量不增加的检查后，本网格没有全部通过的配置。','']
    explain += ['## 如何读验收结果','',
        '- Recall门槛、时间目标、扫描成本和簇均衡分别验收。只有同时满足相应要求才能称该项通过；不能用某个高Recall点代替全部预算检查。',
        '- mean_scanned_vectors@目标从32/48/64/96四档实际点中选取，未达到目标则为“未达标”。它不是对连续曲线插值得到的估计。',
        '- 当前FP16扫描器直接使用全维原向量、无量化压缩；FP16输入舍入仍可能影响最终Top-10，因此同时报告候选覆盖率。',
        '- 原生cuVS和E-means采用各自训练策略，受控三方法共享初始样本。速度对比包含不同训练策略的影响，分区质量用于检查这一取舍。',
        '', '## 显存优势应如何归因','',
        '本轮Full保留N×K损失缓存与K×D×D统计缓存。新路径同时取消完整损失缓存、改用matrix-free求解，并可能只训练部分样本。因此端到端峰值下降是整条流程的共同结果。单独CG的贡献应引用A2固定分配对照：相对缓存Cholesky，LAION/GIST新增峰值减少约2.44/7.85 GiB；相对分组Cholesky，约0.58/1.43 GiB。必须注明比较的是哪种Cholesky实现。',
        '', '## 结论范围','',
        '实验输出足以判断本轮参数网格是否通过规格3.2；尚未新增查询QPS测量、其他seed或独立验证集参数选择。查询训练严格只使用base。后续配置选择与质量结论应以本轮实测为准，不能仅用A2/A5很小的中心误差推断整个迭代过程的Recall。',
        '', '原始数据与表格见 REPORT.md、PARTITION_SUMMARY.csv、ALL_POINTS.csv、TARGET_SCAN.csv、ACCEPTANCE.csv；每配置原始RESULT.json包含三次耗时、迭代轨迹及最终分区审计。']
    write_csv('POSITIVE_REFINE.csv',positive_rows)
    (OUT/'INTERPRETATION.md').write_text('\n'.join(explain)+'\n')

if __name__=='__main__':main()
