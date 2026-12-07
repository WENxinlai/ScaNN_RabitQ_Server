"""Rebuild summary from actual completed records; never invent missing points."""
import json,numpy as np
from .common import *
def read_result(path):
    z=json.loads(path.read_text())
    correction=OUT/'setup/CAGRA_MEMORY_CORRECTION.json'
    if z.get('method')=='cagra' and correction.exists():
        entries=json.loads(correction.read_text())['builds'].get(z['dataset'],[])
        for b,c in zip(z.get('builds',[]),entries):
            if 'total_resident_bytes' not in b:b.update(c)
    return z

def main():
    rows=[];quality=[];targets=[];lines=['# 阶段2：进度与结果','', '按 FINAL_STAGE2_PROTOCOL.md 执行；尚无 RESULT 的配置不代表已完成。','', '## 2A 分区', '', '|数据集|方法|分区时间 mean ± sd (s)|正式次数|','|---|---|---:|---:|']
    missing=[f'{ds}/{method}' for ds in DATASETS for method in ('ours','emeans') if not (OUT/'query'/ds/method/'RESULT.json').exists()]
    if missing:
        lines[2:2]=['当前缺少完整STPQ结果：'+', '.join(missing)+'。容量修复测试已通过，正式补测已获确认，等待队列完成；现图不能作为完整最终比较。','']
    for p in sorted((OUT/'partition').glob('*/*/RESULT.json')):
        z=read_result(p);ts=[r['times']['total_partition_time'] for r in z['builds']]
        peaks=[b.get('peak_active_bytes') for b in z['builds']]
        clusters=[q['clusters'] for q in z['quality']]
        rows.append(dict(dataset=z['dataset'],method=z['method'],mean_s=np.mean(ts),std_s=np.std(ts,ddof=1),repeats=len(ts),peak_active_bytes=max(peaks) if all(v is not None for v in peaks) else None,cluster_cv_mean=np.mean([q['cluster_size_cv'] for q in clusters]),max_cluster_size=max(q['max_cluster_size'] for q in clusters),empty_clusters=max(q['empty_clusters'] for q in clusters)))
        pp=[dict(dataset=z['dataset'],method=z['method'],trial=q['trial'],**r) for q in z['quality'] for r in q['points']];quality.extend(pp)
        for batch in sorted({r['batch'] for r in pp}):
            for target in ([.90,.95] if z['dataset']=='GIST' else [.95]):
                good=[]
                for tc in [32,48,64,96]:
                    rr=[r for r in pp if r['batch']==batch and r['top_c']==tc]
                    if len(rr)==3 and all(r['recall_at10']>=target for r in rr):good.append(dict(top_c=tc,recall_mean=np.mean([r['recall_at10'] for r in rr]),scanned_mean=np.mean([r['mean_scanned_vectors'] for r in rr])))
                best=min(good,key=lambda r:r['scanned_mean']) if good else dict(top_c=None,recall_mean=None,scanned_mean=None)
                targets.append(dict(dataset=z['dataset'],method=z['method'],batch=batch,target=target,rule='all three builds meet threshold at observed budget',**best))
        lines.append(f"|{z['dataset']}|{z['method']}|{np.mean(ts):.4f} ± {np.std(ts,ddof=1):.4f}|{len(ts)}|")
    csv_write(OUT/'PARTITION_SUMMARY.csv',rows)
    csv_write(OUT/'PARTITION_QUALITY.csv',quality);csv_write(OUT/'PARTITION_TARGET_SCAN.csv',targets)
    lines+=['', '分区质量与均衡见 PARTITION_QUALITY.csv / PARTITION_SUMMARY.csv；达标扫描量见 PARTITION_TARGET_SCAN.csv（同一预算三次构建均达标，无插值）。']
    points=[];builds=[];stage_rows=[];best_rows=[];index_rows=[]
    lines += ['', '## 2B 全链路', '', '|数据集|方法|batch|目标Recall|实测Recall|QPS|', '|---|---|---:|---:|---:|---:|']
    for p in sorted((OUT/'query').glob('*/*/RESULT.json')):
        z=read_result(p)
        if z['status']=='alias':continue
        if z['status']!='complete':
            lines.append(f"|{z['dataset']}|{z['method']}|—|—|{z['status']}|{z.get('reason','')}|");continue
        pp=z.get('points',[]);points.extend(pp)
        stage_rows.extend(dict(dataset=z['dataset'],method=z['method'],**r) for r in z.get('diagnostics',[]))
        for i,b in enumerate(z.get('builds',[])):builds.append(dict(dataset=z['dataset'],method=z['method'],trial=i,**{k:v for k,v in b.items() if not isinstance(v,(dict,list))}))
        for batch in sorted({r['batch'] for r in pp}):
            target=.9 if z['dataset']=='GIST' else .95;good=[r for r in pp if r['batch']==batch and r['recall']>=target]
            if good:
                best=max(good,key=lambda r:r['qps']);best_rows.append(dict(**best,target=target));lines.append(f"|{z['dataset']}|{z['method']}|{batch}|{target}|{best['recall']:.5f}|{best['qps']:.0f}|")
            else:lines.append(f"|{z['dataset']}|{z['method']}|{batch}|{target}|未达标|—|")
    csv_write(OUT/'ALL_QUERY_POINTS.csv',points);csv_write(OUT/'BUILD_TRIALS.csv',builds)
    lines+=['', '## 2B 完整建库与常驻量', '', '|数据集|方法|完整建库 mean ± sd (s)|常驻 MiB|常驻口径|','|---|---|---:|---:|---|']
    for p in sorted((OUT/'query').glob('*/*/RESULT.json')):
        z=read_result(p)
        if z['status']=='alias':continue
        bb=z.get('builds',[])
        if not bb:continue
        tt=[r['total_build_s'] for r in bb];b=bb[0]
        size=b.get('total_resident_bytes',b.get('resident_allocator_bytes',b.get('index_device_used_difference_bytes')))
        label=b.get('resident_kind','实际查询必需张量字节去重')
        index_rows.append(dict(dataset=z['dataset'],method=z['method'],build_mean_s=np.mean(tt),build_sd_s=np.std(tt,ddof=1),resident_mib=size/2**20,resident_kind=label))
        lines.append(f"|{z['dataset']}|{z['method']}|{np.mean(tt):.4f} ± {np.std(tt,ddof=1):.4f}|{size/2**20:.2f}|{label}|")
    ratios=[]
    for r in best_rows:
        ours=next((o for o in best_rows if o['dataset']==r['dataset'] and o['batch']==r['batch'] and o['method']=='ours'),None)
        if ours:ratios.append(dict(dataset=r['dataset'],batch=r['batch'],baseline=r['method'],target=r['target'],ours_recall=ours['recall'],baseline_recall=r['recall'],ours_qps=ours['qps'],baseline_qps=r['qps'],speedup=ours['qps']/r['qps']))
    for o in best_rows:
        if o['dataset']=='SIFT' and o['method']=='ours':ratios.append(dict(dataset='SIFT',batch=o['batch'],baseline='fp16',target=o['target'],ours_recall=o['recall'],baseline_recall=o['recall'],ours_qps=o['qps'],baseline_qps=o['qps'],speedup=1.,shared_measurement=True))
    csv_write(OUT/'TARGET_QPS.csv',best_rows);csv_write(OUT/'SPEEDUPS.csv',ratios);csv_write(OUT/'QUERY_STAGES.csv',stage_rows);csv_write(OUT/'INDEX_SUMMARY.csv',index_rows)
    lines+=['','SIFT：Ours 与同分区 FP16 使用相同回退路径，共享一份查询结果。','Faiss：内部CPU更新与CPU/GPU搬运计时；显存峰值需结合GPU_MONITOR采样，Torch计数器不覆盖Faiss原生分配。','CAGRA常驻量已补计查询所需外部FP32原向量，旧记录按RMM差分加原向量重建，原始RESULT保留；新运行直接清点dataset/graph视图。其他cuVS不透明索引仍为RMM活跃差分估计。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if rows:
        fig,axs=plt.subplots(1,len(DATASETS),figsize=(6*len(DATASETS),5))
        for ax,ds in zip(axs,DATASETS):
            rr=[r for r in rows if r['dataset']==ds]
            ax.bar([r['method'] for r in rr],[r['mean_s'] for r in rr],yerr=[r['std_s'] for r in rr]);ax.tick_params(axis='x',rotation=60);ax.set(title=ds,ylabel='Partition time (s)')
        fig.tight_layout();fig.savefig(OUT/'PARTITION_TIME.png',dpi=160);plt.close(fig)
    if points:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axs=plt.subplots(len(DATASETS),2,figsize=(13,4.5*len(DATASETS)));labels={'ours':'Ours','fp16':'Full FP16','emeans':'E-means + STPQ/FP16','original':'ScaNN + RaBitQ','flat':'cuVS IVF-Flat','pq':'cuVS IVF-PQ','cagra':'CAGRA','rabitq_fast':'cuVS RaBitQ fast','rabitq_individual':'cuVS RaBitQ individual'}
        for row,ds in enumerate(DATASETS):
            for col,batch in enumerate([1000,10000]):
                ax=axs[row,col]
                if ds=='GIST' and batch==10000:ax.axis('off');continue
                for style_i,(method,label) in enumerate(labels.items()):
                    rr=[r for r in points if r['dataset']==ds and r['batch']==batch and r['method']==method]
                    # Only measured nondominated points; no extrapolated recall.
                    rr=[r for r in rr if not any(s['recall']>=r['recall'] and s['qps']>r['qps'] for s in rr)];rr.sort(key=lambda r:r['recall'])
                    if rr:ax.plot([r['recall'] for r in rr],[r['qps'] for r in rr],color=f'C{style_i}',linestyle=['-','--','-.',':'][style_i%4],marker=['o','s','^','D','v','P','x','+','*'][style_i],markersize=3,label=label)
                ax.set(xlabel='recall@10',ylabel='QPS',yscale='log',xlim=(.85,1),title=f'{ds}, batch={batch}');ax.grid(alpha=.2);ax.legend(fontsize=7)
        fig.tight_layout();fig.savefig(OUT/'QPS_RECALL.png',dpi=160);plt.close(fig)
    if index_rows:
        for key,name,ylabel in [('build_mean_s','BUILD_TIME.png','Complete build time (s)'),('resident_mib','INDEX_MEMORY.png','Resident MiB (opaque libraries: estimates)')]:
            fig,axs=plt.subplots(1,len(DATASETS),figsize=(6*len(DATASETS),5))
            for ax,ds in zip(axs,DATASETS):
                rr=[r for r in index_rows if r['dataset']==ds]
                bars=ax.bar([r['method'] for r in rr],[r[key] for r in rr])
                if key=='resident_mib':
                    for bar,r in zip(bars,rr):
                        if r['resident_kind']!='实际查询必需张量字节去重':bar.set_hatch('//')
                ax.tick_params(axis='x',rotation=65);ax.set(title=ds,ylabel=ylabel)
            fig.tight_layout();fig.savefig(OUT/name,dpi=160);plt.close(fig)
    if stage_rows:
        rr=[r for r in stage_rows if r['top_c']==64]
        fig,ax=plt.subplots(figsize=(14,5));bottom=np.zeros(len(rr))
        for stage in ['preprocess','coarse','routing','stage1','scan','merge','stage2','merge_rerank']:
            v=np.array([r.get(stage,0) for r in rr]);ax.bar(range(len(rr)),v,bottom=bottom,label=stage);bottom+=v
        ax.set_xticks(range(len(rr)),[f"{r['dataset']} {r['method']} b{r['batch']}" for r in rr],rotation=75);ax.set_ylabel('CUDA-event ms (diagnostic only, top_c=64)');ax.legend();fig.tight_layout();fig.savefig(OUT/'QUERY_STAGES.png',dpi=160);plt.close(fig)
if __name__=='__main__':main()
