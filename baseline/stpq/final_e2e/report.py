"""Rebuild summary from actual completed records; never invent missing points."""
import json,numpy as np
from .common import *
def read_result(path):
    z=json.loads(path.read_text())
    z.setdefault('dataset',path.parent.parent.name);z.setdefault('method',path.parent.name)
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
    # New presentation versions preserve all prior publication figures.
    from baseline.stpq.plot_final_results import render
    partition_plot=[dict(r,peak_gib=r['peak_active_bytes']/2**30 if r['peak_active_bytes'] is not None else None) for r in rows]
    render(OUT/'presentation',partition_plot,index_rows,points,stage_rows,list(DATASETS))
if __name__=='__main__':main()
