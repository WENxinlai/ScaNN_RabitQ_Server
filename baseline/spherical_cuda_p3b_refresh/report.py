"""CPU-only audited refresh of the two historical partition figures."""
import csv,json,math,statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *
from baseline.stpq.plot_style import line_kwargs,style,PARTITION_ORDER

def read(p):
    return list(csv.DictReader(p.open()))
def save(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fields,lineterminator="\n");w.writeheader();w.writerows(rows)
def frontier(rows):
    selected=[];best=math.inf
    for r in sorted(rows,key=lambda r:(-float(r['recall_at10']),float(r['mean_scanned_vectors']))):
        cost=float(r['mean_scanned_vectors'])
        if cost<best: selected.append(r);best=cost
    return list(reversed(selected))
def table(rows,fields):
    return '| '+' | '.join(fields)+' |\n|'+ '|'.join(['---']*len(fields))+'|\n'+''.join('| '+' | '.join(str(r[k]) for k in fields)+' |\n' for r in rows)

def main():
    assert json.loads((OUT/'QUEUE_STATUS.json').read_text())['status']=='complete'
    records=[json.loads((OUT/'runs'/f'{ds}_f{frac:g}'/'RESULT.json').read_text()) for ds in DATASETS for frac in FRACS]
    measured=[dict(dataset=z['dataset'],method='spherical',frac=z['frac'],source=z['source'],**p) for z in records for p in z['points']]
    assert len(measured)==24
    for r in measured:
        for k in ['recall_at10','candidate_coverage_at10','mean_scanned_vectors','p95_scanned_vectors']:
            assert math.isfinite(r[k])
        assert 0<=r['recall_at10']<=r['candidate_coverage_at10']+1e-7<=1+1e-7
        assert abs(r['total_candidate_accesses']/r['batch']-r['mean_scanned_vectors_fp64'])<1e-9
    save('QUALITY_POINTS.csv',measured)
    half=[r for r in measured if r['frac']==.5];save('HALF_QUALITY.csv',half)
    old=read(OLD_QUALITY/'ALL_POINTS.csv')
    methods=['spherical','ordinary','balanced','emeans','full_scann']
    archived=[r for r in old if r['dataset'] in DATASETS and r['method'] in methods[1:] and int(r['batch']) in [1000,10000]]
    assert len(archived)==48
    source_files={OLD_QUALITY/'ALL_POINTS.csv',OLD_TIME/'PARTITION_SUMMARY.csv',P3B/'FORMAL_TRIALS.csv'}
    source_files.update(OLD_QUALITY/ds/'spherical/RESULT.json' for ds in DATASETS)
    for r in archived:
        path=OLD_QUALITY/r['dataset']/r['method']/'RESULT.json';source_files.add(path)
        z=json.loads(path.read_text());ref=next(p for p in z['points'] if p['batch']==int(r['batch']) and p['top_c']==int(r['top_c']))
        for k in ['recall_at10','candidate_coverage_at10','mean_scanned_vectors','p95_scanned_vectors']:assert float(r[k])==ref[k]
    points=[dict(r,source='archived_unchanged') for r in archived]+[r for r in measured if r['frac']==1]
    save('PLOT_INPUT_POINTS.csv',points)
    fig,axes=plt.subplots(2,2,figsize=(14,10));handles={};pareto=[]
    for ax,(ds,batch) in zip(axes.flat,[('LAION',1000),('LAION',10000),('GIST',1000),(None,None)]):
        if ds is None:
            ax.axis('off');ax.text(.5,.5,'GIST has 1,000 independent queries.\n\nOurs: full-data training, exactly 20 iterations.\nHalf-sampling quality is reported separately.\n\nLower candidate-access cost at a given recall\nindicates better partition / routing quality.',ha='center',va='center',fontsize=12);continue
        for m in methods:
            rows=[r for r in points if r['dataset']==ds and r['method']==m and int(r['batch'])==batch];assert len(rows)==4
            front=frontier(rows);pareto.extend(front)
            for a,b in zip(front,front[1:]):assert float(a['recall_at10'])<float(b['recall_at10']) and float(a['mean_scanned_vectors'])<float(b['mean_scanned_vectors'])
            kw=line_kwargs(m,context='partition')
            if m=='spherical':kw.update(label='Spherical K-Means (Ours CUDA, 20 iterations)',linewidth=2.5)
            if m=='full_scann':kw['linestyle']='--'
            line,=ax.plot([float(r['recall_at10']) for r in front],[float(r['mean_scanned_vectors']) for r in front],**kw);handles.setdefault(kw['label'],line)
        ax.set(title=f'{ds} '+('990,448' if ds=='LAION' else '1M')+f', queries={batch:,}',xlabel='recall@10',ylabel='Mean scanned vectors / query');ax.grid(alpha=.22)
    fig.suptitle('Partition quality: recall versus candidate-access cost',fontsize=16,y=.99)
    fig.legend(handles.values(),handles.keys(),loc='upper center',bbox_to_anchor=(.5,.96),ncol=2,frameon=False)
    fig.text(.5,.018,'Shared full-dimensional FP16 scanner; FP32 inner-product routing; top_c = 32 / 48 / 64 / 96.\nStrict observed Pareto points; segments guide the eye only. Other methods retain archived configurations.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.06,1,.90),h_pad=2);fig.savefig(OUT/'RECALL_SCAN_ALL_BATCHES.png',dpi=160);plt.close(fig)
    save('PARETO_POINTS.csv',pareto)
    deltas=[]
    for r in measured:
        prev=next(a for a in old if a['dataset']==r['dataset'] and a['method']=='spherical' and int(a['batch'])==r['batch'] and int(a['top_c'])==r['top_c'])
        full=next(a for a in measured if a['dataset']==r['dataset'] and a['frac']==1 and a['batch']==r['batch'] and a['top_c']==r['top_c'])
        deltas.append(dict(dataset=r['dataset'],frac=r['frac'],batch=r['batch'],top_c=r['top_c'],recall=r['recall_at10'],old_up_to_100_recall=float(prev['recall_at10']),delta_vs_old_pp=100*(r['recall_at10']-float(prev['recall_at10'])),delta_vs_new_full_pp=100*(r['recall_at10']-full['recall_at10']),mean_scanned_vectors=r['mean_scanned_vectors'],old_mean_scanned_vectors=float(prev['mean_scanned_vectors'])))
    save('QUALITY_DELTA.csv',deltas)
    times=[r for r in read(OLD_TIME/'PARTITION_SUMMARY.csv') if r['dataset'] in DATASETS]
    raw=read(P3B/'FORMAL_TRIALS.csv');buildrows=[];speed=[]
    for row in times:
        ds=row['dataset'];m=row['method']
        if m in ['spherical_f1','spherical_f05']:
            frac=1. if m=='spherical_f1' else .5
            trials=[r for r in raw if r['dataset']==ds and float(r['frac'])==frac and r['variant']=='b3_dual_stream_overlap'];assert len(trials)==3
            values=[float(r['seconds']) for r in trials]
            row.update(mean_s=statistics.mean(values),std_s=statistics.stdev(values),peak_gib=max(float(r['nvml_peak_mib']) for r in trials)/1024,repeats=3,label=f'Spherical K-Means (Ours CUDA, frac={frac:g})',parameters=json.dumps(dict(k=2000,iterations=20,seed=100,batch_size=8192,frac=frac)),source='V100/spherical_cuda_p3b/FORMAL_TRIALS.csv',measurement_source='P3B_archived_raw_reaggregated')
            z=next(z for z in records if z['dataset']==ds and z['frac']==frac)
            row.update(cv=z['clusters']['cluster_size_cv'],max_cluster=z['clusters']['max_cluster_size'],empty=z['clusters']['empty_clusters'])
            for t in trials:buildrows.append(dict(dataset=ds,method=m,trial=t['trial'],seconds=t['seconds'],gpu_uuid=t['gpu_uuid'],source=t['source_file']))
        else:
            path=ROOT/row['source'];source_files.add(path);z=json.loads(path.read_text());vals=[b['times']['total_partition_time'] for b in z['builds']]
            assert len(vals)==3 and abs(statistics.mean(vals)-float(row['mean_s']))<1e-10 and abs(statistics.stdev(vals)-float(row['std_s']))<1e-10
            row['measurement_source']='historical_bar_unchanged'
            for i,v in enumerate(vals):buildrows.append(dict(dataset=ds,method=m,trial=i,seconds=v,gpu_uuid='archived',source=row['source']))
    save('PARTITION_SUMMARY.csv',times);save('BUILD_TRIALS.csv',buildrows)
    fig,axes=plt.subplots(1,2,figsize=(16,6.5));handles=[]
    for ax,ds in zip(axes,DATASETS):
        for i,m in enumerate(PARTITION_ORDER):
            r=next(r for r in times if r['dataset']==ds and r['method']==m);s=style(m,context='partition');mean=float(r['mean_s']);sd=float(r['std_s'])
            bar=ax.bar(i,mean,yerr=sd,capsize=3,color=s.color,hatch=s.hatch,edgecolor='black',linewidth=.7,label=r['label']);ax.text(i,mean+sd+.12,f'{mean:.2f}',ha='center',va='bottom',fontsize=10)
            if ds==DATASETS[0]:handles.append(bar)
        ax.set_title(ds);ax.set_ylabel('Seconds; mean ± SD, 3 builds');ax.set_xticks(range(8));ax.set_xticklabels(['Ours CUDA\nfull','Ours CUDA\nhalf','Faiss\nfull','Faiss\nhalf','cuVS','Ordinary\nK-Means','ScaNN\nCG3','E-means'],fontsize=9);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.set_ylim(0,ax.get_ylim()[1]*1.12)
        e=float(next(r['mean_s'] for r in times if r['dataset']==ds and r['method']=='emeans'))
        for m in ['spherical_f1','spherical_f05']:
            r=next(r for r in times if r['dataset']==ds and r['method']==m);speed.append(dict(dataset=ds,frac=1 if m=='spherical_f1' else .5,mean_s=float(r['mean_s']),std_s=float(r['std_s']),emeans_mean_s=e,speedup_mean=e/float(r['mean_s'])))
    fig.suptitle('Partition Preparation Time (Training + Final Assignment + Layout)',fontsize=16,y=.99)
    fig.legend(handles,[b.get_label() for b in handles],loc='upper center',bbox_to_anchor=(.5,.95),ncol=4,fontsize=9,frameon=False)
    fig.text(.5,.02,'Ours CUDA: exactly 20 iterations, K=2000. Other bars preserve archived values and training settings.\nHistorical measurements, not a same-day timing rerun; see REPORT.md for configuration differences.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.09,1,.84));fig.savefig(OUT/'PARTITION_TIME.png',dpi=160);plt.close(fig)
    save('TIME_COMPARISON.csv',speed)
    full=[r for r in deltas if r['frac']==1]
    summary=[]
    for ds in DATASETS:
        rows=[r for r in full if r['dataset']==ds];summary.append(dict(dataset=ds,min_delta_pp=f"{min(r['delta_vs_old_pp'] for r in rows):+.3f}",max_delta_pp=f"{max(r['delta_vs_old_pp'] for r in rows):+.3f}"))
    half_table=[dict(dataset=r['dataset'],Q=r['batch'],top_c=r['top_c'],recall=f"{r['recall']:.6f}",delta_vs_full_pp=f"{r['delta_vs_new_full_pp']:+.3f}",scanned=f"{r['mean_scanned_vectors']:.2f}") for r in deltas if r['frac']==.5]
    (OUT/'HALF_QUALITY.md').write_text('# 半采样分区质量（不加入主图）\n\n'+table(half_table,['dataset','Q','top_c','recall','delta_vs_full_pp','scanned']))
    text='# P3-B 两张分区图更新：LAION / GIST\n\n'
    text+='按用户确认排除 SIFT；主质量图仅替换全量 Ours，半采样另表。24 个质量点已完成，无重新训练、构建计时或 QPS 测试。P3-B 每配置第 3 次正式构建缓存复用并核验哈希，旧图和其他方法的数据保持不变。\n\n'
    text+='## 质量图口径与结果\n\n所有方法接相同全维 FP16 K-tiled 扫描器，FP32 内积选簇，精确 Top10 GT；不使用 STPQ/PQ/RaBitQ 量化。FP16 本身有舍入，因此不称 FP32 精确距离扫描。完整 LAION 1K/10K、GIST 1K 查询，top_c=32/48/64/96。数据 base/query/GT SHA 与旧图一致。\n\n平均扫描数 = Σ_query Σ_selected_cluster cluster_size / Q，按实际簇大小计算，不计 tile padding；同一向量被不同 query 访问会重复计数。这是逻辑候选访问量，不是实际 DRAM 读取量。CSV 同时保留原实现 FP32 均值、整数访问总数及 FP64 均值。\n\n新 Ours 为严格 20 轮，旧 Ours 为最多 100 轮，因此下面差异同时包含训练轮数、混合精度与更新实现变化，不能归因为单独 CUDA 优化。P3-B 原质量表采用 L2 路由，本次按旧图内积路由重新测量，未移用其 Recall。\n\n'
    text+=table(summary,['dataset','min_delta_pp','max_delta_pp'])+'\n以上为新全量 Ours 相对旧 Ours 的同预算 Recall 差（百分点），完整数值见 QUALITY_DELTA.csv。不能以构建加速替代质量结论。主图仅展示真实点严格 Pareto 前沿，连线只作视觉引导，不插值或平滑；所有 60 个输入点与前沿均单列 CSV。\n\n'
    text+='## 构建时间\n\n'+table([{k:(f'{v:.4f}' if isinstance(v,float) else v) for k,v in r.items()} for r in speed],['dataset','frac','mean_s','std_s','emeans_mean_s','speedup_mean'])
    text+='\n按旧图口径由三次原始时间重新计算均值与样本标准差，仅替换 Ours 四根柱。此前 P3-B 的 1.55–3.16× 为中位数比：全量约 1.55–1.74×，半采样约 2.78–3.16×，涵盖 LAION/Cohere/GIST；不能与本图的均值比混用。GIST E-means 历史时间波动明显（均值 3.4614s、样本 SD 1.2821s），均值比与中位数比差异尤其大。\n\nOurs 计时含 GPU FP32 底库起点后的采样/初始化、转换、20轮训练、最终全量分配及 CSR；排除上传/JIT/质量检查。LAION 全量构建在 GPU1，其余本图 Ours 构建在 GPU6，均为既有 P3-B 独占测量；本次质量评测在 GPU6。其他柱保留原配置：Faiss 20轮、cuVS hierarchical 100轮、E-means 5 epochs、ScaNN CG3 15 warm + 3 refine，具体 parameters/source 见 PARTITION_SUMMARY.csv。历史数据跨时间，不声称同日同训练轮数或同质量加速。\n\n特别注意：两张旧图的外部方法并非全部使用同一份配置（质量图 Full ScaNN，时间图 CG3），此次只将 Ours 质量与最新20轮构建对应。不得把全部外部方法两图直接配成同一运行的质量–速度比较。\n\n'
    text+='## 半采样与产物\n\n'+table(half_table,['dataset','Q','top_c','recall','delta_vs_full_pp','scanned'])
    text+='\n- RECALL_SCAN_ALL_BATCHES.png：全量 Ours 新分区质量与历史四方法；质量变化见上表，不能默认保留旧100轮优势。\n- PARTITION_TIME.png：新全量/半采样构建时间，误差棒来自三次真实构建。\n- HALF_QUALITY.csv / HALF_QUALITY.md：半采样质量单独报告。\n- AUDIT.json：原始数据核验、严格前沿、源码/输入/分区 SHA、历史保护与 GPU 释放证据。\n'
    (OUT/'REPORT.md').write_text(text)
    monitor=[json.loads(s) for s in (OUT/'GPU_MONITOR.jsonl').read_text().splitlines()]
    assert all(not r['foreign'] for r in monitor)
    assert protected()==json.loads((OUT/'PROTECTED_BEFORE.json').read_text())
    locked=json.loads((OUT/'SOURCE_LOCK.json').read_text());assert all(file_sha(ROOT/p)==h for p,h in locked.items())
    dump(OUT/'AUDIT.json',dict(status='pass',quality_points=24,main_plot_input_points=60,pareto_points=len(pareto),half_quality_points=12,unchanged_archived_quality_points=48,unchanged_archived_time_bars=12,raw_time_aggregation_verified=True,logical_scan_integer_totals_verified=True,all_values_finite=True,strict_pareto_verified=True,protected_files_unchanged=True,monitor_samples=len(monitor),foreign_processes=0,source_lock_verified=True,sources=sources(),archived_source_sha256={str(p.relative_to(ROOT)):file_sha(p) for p in source_files},input_partition_audits=[{k:z[k] for k in ['dataset','frac','input_sha256','partition_sha256','partition_file_sha256']} for z in records],gpu_release=json.loads((OUT/'GPU_RELEASE.json').read_text())))
    print(json.dumps(dict(summary=summary,time=speed,pareto=len(pareto)),indent=2))
if __name__=='__main__':main()
