"""Validate confirmed GANNS runs; compare against explicitly dated history."""
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'V100/anns_ganns'
COLORS={'Ours':'tab:blue','CAGRA':'tab:orange','GGNN':'tab:green','GANNS':'tab:red'}

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def frontier(rows):
    result=[];best=-1
    for p in sorted(rows,key=lambda r:(r['recall_at_10'],r['qps']),reverse=True):
        if p['valid'] and p['qps']>best:
            result.append(p);best=p['qps']
    return list(reversed(result))

def main():
    runs={}; sources={}; validation={}; builds=[]; thresholds=[]
    snapshots=OUT/'comparison_sources';snapshots.mkdir(exist_ok=True)
    for name in ('SIFT','T2I','LAION'):
        path=OUT/f'{name}.json';g=json.loads(path.read_text())
        assert g['status']=='complete' and g['base_shape'][0]==1000000
        assert len(g['builds'])==3 and len(g['measurements'])==60
        expected={(b,M,e) for b in (1000,10000) for M in (32,64,128,256)
                  for e in (1,2,4,8,16,32,64,128,256) if e<=M}
        assert {(p['batch_size'],p['params']['M'],p['params']['e']) for p in g['measurements']}==expected
        assert g['build_params']==dict(graph_type='nsw',d_min=16,d_max=32,M_build=64,local_graph_size=2000)
        for source,digest in g['source_sha256'].items(): assert sha(ROOT/source)==digest,source
        assert sha(ROOT/f'.cache/ganns/build_{g["base_shape"][1]}/resident.so')==g['binary_sha256']
        for p in g['measurements']:
            assert p['valid'] and not p['invalid_ids'] and not p['duplicate_ids']
            assert len(p['pipeline_group_seconds'])==3 and min(p['pipeline_group_seconds'])>0
            assert np.isclose(p['qps'],p['batch_size']/st.mean(p['pipeline_group_seconds']),rtol=1e-12)
        assert np.isclose(g['build_mean_s'],st.mean(b['seconds'] for b in g['builds']))
        monitor=[json.loads(line) for line in (OUT/f'{name}_gpu.jsonl').read_text().splitlines()]
        conflicts=[]
        for sample in monitor:
            uuid=next(r['uuid'] for r in csv.DictReader(io.StringIO(sample['gpus']),skipinitialspace=True) if r['index']==sample['gpu'])
            others=[p for p in csv.DictReader(io.StringIO(sample['processes']),skipinitialspace=True) if p['gpu_uuid']==uuid and int(p['pid'])!=sample['benchmark_pid']]
            if others:conflicts.append(dict(time=sample['time'],others=others))
        assert not conflicts,conflicts
        validation[name]=dict(builds=3,queries=60,monitor_samples=len(monitor),competing_processes=conflicts,
                graph_hashes=[b['graph_sha256'] for b in g['builds']],
                query_max_group_cv=max(st.stdev(p['pipeline_group_seconds'])/st.mean(p['pipeline_group_seconds']) for p in g['measurements']))
        ours_path=ROOT/f'V100/index_build_optimization/20260922/{name}.json'
        snapshot=snapshots/f'{name}_ours_20260922.json'
        if ours_path.exists():
            ours=json.loads(ours_path.read_text());assert ours['status']=='complete'
            o=ours['methods']['cuda_cached_fused']
            # Snapshot only the selected historical method, not unfinished unrelated work.
            selected=dict(source=str(ours_path.relative_to(ROOT)),source_sha256=sha(ours_path),
                          ground_truth=ours['ground_truth'],selected_backend='cuda_cached_fused',**o)
            snapshot.write_text(json.dumps(selected,indent=2)+'\n')
        else:
            selected=json.loads(snapshot.read_text());o=selected
        assert selected['ground_truth']['base_sha256']==g['base_sha256'] and selected['ground_truth']['query_sha256']==g['query_sha256']
        sources[name]={'Ours':dict(path=selected['source'],sha256=selected['source_sha256'],snapshot=str(snapshot.relative_to(ROOT)),date='2026-09-22'),
                       'GANNS':dict(path=str(path.relative_to(ROOT)),sha256=sha(path),date='2026-09-24')}
        runs[name]={'Ours':o,'GANNS':g}
        for alg in ('cagra','ggnn'):
            p=ROOT/(f'V100/anns_confirmed/LAION/run_20260914_recovery/{alg}.json' if name=='LAION'
                   else f'V100/anns_confirmed/{name}/{alg}_repeat.json')
            d=json.loads(p.read_text());assert d['status']=='complete'
            assert d['base_sha256']==g['base_sha256'] and d['query_sha256']==g['query_sha256']
            runs[name][alg.upper()]=d;sources[name][alg.upper()]=dict(path=str(p.relative_to(ROOT)),sha256=sha(p),date='2026-09-14' if name=='LAION' else '2026-09-12')
        for label,d in runs[name].items():
            assert all(p['valid'] for p in d['measurements'])
            builds.append(dict(dataset=name,method=label,mean_s=st.mean(b['seconds'] for b in d['builds']),
                               sd_s=st.stdev(b['seconds'] for b in d['builds']),date=sources[name][label]['date']))
            for batch in (1000,10000):
                for threshold in (.85,.9,.95,.97,.99):
                    best=max((p for p in d['measurements'] if p['batch_size']==batch and p['recall_at_10']>=threshold),key=lambda p:p['qps'],default=None)
                    thresholds.append(dict(dataset=name,method=label,batch=batch,threshold=threshold,
                        qps=best['qps'] if best else None,actual_recall=best['recall_at_10'] if best else None))
    for name,rows in [('BUILD_TIMES.csv',builds),('RECALL_TARGETS.csv',thresholds)]:
        with (OUT/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    (OUT/'SOURCES.json').write_text(json.dumps(sources,indent=2)+'\n')
    (OUT/'VALIDATION.json').write_text(json.dumps(dict(status='passed',datasets=validation),indent=2)+'\n')
    fig,axes=plt.subplots(3,2,figsize=(14,13))
    for row,(name,data) in zip(axes,runs.items()):
        for ax,batch in zip(row,(1000,10000)):
            visible=[]
            for label in ('Ours','CAGRA','GGNN','GANNS'):
                points=frontier([p for p in data[label]['measurements'] if p['batch_size']==batch])
                xs=[p['recall_at_10'] for p in points];ys=[p['qps'] for p in points]
                ax.plot(xs,ys,'-o',label=label,color=COLORS[label],markersize=3)
                visible += [p['qps'] for p in points if .85<=p['recall_at_10']<=.99]
                for bound in (.85,.99):
                    if min(xs)<=bound<=max(xs):visible.append(float(np.interp(bound,xs,ys)))
            ax.set(title=f'{name} 1M, batch={batch}',xlabel='recall@10',ylabel='QPS',xlim=(.85,.99),ylim=(0,max(visible)*1.08))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x/1000:g}k'))
            ax.grid(alpha=.25);ax.legend()
    fig.suptitle('GANNS: Sep 24; Ours: Sep 22; CAGRA/GGNN: historical Sep 12/14',fontsize=11)
    fig.tight_layout();fig.savefig(OUT/'QPS_RECALL.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4.5))
    for ax,name in zip(axes,runs):
        subset=[next(b for b in builds if b['dataset']==name and b['method']==label) for label in COLORS]
        vals=[b['mean_s'] for b in subset]
        ax.bar(list(COLORS),vals,yerr=[b['sd_s'] for b in subset],color=list(COLORS.values()),capsize=4)
        for i,v in enumerate(vals):ax.text(i,v+subset[i]['sd_s']+max(vals)*.025,f'{v:.2f}s',ha='center')
        ax.set(title=name+' 1M',ylabel='Build time (s)',ylim=(0,max(vals)*1.2));ax.grid(axis='y',alpha=.2)
    fig.suptitle('Three fresh builds per method; historical comparisons (see report)',fontsize=11)
    fig.tight_layout();fig.savefig(OUT/'BUILD_TIME.png',dpi=160);plt.close(fig)
    lines=['# GANNS-NSW 百万规模正式评测','',
        '用户于2026-09-24确认执行。GANNS在物理GPU0单卡V100顺序完成三数据集；每集三次fresh build、两个batch共60个查询点。',
        '数据/GT hash与历史对照一致；独立query前1000/10000，cosine精确GT，k=10。NSW d_min=16/d_max=32/M_build=64；M=32/64/128/256，e为不超过M的1至256的2次幂。',
        '查询预热2次＋3×3同步wall time，输入及索引常驻GPU，输出top10预分配，不含结果回传。归一化数据与GT复用已确认的缓存；SearchK本身输出最终top10。',
        '构建含全部CPU初始局部图处理、GPU图构建与合并、工作区分配/释放及同步；初始向量上传、读取、GT和编译排除。保留完成的GPU图，省去原CLI为保存文件所做的最终D2H；正式计时至索引可查询。',
        '构建适配保持原kernel及算法，三个维度各两次小规模fresh build与官方CLI图逐位一致。每5秒监控未发现同GPU竞争进程，不能排除采样间隔内的短暂负载。','',
        '**Ours使用09-22 cached+fused的已完成原始结果；CAGRA/GGNN使用09-12/14历史结果。各方法并非同场复测，不能将小幅时序差异视为稳定优势。**','',
        '## 索引时间（三次均值±标准差，秒）','',
        '|数据集1M|Ours|CAGRA|GGNN|GANNS|','|---|---:|---:|---:|---:|']
    for name in runs:
        cells=[next(b for b in builds if b['dataset']==name and b['method']==label) for label in COLORS]
        lines.append('|'+name+'|'+'|'.join(f'{b["mean_s"]:.3f} ± {b["sd_s"]:.3f}' for b in cells)+'|')
    lines+=['','## 查询结果','',
        '表中选择达到目标Recall的最快实测点，同时给出其实际Recall。未达到写—；不将不同实际Recall称作严格等召回比较。','',
        '|数据集|Batch|目标Recall|Ours QPS (实际Recall)|GANNS QPS (实际Recall)|Ours/GANNS|','|---|---:|---:|---:|---:|---:|']
    for name in runs:
        for batch in (1000,10000):
            for target in (.85,.9,.95,.97,.99):
                pair=[next(t for t in thresholds if (t['dataset'],t['batch'],t['threshold'],t['method'])==(name,batch,target,label)) for label in ('Ours','GANNS')]
                fmt=lambda p:f'{p["qps"]:,.0f} ({p["actual_recall"]:.5f})' if p['qps'] else '—'
                ratio=f'{pair[0]["qps"]/pair[1]["qps"]:.3f}×' if all(p['qps'] for p in pair) else '—'
                lines.append(f'|{name}|{batch}|{target:.2f}|{fmt(pair[0])}|{fmt(pair[1])}|{ratio}|')
    lines+=['','GANNS实测Recall覆盖：','']
    for name,data in runs.items():
        for batch in (1000,10000):
            rs=[p['recall_at_10'] for p in data['GANNS']['measurements'] if p['batch_size']==batch]
            lines.append(f'- {name} batch={batch}: {min(rs):.5f}–{max(rs):.5f}。')
    lines+=['','图仅绘制各方法Pareto前沿，无faint原始散点，纵轴统一k刻度；连接线用于展示，不代表额外测量点。',
            '完整四方法阈值表见RECALL_TARGETS.csv；所有低Recall点保留在原始JSON。固定预算不保证达到0.99；没有自动扩展预算或挑换构建索引。',
            '索引速度与查询速度应分别判断；建图快并不代表高Recall查询快。GANNS此次只测试NSW固定构建设置，不代表其HNSW或其他参数的最佳性能。',
            '', '## 本轮结论', '',
            '- 当前固定NSW配置的GANNS建图均值在三个数据集均低于Ours、CAGRA、GGNN的历史均值。图的搜索质量与构建设置不同，这不是等查询质量下的构建速度保证。',
            '- 达到相同Recall门槛的最快已测配置中，Ours在双方均覆盖的表列门槛上QPS高于GANNS。参数网格较稀疏，实际Recall并不相同，完整实测值见上表。',
            '- SIFT具备较完整的可比较区间；T2I只覆盖到约0.923，LAION约0.865。暂不能判断GANNS在更高Recall处的速度，更不能用曲线缺失表示QPS为零。',
            '- 下一步如需完整0.85–0.99对比，应先确认扩展查询容量/探索预算或提高构建质量的方案。当前严格保留已批准网格，不擅自改图或增加预算。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status='passed',builds=9,queries=180,build_table=builds),indent=2))

if __name__=='__main__': main()
