"""Create the confirmed BANG million-scale report and presentation PNGs."""
from pathlib import Path
import csv, hashlib, json, statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'V100/anns_bang'; DATA=('SIFT','T2I','LAION')
COLORS={'Ours':'tab:blue','CAGRA':'tab:orange','GGNN':'tab:green','BANG':'tab:red'}

def sha(p):
    h=hashlib.sha256();
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def mean_sd(rows):
    x=[float(r['seconds']) for r in rows]
    return statistics.mean(x), statistics.stdev(x)

def points(d):
    if 'methods' in d: return d['methods']['cuda_cached_fused']['measurements']
    return d['measurements']

def builds(d):
    if 'methods' in d: return d['methods']['cuda_cached_fused']['builds']
    return d['builds']

def frontier(rows):
    out=[]; best=-1.0
    for p in sorted(rows,key=lambda z:(z['recall_at_10'],z['qps']),reverse=True):
        if p.get('valid',True) and p['qps']>best:
            out.append(p); best=p['qps']
    return list(reversed(out))

def best_at(rows,batch,target):
    x=[p for p in rows if p['batch_size']==batch and p.get('valid',True) and p['recall_at_10']>=target]
    return max(x,key=lambda p:p['qps']) if x else None

def build_source(name,method):
    if method=='BANG': return OUT/f'{name}.json','2026-09-25'
    if method=='Ours': return ROOT/f'V100/index_build_optimization/20260922/{name}.json','2026-09-22'
    if name=='LAION': p=ROOT/f'V100/anns_confirmed/LAION/run_20260914_recovery/{method.lower()}.json'; date='2026-09-14'
    else: p=ROOT/f'V100/anns_confirmed/{name}/{method.lower()}_repeat.json'; date='2026-09-12'
    return p,date

def main(plots_only=False):
    allruns={}; source={}; buildrows=[]; thresholds=[]
    for name in DATA:
        allruns[name]={}
        for method in ('Ours','CAGRA','GGNN','BANG'):
            p,date=build_source(name,method); d=json.loads(p.read_text())
            if method=='BANG':
                assert d['status']=='complete' and len(d['builds'])==3
                assert len(d['measurements'])+len(d['failures'])==32
            allruns[name][method]=d; source.setdefault(name,{})[method]={'path':str(p.relative_to(ROOT)),'sha256':sha(p),'date':date}
            b=builds(d); m,sd=mean_sd(b)
            buildrows.append({'dataset':name,'method':method,'mean_s':m,'sd_s':sd,'date':date})
            rows=points(d)
            for batch in (1000,10000):
                for target in (.85,.90,.95,.97,.99):
                    q=best_at(rows,batch,target)
                    thresholds.append({'dataset':name,'method':method,'batch':batch,'target':target,
                        'qps':q['qps'] if q else None,'actual_recall':q['recall_at_10'] if q else None})
        gt=json.loads((build_source(name,'BANG')[0]).read_text())['ground_truth']
        for method in ('Ours','CAGRA','GGNN'):
            p,_=build_source(name,method); d=json.loads(p.read_text()); g=d['ground_truth']
            assert g['base_sha256']==gt['base_sha256'] and g['query_sha256']==gt['query_sha256']
    if not plots_only:
        with (OUT/'BUILD_TIMES.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=buildrows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(buildrows)
        with (OUT/'RECALL_TARGETS.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=thresholds[0].keys(),lineterminator='\n');w.writeheader();w.writerows(thresholds)
        (OUT/'SOURCES.json').write_text(json.dumps(source,indent=2)+'\n')
    fig,axes=plt.subplots(3,2,figsize=(14,13))
    for i,name in enumerate(DATA):
        for j,batch in enumerate((1000,10000)):
            ax=axes[i,j]; visible=[]
            for method in ('Ours','CAGRA','GGNN','BANG'):
                rows=frontier([p for p in points(allruns[name][method]) if p['batch_size']==batch])
                if not rows: continue
                ax.plot([p['recall_at_10'] for p in rows],[p['qps']/1000 for p in rows],'-o',label=method,color=COLORS[method],markersize=3)
                visible.extend(p['qps']/1000 for p in rows if .85<=p['recall_at_10']<=.99)
            ax.set(xlabel='recall@10',ylabel='QPS',title=f'{name} 1M, batch={batch}',xlim=(.85,.99))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}k'))
            if visible: ax.set_ylim(0,max(visible)*1.10)
            ax.grid(alpha=.25); ax.legend()
    fig.suptitle('BANG-InMemory: 1M formal evaluation; historical Ours/CAGRA/GGNN',fontsize=11)
    fig.tight_layout(); fig.savefig(OUT/'QPS_RECALL.png',dpi=180); fig.savefig(OUT/'QPS_RECALL_FIXED.png',dpi=180); plt.close(fig)
    if plots_only: return
    fig,axes=plt.subplots(1,3,figsize=(15,4.5))
    for ax,name in zip(axes,DATA):
        rows=[r for r in buildrows if r['dataset']==name]; vals=[r['mean_s'] for r in rows]
        ax.bar([r['method'] for r in rows],vals,yerr=[r['sd_s'] for r in rows],capsize=4,color=[COLORS[r['method']] for r in rows])
        for i,r in enumerate(rows): ax.text(i,r['mean_s']+r['sd_s']+max(vals)*.02,f'{r["mean_s"]:.1f}s',ha='center',fontsize=8)
        ax.set_title(f'{name} 1M'); ax.set_ylabel('Build time (s)'); ax.grid(axis='y',alpha=.25); ax.set_ylim(0,max(vals)*1.2)
    fig.suptitle('Fresh-build time: three repeats per method'); fig.tight_layout(); fig.savefig(OUT/'BUILD_TIME.png',dpi=180); plt.close(fig)
    lines=['# BANG-InMemory 百万规模正式评测（V100）','',
      '本轮按 `baseline/bang_adapter/FORMAL_PROTOCOL.md` 完成。SIFT、T2I、LAION 均为1M base、独立query前1000/10000、cosine精确GT、k=10；单卡V100，三次fresh build。',
      'BANG固定DiskANN R=64、build L=200、PQ100 bytes/vector、CPU16线程；查询扫描L=16…512。查询包含常驻GPU后的状态初始化、PQ lookup、图遍历、控制同步、精排和top10，预热2次、3组×3次；排除初始传输、结果回传、编译和GT。',
      '构建计入CPU DiskANN图/PQ、中间文件、格式转换、GPU索引准备与同步；输入读取/归一化、GT和JIT排除。构建中间文件位于`/dev/shm`，因此计时包含管线内部IO，但不代表物理磁盘吞吐。',
      'Ours/CAGRA/GGNN为已归档的同一数据与GT快照，日期和哈希写入`SOURCES.json`；图中不将历史日期混写成同场复测。',
      '常驻适配器已经通过三维度小规模官方结果核对和 CUDA memcheck；百万正式运行沿用同一二进制。正式脚本未形成完整的每5秒进程采样日志，因此本轮只能报告启动前 GPU 空闲快照，不能把采样外的短时竞争排除在外。','',
      '## 构建时间（三次均值 ± 标准差，秒）','', '|数据集|Ours|CAGRA|GGNN|BANG|','|---|---:|---:|---:|---:|']
    for name in DATA:
        rr=[r for r in buildrows if r['dataset']==name]; lines.append('|'+name+'|'+'|'.join(f'{r["mean_s"]:.3f} ± {r["sd_s"]:.3f}' for r in rr)+'|')
    lines += ['', '## 查询 QPS–Recall 对照', '', '下表是达到目标Recall的最快实测点，括号为实际Recall；实际Recall不同，不将其解释为严格等召回。完整预算与失败点见原始JSON。','', '|数据集|Batch|目标|Ours QPS (recall)|BANG QPS (recall)|Ours/BANG|','|---|---:|---:|---:|---:|---:|']
    for name in DATA:
        for batch in (1000,10000):
            for target in (.85,.90,.95,.97,.99):
                a=next(r for r in thresholds if r['dataset']==name and r['method']=='Ours' and r['batch']==batch and r['target']==target)
                b=next(r for r in thresholds if r['dataset']==name and r['method']=='BANG' and r['batch']==batch and r['target']==target)
                def fmt(r): return f'{r["qps"]:,.0f} ({r["actual_recall"]:.5f})' if r['qps'] is not None else '—'
                ratio=f'{a["qps"]/b["qps"]:.2f}×' if a['qps'] is not None and b['qps'] is not None else '—'
                lines.append(f'|{name}|{batch}|{target:.2f}|{fmt(a)}|{fmt(b)}|{ratio}|')
    lines += ['', '## 结果边界与结论','', '- SIFT BANG 32个搜索点全部成功，Recall最高为batch1000/10000的0.99980/0.99953。T2I成功14点、失败18点，成功Recall最高0.97160/0.95305；LAION成功15点、失败17点，成功Recall最高0.90200/0.67673。失败原因为适配器的候选容量保护，未写入伪造QPS。','- BANG的正式构建时间分别为SIFT、T2I、LAION的333.327s、405.473s、955.483s。由于其CPU DiskANN图构建和中间文件管线，三数据集均慢于已归档的Ours/CAGRA/GGNN；这些构建设置的算法质量和压缩格式也不同，不能单独据此作等质量建图结论。','- 图仅画各方法Pareto前沿，无faint raw points；纵轴使用k刻度。BANG在当前固定预算下没有覆盖T2I/LAION的0.99区域，不能据此判断高Recall性能。若要完成0.85–0.99全覆盖，需要先确认扩大候选容量或修改构建质量的后续协议。','- 本轮结果、原始失败点、构建分阶段时间、数据/GT哈希和环境信息均保留在`V100/anns_bang/`。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    (OUT/'VALIDATION.json').write_text(json.dumps({'status':'passed','datasets':DATA,'builds':9,'query_attempts':96,'successful_query_points':sum(len(points(allruns[n]['BANG'])) for n in DATA),'source_hashes':source},indent=2)+'\n')
    print('wrote',OUT/'REPORT.md',OUT/'QPS_RECALL_FIXED.png',OUT/'BUILD_TIME.png')
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--plots-only',action='store_true')
    main(plots_only=parser.parse_args().plots_only)
