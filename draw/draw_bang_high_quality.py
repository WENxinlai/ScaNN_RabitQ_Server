"""Plot the persisted LAION BANG PQ-quality comparison."""
from pathlib import Path
import csv, json, statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT=Path(__file__).resolve().parents[1]
HQ=ROOT/'V100/anns_bang_high_quality/LAION_pq256_Lbuild200_R64'
OUT=ROOT/'V100/anns_bang_high_quality'
CAP=ROOT/'V100/anns_bang_capacity/LAION.json'
OURS=ROOT/'V100/index_build_optimization/20260922/LAION.json'
CAGRA=ROOT/'V100/anns_confirmed/LAION/run_20260914_recovery/cagra.json'
GGNN=ROOT/'V100/anns_confirmed/LAION/run_20260914_recovery/ggnn.json'
COLORS={'Ours':'tab:blue','CAGRA':'tab:orange','GGNN':'tab:green','BANG-PQ100':'tab:red','BANG-PQ256':'tab:purple'}

def load(path): return json.loads(path.read_text())
def rows(d): return d['methods']['cuda_cached_fused']['measurements'] if 'methods' in d else d['measurements']
def pareto(ps):
    out=[]; best=-1.0
    for p in sorted(ps,key=lambda z:(z['recall_at_10'],z['qps']),reverse=True):
        if p.get('valid',True) and p.get('qps',0)>best:
            out.append(p);best=p['qps']
    return list(reversed(out))
def sha(path):
 import hashlib
 h=hashlib.sha256();
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 hq=load(HQ/'RESULT.json'); cap=load(CAP); data={'BANG-PQ256':hq,'BANG-PQ100':cap,'Ours':load(OURS),'CAGRA':load(CAGRA),'GGNN':load(GGNN)}
 # Dedicated BANG quality plot.
 fig,axes=plt.subplots(1,2,figsize=(13,4.8),squeeze=False)
 for j,batch in enumerate((1000,10000)):
  ax=axes[0,j]
  for method in ('BANG-PQ256',):
   ps=pareto([p for p in rows(data[method]) if p['batch_size']==batch])
   ax.plot([p['recall_at_10'] for p in ps],[p['qps']/1000 for p in ps],'-o',label=method,color=COLORS[method],markersize=3)
  ax.set(xlabel='recall@10',ylabel='QPS',title=f'LAION 1M, batch={batch}',xlim=(.85,1.0))
  ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}k'));ax.grid(alpha=.25);ax.legend()
 fig.suptitle('BANG LAION PQ-quality scan: one persisted PQ256 index',fontsize=12);fig.tight_layout();fig.savefig(OUT/'QPS_RECALL_PQ256.png',dpi=180);plt.close(fig)
 # Comparison plot with historical baselines, preserving the two BANG configurations.
 fig,axes=plt.subplots(1,2,figsize=(14,5),squeeze=False)
 for j,batch in enumerate((1000,10000)):
  ax=axes[0,j];visible=[]
  for method in ('Ours','CAGRA','GGNN','BANG-PQ100','BANG-PQ256'):
   ps=pareto([p for p in rows(data[method]) if p['batch_size']==batch])
   if not ps:continue
   ax.plot([p['recall_at_10'] for p in ps],[p['qps']/1000 for p in ps],'-o',label=method,color=COLORS[method],markersize=3,linewidth=1.4)
   visible.extend(p['qps']/1000 for p in ps if .85<=p['recall_at_10']<=1)
  ax.set(xlabel='recall@10',ylabel='QPS',title=f'LAION 1M, batch={batch}',xlim=(.85,1.0))
  ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}k'))
  if visible:ax.set_ylim(0,max(visible)*1.1)
  ax.grid(alpha=.25);ax.legend(fontsize=8)
 fig.suptitle('LAION QPS–Recall: historical baselines and BANG PQ variants',fontsize=12);fig.tight_layout();fig.savefig(OUT/'QPS_RECALL_PQ256_COMPARISON.png',dpi=180);plt.close(fig)
 # Target table and source manifest.
 targets=[]
 for batch in (1000,10000):
  for target in (.85,.90,.95,.97,.99):
   ps=[p for p in rows(hq) if p['batch_size']==batch and p.get('valid',True) and p['recall_at_10']>=target]
   q=max(ps,key=lambda p:p['qps']) if ps else None
   targets.append(dict(batch=batch,target=target,qps=q['qps'] if q else None,actual_recall=q['recall_at_10'] if q else None,L=q['params']['L'] if q else None))
 with (OUT/'PQ256_RECALL_TARGETS.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=targets[0].keys(),lineterminator='\n');w.writeheader();w.writerows(targets)
 sources={str(k):{'path':str(p.relative_to(ROOT)),'sha256':sha(p)} for k,p in {'PQ256_RESULT':HQ/'RESULT.json','PQ100_RESULT':CAP,'Ours':OURS,'CAGRA':CAGRA,'GGNN':GGNN}.items()}
 (OUT/'SOURCES.json').write_text(json.dumps(sources,indent=2)+'\n')
 lines=['# LAION BANG PQ256 高质量索引评测','',f'索引配置：DiskANN `R=64`、`L_build=200`、PQ `{hq["configuration"]["pq_chunks"]}` bytes/vector、CPU16线程；resident parent capacity floor=512（随 L 至少达到 2L）。',f'完整建索引时间：{hq["build"]["total_s"]:.3f}s，其中 DiskANN/native+IO {hq["build"]["native_cpu_io_s"]:.3f}s、格式转换 {hq["build"]["conversion_s"]:.3f}s、GPU准备 {hq["build"]["gpu_prepare_s"]:.3f}s。', '查询使用LAION 1M base、独立query前1000/10000、cosine精确GT；预热2次、3组×3次，排除初始传输和结果回传。所有 L 在同一份持久化 PQ256 graph/PQ 索引上扫描。','', '|Batch|有效点|失败点|Recall范围|','|---:|---:|---:|---:|']
 for b in (1000,10000):
  ps=[p for p in hq['measurements'] if p['batch_size']==b]; lines.append(f'|{b}|{len(ps)}|{len([x for x in hq["failures"] if x["batch_size"]==b])}|{min(x["recall_at_10"] for x in ps):.5f}–{max(x["recall_at_10"] for x in ps):.5f}|')
 lines += ['', '|Batch|目标Recall|最快QPS (实际Recall)|L|','|---:|---:|---:|---:|']
 for x in targets: lines.append(f'|{x["batch"]}|{x["target"]:.2f}|{x["qps"]:,.0f} ({x["actual_recall"]:.5f})|{x["L"]}|' if x['qps'] else f'|{x["batch"]}|{x["target"]:.2f}|—|—|')
 lines += ['', '## 结论','', '- PQ256 在同一 LAION 1M graph 上将最高 Recall 提升到 batch=1000 的 0.99000、batch=10000 的 0.99135，已覆盖 0.86–0.99 区间；两个 batch 各16个点全部成功。','- 与 PQ100 的 LAION `2L` 结果相比，主要收益来自更高的 PQ 候选排序质量；PQ256 的建索引耗时和存储也更高，不能把它与 PQ100 当作同一配置。','- 图中的 Ours/CAGRA/GGNN 是历史结果，仅作参考；BANG-PQ100 与 BANG-PQ256 使用不同 fresh index，不混合为一条曲线。', '- 原始 JSON、建图日志、持久索引清单和源文件 hash 均保留在本目录；PNG 图不包含 faint raw points。']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 print(OUT/'QPS_RECALL_PQ256.png',OUT/'QPS_RECALL_PQ256_COMPARISON.png')
if __name__=='__main__':main()
