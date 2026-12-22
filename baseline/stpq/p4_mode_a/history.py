"""Read-only P3 LAION replot: fixed indices separate from cross-index optima."""
from .common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def pareto(rows):
 kept=[]
 for r in sorted(rows,key=lambda z:(-z['recall'],-z['qps'])):
  if not kept or r['qps']>max(t['qps'] for t in kept):kept.append(r)
 return sorted(kept,key=lambda z:z['recall'])

def main():
 dest=OUT/'LAION_HISTORICAL';dest.mkdir(exist_ok=True)
 rows=read(OLD/'CURVE_RESULTS.json');assert len(rows)==601
 names=['A800','A950','A1100','B3','cuVS individual','Full FP16'];colors=['#56B4E9','#0072B2','#009E73','#CC79A7','#D55E00','#222222']
 plt.rcParams.update({'font.size':10,'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False})
 fig,axs=plt.subplots(1,3,figsize=(16,4.6))
 for ax,rv,title in zip(axs,[None,128,256],['Fixed index; Pareto over R=128/256','Fixed R=128; observed points','Fixed R=256; observed points']):
  for name,col in zip(names,colors):
   a=[r for r in rows if r['config_id']==name and (rv is None or r['R']==rv or name in names[-2:])]
   if not a:continue
   curve=pareto(a) if rv is None else sorted(a,key=lambda r:r['top_c']);meta=a[0]
   label=f'{name} ({meta["resident_mib"]:.2f} MiB, {meta["average_bits"]:g} b/d)'
   ax.plot([r['recall'] for r in curve],[r['qps'] for r in curve],'-o',ms=3,color=col,label=label)
  ax.set(xlabel='recall@10',ylabel='QPS',yscale='log',xlim=(.9,1),title=title);ax.grid(alpha=.2)
 axs[0].legend(fontsize=7);fig.suptitle('LAION Image: archived P3 measurements; each curve uses one fixed index')
 fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(dest/('FIXED_INDEX_CURVES.'+ext),bbox_inches='tight')
 plt.close(fig)
 cap=next(r['resident_bytes'] for r in rows if r['config_id']=='cuVS individual');targets=[.95,.95814,.97];out=[]
 fig,axs=plt.subplots(1,3,figsize=(13,4))
 for ax,f in zip(axs,[1,1.2,1.5]):
  for j,t in enumerate(targets):
   a=[r for r in rows if r['family']=='A' and not r['degenerate'] and r['resident_bytes']<=cap*f and r['recall']>=t];best=max(a,key=lambda r:r['qps']) if a else None
   out.append(dict(cap_factor=f,target=t,status='INFEASIBLE' if best is None else 'OBSERVED',point_id=None if best is None else best['point_id'],config_id=None if best is None else best['config_id'],resident_mib=None if best is None else best['resident_mib'],qps=None if best is None else best['qps']))
   if best:ax.bar(j,best['qps'],color=['#0072B2','#009E73','#CC79A7'][j]);ax.text(j,best['qps']*1.02,f'{best["config_id"]}\n{best["resident_mib"]:.2f} MiB',ha='center',fontsize=8)
   else:ax.text(j,.05,'Unreachable',rotation=90,transform=ax.get_xaxis_transform(),ha='center',fontsize=9)
  ax.set(title=f'Memory cap: {f*100:.0f}% of RaBitQ',xticks=range(3),xticklabels=[str(t) for t in targets],xlabel='Recall target',ylabel='QPS');ax.set_ylim(0,max(r['qps'] or 0 for r in out)*1.3)
 fig.suptitle('Cross-index selection: fastest non-degenerate A under each memory cap');fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(dest/('CROSS_INDEX_BUDGET_SELECTION.'+ext),bbox_inches='tight')
 plt.close(fig);write_csv(dest/'CROSS_INDEX_SELECTION.csv',out)
 assert [r['config_id'] for r in out if r['cap_factor']==1.5]==['A1100','A1050','A1175']
 # Preserve numerical source distinction; do not substitute paired QPS into curves.
 paired=list(csv.DictReader((OLD/'PAIRED_TARGET_COMPARISON.csv').open()));keep=[r for r in paired if r['family']=='A_nonempty' and r['target'] in ['0.95','0.95814','0.97'] and r['memory_cap_factor'] in ['1.0','1.2','1.5']]
 write_csv(dest/'HISTORICAL_PAIRED_MAIN.csv',keep)
 refs=[OLD/'CURVE_RESULTS.csv',OLD/'CURVE_RESULTS.json',OLD/'PAIRED_TARGET_COMPARISON.csv',ROOT/'baseline/stpq/FINAL_STAGE2_PROTOCOL.md',ROOT/'baseline/stpq/prepare_cuda_v2.py',ROOT/'V100/stpq/deep256_spectrum_check/run_20261222_01/SOURCE_LABELS.json']
 dump(dest/'SOURCE_AUDIT.json',dict(sources={str(p):sha(p) for p in refs},p3_commit='ea91b5714b6ba677fe524cfe4ad2def4281bee8f',source_file='LAION/img_emb_0.npy',base_rows=[0,990448],query_rows=[990448,1000448],mode='image-to-image',upstream_shuffle_evidence=False,encoder_verified=False,official_split_claim=False,random_split_claim=False,source_file_sha256=lock()['input_source_hashes'][str(ROOT/'LAION/img_emb_0.npy')],note='Historical generation script normalizes contiguous file slices. No verified upstream shuffle/time order or encoder metadata found; no stronger provenance claim.'))
 (dest/'REPORT.md').write_text('# P3 LAION只读重绘\n\nFIXED_INDEX_CURVES 每条线固定一个编码索引；左图仅在该索引内对R择优，右两图固定R绘全部观测点。CROSS_INDEX_BUDGET_SELECTION按显存上限跨索引择优，不表示同一索引曲线。150%三主目标依次来自A1100/A1050/A1175。\n\n原图曲线读取CURVE_RESULTS，独立复测读取PAIRED_TARGET_COMPARISON，两者不混用。原始LAION是已知图像文件顺序切片，无可核验上游随机/时间排序或编码器元数据，不声称官方划分。\n')
 print('HISTORICAL REPLOT PASS',len(rows))
if __name__=='__main__':main()
