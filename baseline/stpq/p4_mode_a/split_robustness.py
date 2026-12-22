"""Compare all predeclared LAION splits without selecting a preferred seed."""
from .common import *
from .plot import save
import matplotlib.pyplot as plt

def main():
 rows=[];summary=[]
 for seed in [100,101,102]:
  ds=f'LAION_S{seed}';dest=OUT/ds
  if not (dest/'FIXED_COMPARISONS.csv').exists():continue
  for r in csv.DictReader((dest/'FIXED_COMPARISONS.csv').open()):rows.append(dict(seed=seed,**r))
  q=read(dest/'CURVE_RESULTS.json')
  for name in ['A800','A950','A1100','B3','cuVS individual']:
   for target in [.95,.95814,.97]:
    good=[r for r in q if r['config_id']==name and r['recall']>=target];best=max(good,key=lambda r:r['qps']) if good else None
    summary.append(dict(seed=seed,config_id=name,target=target,point_id=None if best is None else best['point_id'],qps=None if best is None else best['qps'],recall=None if best is None else best['recall'],nonduplicate_recall=None if best is None else best['nonduplicate_recall'],status='INFEASIBLE' if best is None else 'OBSERVED',exploratory=True))
 write_csv(OUT/'LAION_SPLIT_TARGETS.csv',summary)
 if len(rows)!=9:return
 fig,axs=plt.subplots(1,3,figsize=(12,4));colors=['#0072B2','#009E73','#CC79A7']
 for ax,t,col in zip(axs,[.95,.95814,.97],colors):
  a=[r for r in rows if float(r['target'])==t];x=[r['seed'] for r in a]
  ax.plot(x,[float(r['a_recall']) for r in a],'-o',color=col,label='A950: fixed transferred budget')
  ax.plot(x,[float(r['b_recall']) for r in a],'--s',color='#D55E00',label='RaBitQ: fixed reference budget')
  ax.axhline(t,color='black',ls=':',label='Recall target')
  ax.set(xlabel='Split seed',ylabel='recall@10',title=f'Target {t}',xticks=[100,101,102]);ax.grid(alpha=.2)
 axs[0].legend(fontsize=7);fig.suptitle('LAION Image: fixed-parameter transfer across all three random splits')
 save(fig,OUT/'LAION_SPLIT_ROBUSTNESS')
 ranges=[]
 for name in ['A800','A950','A1100','B3','cuVS individual']:
  for t in [.95,.95814,.97]:
   a=[r for r in summary if r['config_id']==name and r['target']==t];good=[r for r in a if r['qps'] is not None]
   ranges.append(dict(config_id=name,target=t,reached_seeds=len(good),total_seeds=len(a),qps_min=min((r['qps'] for r in good),default=None),qps_max=max((r['qps'] for r in good),default=None),nonduplicate_recall_min=min((r['nonduplicate_recall'] for r in good),default=None),nonduplicate_recall_max=max((r['nonduplicate_recall'] for r in good),default=None)))
 write_csv(OUT/'LAION_SPLIT_RANGES.csv',ranges)
 print('Split robustness: 3 seeds, 9 fixed transfer comparisons')
if __name__=='__main__':main()
