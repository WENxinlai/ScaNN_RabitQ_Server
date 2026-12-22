"""P4 English PNG/PDF figures from measured points; no synthetic QPS."""
from .common import *
from .history import pareto
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def save(fig,path):
 fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(str(path)+'.'+ext,bbox_inches='tight')
 plt.close(fig)

def main():
 plt.rcParams.update({'font.size':10,'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False})
 colors=['#0072B2','#009E73','#CC79A7','#E69F00','#56B4E9','#332288','#882255','#117733','#999933']
 for ds in CONFIGS:
  dest=OUT/ds
  if not (dest/'COMPLETE.json').exists():continue
  rows=read(dest/'CURVE_RESULTS.json');cap=read(dest/'NATIVE_ERROR_REFERENCE.json')['resident_bytes'];figdir=dest/'figures';figdir.mkdir(exist_ok=True)
  fig,axs=plt.subplots(1,2,figsize=(12,4.5))
  for ax,high in zip(axs,[False,True]):
   names=[c['config_id'] for c in CONFIGS[ds] if any(r['config_id']==c['config_id'] and (r['resident_bytes']>cap)==high for r in rows)]+['cuVS individual','Full FP16']
   for j,name in enumerate(names):
    a=[r for r in rows if r['config_id']==name]
    if not a:continue
    m=a[0];pr=pareto(a);col='#111111' if name=='Full FP16' else '#D55E00' if name=='cuVS individual' else colors[next(i for i,c in enumerate(CONFIGS[ds]) if c['config_id']==name)%len(colors)]
    ax.plot([r['recall'] for r in pr],[r['qps'] for r in pr], '--^' if m['family']=='B' else '-s' if name=='cuVS individual' else '-o',ms=3,color=col,label=f'{name}: {m["resident_mib"]:.2f} MiB / {m["average_bits"]:.3g} b/d')
   ax.set(xlabel='recall@10',ylabel='QPS',yscale='log',xlim=(.85,1),title='Index memory > RaBitQ' if high else 'Index memory <= RaBitQ');ax.grid(alpha=.2);ax.legend(fontsize=6.5)
  fig.suptitle(ds+': fixed-index Pareto curves; envelope over query R (measured points)');save(fig,figdir/'QPS_RECALL')
  tc,r,lk=BUDGET[ds];mainrows=[z for z in rows if z['top_c']==tc and (z['R']==r or z['config_id'] in ['cuVS individual','Full FP16'])]
  fig,ax=plt.subplots(figsize=(8,4.5))
  for z in mainrows:
   ax.scatter(z['resident_mib'],z['recall'],color='#0072B2' if z['family']=='A' else '#009E73' if z['family']=='B' else '#D55E00',marker='o' if z['family']=='A' else '^')
   ax.annotate(z['config_id'],(z['resident_mib'],z['recall']),xytext=(3,3),textcoords='offset points',fontsize=7)
  ax.axvline(cap/2**20,color='#D55E00',ls='--',label='RaBitQ index memory');ax.set(xlabel='Resident index memory (MiB)',ylabel='recall@10',title=f'{ds}: fixed top_c={tc}, R={r} (STPQ)');ax.legend();ax.grid(alpha=.2);save(fig,figdir/'MEMORY_RECALL')
  maxima=list(csv.DictReader((dest/'MAXIMUM_RECALL.csv').open()));fig,ax=plt.subplots(figsize=(max(8,len(maxima)*.6),4.5))
  ax.bar(range(len(maxima)),[float(r['recall']) for r in maxima],color=[colors[i%len(colors)] for i in range(len(maxima))])
  for i,z in enumerate(maxima):ax.text(i,float(z['recall'])+.004,f'{float(z["recall"]):.4f}',ha='center',fontsize=7)
  ax.set(xticks=range(len(maxima)),xticklabels=[r['config_id'] for r in maxima],ylabel='Maximum observed recall@10',ylim=(0,1.04),title=ds+': maximum over tested query grid (not a theoretical bound)');ax.tick_params(axis='x',rotation=55);save(fig,figdir/'MAXIMUM_RECALL')
  targets=list(csv.DictReader((dest/'TARGET_QPS.csv').open()));ts=[.95,.95814,.97] if ds.startswith('LAION') else [.95,.97];fig,axs=plt.subplots(1,len(ts),figsize=(6*len(ts),4.8))
  for ax,t in zip(np.atleast_1d(axs),ts):
   a=[r for r in targets if float(r['target'])==t];vals=[float(r['qps']) if r['qps'] else 0 for r in a]
   ax.bar(range(len(a)),vals,color=[colors[i%len(colors)] for i in range(len(a))])
   for j,(z,v) in enumerate(zip(a,vals)):
    if v:ax.text(j,v*1.01,f'{v/1000:.1f}K',ha='center',rotation=90,fontsize=7)
    else:ax.text(j,.02,'Unreachable',ha='center',rotation=90,fontsize=7,transform=ax.get_xaxis_transform())
   ax.set(xticks=range(len(a)),xticklabels=[z['config_id'] for z in a],title=f'Recall >= {t}',ylabel='Fastest observed QPS');ax.tick_params(axis='x',rotation=65);ax.set_ylim(0,max(vals)*1.3)
  fig.suptitle(ds+': exploratory target selection within each fixed index');save(fig,figdir/'TARGET_QPS')
 print('Figures generated from completed datasets only')
if __name__=='__main__':main()
