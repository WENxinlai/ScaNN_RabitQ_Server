from .common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
COLORS=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9','#000000']
def save(fig,name):
 folder=OUT/'figures';folder.mkdir(exist_ok=True);fig.savefig(folder/(name+'.png'),dpi=240,bbox_inches='tight');fig.savefig(folder/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def frontier(rows):
 # Recall ascending, QPS strictly decreasing; observed points only.
 by={}
 for r in rows:
  x=float(r['recall']);by[x]=max(by.get(x,0),float(r['qps']))
 out=[];best=-1
 for x,y in sorted(by.items(),reverse=True):
  if y>best:out.append((x,y));best=y
 return sorted(out)
def main():
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
 fig,ax=plt.subplots(figsize=(7.2,4.2))
 for ds,color in zip(DATASETS,COLORS):
  a=read(OUT/ds/'selection/SELECTION_LOCK.json')['main'];x=np.array([int(h) for h in a['coverage']]);y=np.array(list(a['coverage'].values()))*100
  ax.plot(x,y,'o-',color=color,label=ds.replace('LAION_','LAION '),markersize=4)
 ax.axhline(99,color='gray',linestyle='--',label='99% selection threshold');ax.set(xlabel='Stage-1 dimensions',ylabel='Probe-local candidate coverage (%)',ylim=(45,101));ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.2);save(fig,'COVERAGE_D1')
 fig,axes=plt.subplots(2,4,figsize=(13.3,6.5));axes=axes.flatten()
 for ax,ds in zip(axes,DATASETS):
  rows=read(OUT/ds/'CURVE_RESULTS.json');s=read(OUT/ds/'selection/SELECTION_LOCK.json');wins=read(OUT/ds/'WINNER_LOCK.json')['comparisons'];names={v['selected']['config_id']:'Ours' for v in s['decisions'].values() if v['selected']}
  for w in wins:
   if w['oracle_config'] and w['oracle_config'] not in names:names[w['oracle_config']]='Fixed-index reference'
  names['cuVS individual']='cuVS RaBitQ (individual)'
  reference_color=0
  for j,(name,label) in enumerate(names.items()):
   rr=[r for r in rows if r['config_id']==name];p=frontier(rr)
   if not p:continue
   if name=='cuVS individual':color='#000000'
   elif label=='Ours':color=COLORS[0]
   else:color=COLORS[1+reference_color];reference_color+=1
   mem=rr[0]['resident_bytes']/2**20;x,y=zip(*p);ax.plot(x,y,'o-',color=color,markersize=3,label=f'{label}\n{name}: {mem:.1f} MiB')
  ax.set(title=ds.replace('_',' '),xlabel='recall@10',ylabel='QPS',xlim=(.9,1));ax.set_yscale('log');ax.grid(alpha=.2);ax.legend(fontsize=6)
  if not any(v['selected'] for v in s['decisions'].values()):ax.text(.03,.05,'Automatic selection: REJECT',transform=ax.transAxes,color='#D55E00',fontsize=8)
 axes[-1].axis('off');axes[-1].text(0,.6,'Each curve fixes one index.\nOnly query parameters vary.\nStrict observed Pareto points.\nHistorical discovery + P5 fill-in;\nspeed ratios use P5 retests.',fontsize=10)
 fig.tight_layout();save(fig,'FIXED_INDEX_QPS_RECALL')
 rs=list(csv.DictReader((OUT/'SELECTION_SUMMARY.csv').open()));matrix=np.full((7,2),np.nan);labels=np.empty((7,2),object)
 for i,ds in enumerate(DATASETS):
  for j,b in enumerate([100,120]):
   r=next(r for r in rs if r['dataset']==ds and int(r['budget_percent'])==b)
   if r['minimum_retention'] and r['all_targets_reached']=='True':matrix[i,j]=float(r['minimum_retention'])*100;labels[i,j]=f'{matrix[i,j]:.2f}%'
   else:labels[i,j]=r['method_status']
 fig,ax=plt.subplots(figsize=(5.3,4.6));im=ax.imshow(np.ma.masked_invalid(matrix),vmin=70,vmax=120,cmap='YlGnBu',aspect='auto')
 ax.set_xticks([0,1],['100% native bytes','120% native bytes']);ax.set_yticks(range(7),DATASETS)
 for i in range(7):
  for j in range(2):ax.text(j,i,labels[i,j],ha='center',va='center',color='black',fontsize=9)
 ax.set_title('Worst-target throughput retention\nrelative to locked fixed-index reference');fig.colorbar(im,ax=ax,label='Retention (%)');fig.tight_layout();save(fig,'THROUGHPUT_RETENTION')
 costs=list(csv.DictReader((OUT/'BUILD_COST_SUMMARY.csv').open()));fig,axes=plt.subplots(1,2,figsize=(9.5,3.6));x=np.arange(len(costs));values=[float(r['extra_s']) for r in costs]
 error=np.array([[v-float(r['extra_q25_s']) for v,r in zip(values,costs)],[float(r['extra_q75_s'])-v for v,r in zip(values,costs)]])
 axes[0].bar(x,values,color=COLORS[:len(x)],yerr=error,capsize=3)
 for i,v in enumerate(values):axes[0].text(i,float(costs[i]['extra_q75_s'])+.04,f'{v:.2f}',ha='center',fontsize=8)
 axes[0].set_ylim(0,max(float(r['extra_q75_s']) for r in costs)+.22)
 axes[0].axhline(1,color='gray',linestyle='--',label='1 s exploratory goal');axes[0].set(ylabel='Additional wall-clock time (s)',title='Extra cost: median and IQR\nRejected splits: calibration only');axes[0].legend(fontsize=7)
 manual=[float(r['manual_cached_s']) if r['manual_cached_s'] else 0 for r in costs];auto=[float(r['auto_cached_s']) if r['auto_cached_s'] else 0 for r in costs]
 axes[1].bar(x-.18,manual,width=.36,color='#999999',label='Manual same-cut build');axes[1].bar(x+.18,auto,width=.36,color=COLORS[0],label='Calibration + build')
 axes[1].set(ylabel='Wall-clock time (s)',title='Frozen partition/PCA cached');axes[1].legend(fontsize=7)
 for i,r in enumerate(costs):
  if not r['manual_cached_s']:axes[1].text(i,.1,'REJECT',rotation=90,ha='center',fontsize=7)
 for ax in axes:ax.set_xticks(x,[r['dataset'].replace('LAION_','L ') for r in costs],rotation=40,ha='right');ax.grid(axis='y',alpha=.2)
 fig.tight_layout();save(fig,'EXTRA_BUILD_COST')
if __name__=='__main__':main()
