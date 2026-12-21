"""Actual observed Pareto points only; PNG and vector PDF per P3 request."""
from .analyze import *

def main():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams.update({'font.size':9,'axes.labelsize':10,'axes.titlesize':11,'legend.fontsize':7,
  'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False})
 rows=read(OUT/'CURVE_RESULTS.json');dest=OUT/'figures';dest.mkdir(exist_ok=True)
 colors=plt.get_cmap('tab20').colors
 def degeneration(name):
  if name=='A1200':return ' (2-tier 16/8)'
  if name=='L800':return ' (Uniform8)'
  if name.startswith('L'):return ' (2-tier 8/4)'
  if name=='D750':return ' (8-bit + drop32)'
  return ''
 def save(fig,name):
  fig.savefig(dest/(name+'.png'),bbox_inches='tight');fig.savefig(dest/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
 fig,axes=plt.subplots(2,2,figsize=(12,9))
 groups=[('Mode A: payload <= 8 bit/dim',[c['config_id'] for c in CONFIGS if c['family']=='A' and c['average_bits']<=8]),
  ('Mode A: payload > 8 bit/dim',[c['config_id'] for c in CONFIGS if c['family']=='A' and c['average_bits']>8]),
  ('8/4/0: preserve or discard 32 dimensions',[c['config_id'] for c in CONFIGS if c['family'] in ['L','D']]),
  ('Production references',[])]
 for ax,(title,names) in zip(axes.flat,groups):
  for i,name in enumerate(names+['B3','cuVS individual','Full FP16']):
   rr=pareto([r for r in rows if r['config_id']==name])
   if not rr:continue
   color={'B3':'#0072B2','cuVS individual':'#D55E00','Full FP16':'#222222'}.get(name,colors[(2*i)%20])
   display={'B3':'Ours (B3)','cuVS individual':'cuVS IVF-RaBitQ (individual)'}.get(name,name)
   label=f'{display}: {rr[0]["resident_mib"]:.2f} MiB'+degeneration(name)
   ax.plot([r['recall'] for r in rr],[r['qps'] for r in rr],'-o',lw=1.3,ms=3,color=color,label=label)
  ax.set(title=title,xlabel='recall@10',ylabel='QPS',yscale='log');ax.grid(alpha=.2);ax.legend(ncol=2)
 fig.suptitle('LAION 10K queries: template and resident-storage tradeoffs')
 fig.text(.5,.01,'Fixed native cuVS partition; measured strict Pareto points; no interpolation. A1200 is degenerate.',ha='center',fontsize=8)
 fig.tight_layout(rect=[0,.035,1,.96]);save(fig,'QPS_RECALL')
 mainrows=list(csv.DictReader((OUT/'MAIN_POINT_COMPARISON.csv').open()))
 fig,ax=plt.subplots(figsize=(8,4.5));style={'A':('#0072B2','o'),'L':('#009E73','^'),'D':('#CC79A7','v'),'B':('#E69F00','D')}
 for i,r in enumerate(mainrows):
  if r['execution']!='PASS':continue
  name=r['config_id'];color,marker=style[name[0]]
  x=float(r['resident_mib']);y=float(r['recall']);ax.scatter(x,y,c=color,marker=marker,s=36)
  offsets={'L750':(-24,22),'D750':(6,-18),'L700':(3,8),'D700':(3,-17),
   'L600':(3,-17),'D600':(3,8),'A1150':(-19,-17),'A1175':(-11,13),
   'A1200':(3,-11),'L800':(-8,13),'B3':(-20,-17)}
  offset=offsets.get(name,(3,3 if i%2 else -9))
  ax.annotate(name,(x,y),xytext=offset,textcoords='offset points',fontsize=7,
   arrowprops=dict(arrowstyle='-',lw=.45,color=color) if name in offsets else None)
 cap=read(OUT/'NATIVE_ERROR_REFERENCE.json')['resident_bytes']/2**20
 ax.axvline(cap,color='#D55E00',ls='--',label=f'RaBitQ resident: {cap:.2f} MiB')
 native_main=next(r for r in rows if r['config_id']=='cuVS individual' and r['top_c']==32)
 ax.scatter([cap],[native_main['recall']],marker='*',s=100,c='#D55E00',zorder=5,label='RaBitQ main point')
 ax.axhline(.95814,color='gray',ls=':',label='0.95814 quality target')
 ax.set(xlabel='Resident index memory (MiB)',ylabel='recall@10',ylim=(.775,.985),title='LAION fixed budget: top_c=32, R=256, local_k=32')
 ax.grid(alpha=.2);ax.legend();fig.tight_layout();save(fig,'MEMORY_RECALL')
 sels=read(OUT/'WINNER_LOCK.json')['selections'];lookup={r['point_id']:r for r in rows}
 fig,axes=plt.subplots(2,3,figsize=(12,7),sharey=True)
 for ax,factor in zip(axes.flat,[.75,.9,1.,1.2,1.5]):
  for i,(family,color) in enumerate([('A_nonempty','#0072B2'),('A+L/D','#009E73'),('A+B3','#E69F00'),('all','#CC79A7')]):
   for j,target in enumerate(TARGETS):
    s=next(s for s in sels if s['memory_cap_factor']==factor and s['target']==target and s['family']==family)
    y=None if s['point_id'] is None else lookup[s['point_id']]['qps']
    if y is not None:ax.bar(j+(i-1.5)*.19,y/1000,width=.18,color=color,label=family if j==0 else None)
    else:ax.text(j+(i-1.5)*.19,0,'×',color=color,ha='center',va='bottom')
  ax.set_xticks(range(5),['.90','.95','.95814','.97','.98'],rotation=30)
  native_targets=[]
  for j,target in enumerate(TARGETS):
   good=[r for r in rows if r['config_id']=='cuVS individual' and r['recall']>=target]
   if good:native_targets.append((j,max(r['qps'] for r in good)/1000))
  ax.scatter([x for x,y in native_targets],[y for x,y in native_targets],marker='D',s=22,color='#D55E00',label='RaBitQ',zorder=6)
  ax.set(title=f'Cap = {factor:.0%} of RaBitQ',xlabel='Target recall@10');ax.grid(axis='y',alpha=.2)
 axes[0,0].set_ylabel('Exploratory fastest passing QPS (thousands)')
 axes[1,0].set_ylabel('Exploratory fastest passing QPS (thousands)')
 from matplotlib.patches import Patch
 from matplotlib.lines import Line2D
 axes[1,2].axis('off')
 handles=[Patch(color=color,label=family) for family,color in [('Nondegenerate A','#0072B2'),('A + L/D','#009E73'),('A + B3','#E69F00'),('All STPQ','#CC79A7')]]
 handles+=[Line2D([],[],color='#D55E00',marker='D',ls='',label='RaBitQ external reference'),Line2D([],[],color='gray',marker='x',ls='',label='No qualifying measured point')]
 axes[1,2].legend(handles=handles,loc='center',fontsize=9)
 axes[1,2].text(.5,.12,'RaBitQ exceeds the 75% and 90% caps.\nBars show observed exploratory winners;\nindependent confidence tests are in the report.',ha='center',fontsize=8,transform=axes[1,2].transAxes)
 fig.tight_layout();save(fig,'TARGET_QPS')
 maxima=list(csv.DictReader((OUT/'MAXIMUM_RECALL.csv').open()))
 fig,ax=plt.subplots(figsize=(12,4))
 for j,r in enumerate(maxima):
  name=r['config_id'];y=float(r['max_recall']);ax.bar(j,y,color=style[name[0]][0]);ax.text(j,y,f'{y:.4f}',ha='center',va='bottom',rotation=90,fontsize=7)
 ax.set_xticks(range(len(maxima)),[r['config_id']+('†' if degeneration(r['config_id']) else '')+f'\n{float(r["resident_mib"]):.2f} MiB' for r in maxima],rotation=60,ha='right')
 ax.set(ylim=(max(0,min(float(r['max_recall']) for r in maxima)-.02),1.02),ylabel='Highest measured recall@10',title='Full tested grid; not a theoretical recall ceiling')
 ax.axhline(.95814,color='gray',ls='--',label='0.95814 target')
 ax.axhline(max(r['recall'] for r in rows if r['config_id']=='cuVS individual'),color='#D55E00',ls=':',label='RaBitQ maximum measured')
 ax.legend(fontsize=7);fig.text(.5,.01,'† Degenerate: A1200 = 16/8; L800 = Uniform8; other L = 8/4; D750 = 8-bit + drop32.',ha='center',fontsize=8)
 fig.tight_layout(rect=[0,.035,1,1]);save(fig,'MAXIMUM_RECALL')

if __name__=='__main__':main()
