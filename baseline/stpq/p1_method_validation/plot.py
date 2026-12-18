"""Publication figures from measured records only; PNG and vector PDF."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *
from .statistics import csvread
COL=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'legend.fontsize':7,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
FIG=OUT/'figures'
def save(fig,name):
 FIG.mkdir(exist_ok=True);fig.tight_layout();fig.savefig(FIG/(name+'.png'),dpi=320,bbox_inches='tight');fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def pareto(rows):
 out=[];best=-1
 for row in sorted(rows,key=lambda z:(-float(z['recall']),-float(z['qps']))):
  if float(row['qps'])>best:out.append(row);best=float(row['qps'])
 return sorted(out,key=lambda z:float(z['recall']))
def main():
 formal=read(OUT/'FORMAL_SUMMARY.json');la=[r for r in formal if r['dataset']=='LAION'];fig,ax=plt.subplots(1,3,figsize=(7.2,2.4));labels=['Two-tier\n[9,7]','Three-tier\n[10,8,7]']
 for j,(key,title,scale) in enumerate([('neighbor_rmse','Neighbor IP RMSE',1e5),('cuda_recall','recall@10',1),('qps','QPS (thousands)',.001)]):
  vals=[r[key]*scale for r in la];ax[j].bar(range(2),vals,color=[COL[3],COL[1]],width=.6);ax[j].set_xticks(range(2),labels);ax[j].set_title(title+(' ($10^{-5}$)' if j==0 else ''))
  for k,v in enumerate(vals):ax[j].annotate(f'{v:.5f}' if j==1 else f'{v:.2f}',(k,v),xytext=(0,3),textcoords='offset points',ha='center',fontsize=7)
  if j==1:ax[j].axhline(FP16['LAION']-.002,ls='--',color='black',lw=.8,label='Quality threshold');ax[j].set_ylim(.9575,.9604);ax[j].legend(loc='upper left');ax[j].text(.5,.72,'Delta: 0.023 pp\n95% CI: [-0.002, 0.048]',transform=ax[j].transAxes,ha='center',fontsize=6)
 save(fig,'LAION_TWO_VS_THREE')
 fig,axes=plt.subplots(1,2,figsize=(7.2,2.65));names={'A1':'Mode A: deployed','A2':'Mode A: narrower head','B1':'Mode B: [10,8,7]'}
 for ax,ds in zip(axes,['COHERE','GIST']):
  rows=csvread(OUT/'p1_2'/ds/'BENCH_RESULTS.csv')
  for j,n in enumerate(['A1','A2','B1']):
   rr=pareto([r for r in rows if r['config_id']==n]);ax.plot([float(r['recall']) for r in rr],[float(r['qps']) for r in rr],linestyle='-',marker=['o','^','s'][j],color=[COL[0],'#56B4E9',COL[1]][j],ms=3,lw=1,label=names[n])
  ax.set(xlabel='recall@10',ylabel='QPS',title=ds,xlim=(.9,1.001));ax.set_yscale('log');ax.axvline(FP16[ds]-.002,color='gray',ls=':',lw=.8);ax.grid(alpha=.2);ax.legend()
 save(fig,'CROSS_TEMPLATE_RECALL_QPS')
 alloc=read(OUT/'p1_3/ALLOCATOR_COMPARISON.json');fig,axes=plt.subplots(1,2,figsize=(7.2,2.8));methods=['A0','A1','A2_077','A3_Top3'];w=.18
 for j,m in enumerate(methods):
  for i,ds in enumerate(DATASETS):
   rr=[r for r in alloc if r['dataset']==ds and r['allocator']==m and (m!='A3_Top3' or (r['seed']==100 and r['pseudo_count']==512))];r=rr[0] if rr else {};x=i+(j-1.5)*w
   if r.get('recall') is not None:
    ref=read(OUT/'p1_3'/ds/'FORMAL_REFERENCE.json')['fp16_recall'];axes[0].bar(x,(ref-r['recall'])*100,width=w,color=COL[j],label={'A0':'Theory','A1':'E1 >= 0.70','A2_077':'E1 >= 0.77','A3_Top3':'Base-calibrated'}[m] if i==0 else None)
   else:axes[0].text(x,0,'×',color=COL[j],ha='center')
   ratio=r.get('qps_ratio_to_oracle')
   if ratio is not None:axes[1].bar(x,ratio,width=w,color=COL[j],label={'A0':'Theory','A1':'E1 >= 0.70','A2_077':'E1 >= 0.77','A3_Top3':'Base-calibrated'}[m] if i==0 else None)
   else:axes[1].text(x,.04,'×',color=COL[j],ha='center')
 axes[0].axhline(.2,color='black',ls='--',lw=.8);axes[0].set_ylabel('Recall loss vs. FP16 (pp)');axes[1].axhline(.95,color='black',ls='--',lw=.8);axes[1].set_ylabel('QPS / best passing oracle');axes[1].set_ylim(0,1.15)
 from matplotlib.patches import Patch
 for ax in axes:
  ax.set_xticks(range(len(DATASETS)),['LAION','Cohere','GIST','OpenAI','DEEP'],rotation=20)
  pass
 fig.legend(handles=[Patch(facecolor=COL[j],label=label) for j,label in enumerate(['Theory','E1 >= 0.70','E1 >= 0.77','Base-calibrated'])],ncol=4,loc='upper center',bbox_to_anchor=(.5,1.08))
 axes[0].set_yscale('symlog',linthresh=.2,linscale=.6)
 axes[0].set_yticks([-.2,0,.2,1,10,50])
 from matplotlib.ticker import FuncFormatter
 axes[0].yaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'))
 axes[0].set_ylabel('Recall loss vs. FP16 (pp; symlog)')
 axes[1].set_title('x: no selection or failed quality',fontsize=7);save(fig,'ALLOCATOR_GENERALIZATION')
 rows=csvread(OUT/'p1_4/RESULTS.csv');fig,ax=plt.subplots(figsize=(3.5,2.6))
 for r in rows:
  if r['beta_head']!=r['beta_delta']:continue
  mixed='10' in r['bits'];rot=r['rotation']=='True';bias=r['beta_head']=='True';ax.scatter(float(r['residual_nmse']),float(r['neighbor_rmse']),marker='o' if rot else 's',s=40,facecolors=(COL[1] if mixed else COL[2]) if bias else 'none',edgecolors=COL[1] if mixed else COL[2],label=None)
 ax.set(xlabel='Residual reconstruction NMSE',ylabel='Neighbor IP RMSE',title='Same 128/128/256 boundaries');ax.set_yscale('log');ax.grid(alpha=.2)
 from matplotlib.lines import Line2D
 ax.legend(handles=[Line2D([],[],color=COL[2],marker='o',ls='',label='[8,8,8]'),Line2D([],[],color=COL[1],marker='o',ls='',label='[10,8,7]'),Line2D([],[],color='gray',marker='s',ls='',label='No rotation'),Line2D([],[],color='gray',marker='o',markerfacecolor='none',ls='',label='Bias off')],fontsize=7)
 save(fig,'RECONSTRUCTION_VS_IP_ERROR')
 clean=read(OUT/'p1_4/STAGE_ISOLATED_BIAS.json');fig,axes=plt.subplots(1,2,figsize=(7.2,2.6))
 for ax,rot in zip(axes,[False,True]):
  for j,bits in enumerate([[8,8,8],[10,8,7]]):
   vals=[]
   for s1,fin in [(False,False),(True,False),(False,True),(True,True)]:vals.append(next(r['recall'] for r in clean if r['bits']==bits and r['rotation']==rot and r['stage1_beta']==s1 and r['final_beta']==fin))
   ax.bar(np.arange(4)+(j-.5)*.32,vals,width=.32,color=[COL[2],COL[1]][j],label=str(bits))
  ax.set_xticks(range(4),['None','Stage 1','Final score','Both']);ax.set_ylim(.945,.961);ax.axhline(.95814,ls='--',color='black',lw=.8);ax.set_ylabel('recall@10');ax.set_title('Rotation '+('on' if rot else 'off'));ax.legend()
 save(fig,'ROTATION_BIAS_ABLATION')
 cost=read(OUT/'p1_3/CALIBRATION_COST.json');fig,ax=plt.subplots(figsize=(7.2,2.6));keys=['pseudo_gt_s','candidate_encoding_s','quality_calibration_s','gpu_timing_s'];names=['Pseudo GT','Candidate encoding','Quality evaluation','GPU timing'];xx=[];labs=[]
 for i,ds in enumerate(DATASETS):
  for j,gen in enumerate(['Top1','Top3']):
   rr=[r for r in cost if r['dataset']==ds and r['generator']==gen]
   if not rr:continue
   row=rr[0];x=i*2.5+j;bottom=0
   for k,key in enumerate(keys):v=row[key];ax.bar(x,v,bottom=bottom,color=COL[k],width=.8,label=names[k] if i==0 and j==0 else None);bottom+=v
   xx.append(x);labs.append(ds+'\n'+gen)
 ax.set_xticks(xx,labs,fontsize=6);ax.set_ylabel('Calibration work (seconds)');ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,1.18));save(fig,'CALIBRATION_BUILD_OVERHEAD')
if __name__=='__main__':main()
