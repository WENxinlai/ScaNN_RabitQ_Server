from .common import *
os.environ['MPLCONFIGDIR']=str(CACHE/'mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.grid':True,'grid.alpha':.17,'axes.axisbelow':True})
colors=['#156a9a','#ce643d','#16755e','#5e4c9b','#b48329','#37485e','#ad4c8d']
names=['DEEP','DBpedia','Cohere','GIST','S100','S101','S102']
def save(fig,name):
    p=OUT/'figures';p.mkdir(exist_ok=True)
    for suffix in ['pdf','png']:fig.savefig(p/(name+'.'+suffix),dpi=235,bbox_inches='tight')
    plt.close(fig)
def plot(z,cal,sensitivity):
    fig,axes=plt.subplots(1,3,figsize=(11,3.35),layout='constrained')
    for j,d in enumerate(DATASETS):
        a=[x for x in z['SPECTRUM'] if x['dataset']==d]
        for ax,k,l in zip(axes,['E1','E2','E'],['post_route','post_route','rerank_loss']):
            ax.scatter([x[k] for x in a],[100*x[l] for x in a],s=22,color=colors[j],label=names[j],marker=['o','s','^','D','+','x','v'][j])
    for ax,x,y in zip(axes,['Cumulative energy E1','Squared energy E2','Spectral distortion proxy E'],['Routed GT surviving stage 1 (%)']*2+['Rerank loss (pp)']):
        ax.set(xlabel=x,ylabel=y)
    axes[2].set_xscale('log');axes[0].legend(fontsize=7,ncol=2)
    fig.suptitle('V5G fixed indexes at C = 64 and R = 128')
    save(fig,'SPECTRUM')
    fig,ax=plt.subplots(1,2,figsize=(8,3.3),layout='constrained')
    for j,h in enumerate([160,192]):
        a=sorted([x for x in z['GRID'] if x['dataset']=='COHERE' and x['s']==([160,288,320] if h==160 else [192,192,384]) and x['R']==128 and x['C']<=256],key=lambda x:x['C'])
        for aa,k in zip(ax,['scans','qps']):
            aa.plot([x['recall'] for x in a],[x[k]/1000 for x in a],'-o',ms=3,label=f'{h}D head',color=colors[j])
            for x in a:
                if x['C'] in (96,128):aa.annotate(str(x['C']),(x['recall'],x[k]/1000),xytext=(-16,(5 if j else -10)),textcoords='offset points',fontsize=7)
            aa.set(xlabel='recall@10',ylabel='Scanned vectors per query (k)' if k=='scans' else 'QPS (k)',xlim=(.91,.991))
            aa.axvline(.96517,color='.55',ls=':',lw=.85)
    ax[0].legend();fig.suptitle('Cohere at R = 128  ·  Numbers indicate C')
    save(fig,'COHERE')
    fig,axes=plt.subplots(1,3,figsize=(10,3.4),sharey=True,layout='constrained')
    for d,ax in zip(DATASETS[4:],axes):
        a=[x for x in z['TARGETS'] if x['dataset']==d and x['budget']==120 and x['method']=='direct']
        base=np.zeros(3)
        for j,k in enumerate(['route_loss','local_loss','merge_loss','rerank_loss']):
            vals=[100*next(y[k] for y in z['GRID'] if y['dataset']==d and tuple(y['s'])==x['s'] and y['C']==x['C'] and y['R']==x['R']) for x in a]
            ax.bar(range(3),vals,bottom=base,color=colors[j],width=.55,label=['Route','Local','Merge','Rerank'][j]);base+=vals
        ax.set_xticks(range(3),[str(x['target']) for x in a]);ax.set_title(d[-4:]);ax.set_xlabel('Recall target')
        ax.scatter(range(3),[100*(1-x['target']) for x in a],marker='_',s=460,c='black',linewidth=1.8,label='Allowed loss')
    axes[0].set_ylabel('Loss (pp)');axes[-1].legend(fontsize=7,loc='upper left',bbox_to_anchor=(1,1))
    fig.suptitle('LAION Image  ·  Direct recommendations at 120%')
    save(fig,'LAION_LOSSES')
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
    for j,(method,b,label) in enumerate([('p5',120,'P5'),('joint',100,'P7 100%'),('joint',120,'P7 120%')]):
        vals=[next(t['median'] for t in cal if t['dataset']==d and t['budget']==b and t['method']==method) for d in DATASETS]
        axes[0].bar(np.arange(7)+(j-1)*.25,vals,.23,color=colors[j],label=label)
    axes[0].set_xticks(range(7),names,rotation=30);axes[0].set_ylabel('Calibration (s)');axes[0].legend(fontsize=8)
    a=sensitivity[-3:]
    for j,k in enumerate(['global_pp','sub_pp']):axes[1].bar(np.arange(3)+(j-.5)*.32,[x[k] for x in a],.3,label=['Full GT','Subset GT'][j],color=colors[j])
    axes[1].set_xticks(range(3),['PCA 100k','10% clusters','20% clusters']);axes[1].set_ylabel('Stage 1 coverage bias (pp)');axes[1].legend()
    save(fig,'CALIBRATION')
    fig,axes=plt.subplots(4,2,figsize=(9,10),layout='constrained')
    for ax,d,label in zip(axes.flat,DATASETS,names):
        a=[x for x in z['GRID'] if x['dataset']==d]
        targets=[x for x in z['TARGETS'] if x['dataset']==d and x['budget']==120]
        win=next((x.get('s') for x in targets if x['method']=='reference'),None)
        chosen=next((x.get('s') for x in targets if x['method']=='direct'),None)
        for s in sorted({tuple(x['s']) for x in a},key=lambda s:(s==chosen or s==win,not s)):
            h=0 if s==chosen else 1 if not s else 2 if s==win else 3
            front=[];mx=-1
            for row in sorted([x for x in a if tuple(x['s'])==s],key=lambda x:(-x['recall'],-x['qps'])):
                if row['qps']>mx:front.append(row);mx=row['qps']
            ax.plot([x['recall'] for x in front],[x['qps'] for x in front],color=(colors+['gray'])[h] if h!=3 else '#bbc2c7',lw=.7 if h==3 else 1.5,marker=None if h==3 else 'o',ms=2.6)
        for x in targets:
            if x['method']=='direct':ax.plot(x['recall'],x['grid_qps'],'*',color='black',ms=7)
        ax.set(title=label+('  ·  same winner' if win==chosen else ''),xlabel='recall@10',ylabel='QPS',yscale='log',xlim=(.88,1.001))
    axes.flat[-1].axis('off')
    axes.flat[-1].legend(handles=[Line2D([],[],color=c,label=l,marker=m) for c,l,m in zip(colors[:3]+['#bbc2c7','black'],['Ours','cuVS individual','120% reference','Other fixed indexes','Direct recommendation'],['o','o','o',None,'*'])],loc='center',frameon=False)
    fig.suptitle('Observed frontiers  ·  One fixed index per line  ·  C and R vary')
    save(fig,'FIXED_INDEX')
    for title in ['RETENTION','BUILD']:
        fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
        for ax,b in zip(axes,[100,120]):
            if title=='BUILD':
                a=[x for x in z['BUILD_SUMMARY'] if x['budget']==b]
                for j,k in enumerate(['cuVS','manual','auto']):
                    ax.bar(np.arange(7)+(j-1)*.25,[x.get(k,np.nan) for x in a],.23,label=k,color=colors[j])
                ax.set_ylabel('Fresh build (s)')
                for j,x in enumerate(a):
                    if not x['success']:ax.text(j,x['cuVS']+.06,'Reject',ha='center',fontsize=7)
            else:
                for j,k in enumerate(['direct','sweep','p5']):
                    for n,d in enumerate(DATASETS):
                        a=[x for x in z['TARGETS'] if x['dataset']==d and x['budget']==b and x['method']==k]
                        value=min([x.get('ret_ratio',0) for x in a])*100
                        ax.bar(n+(j-1)*.25,value,.23,label=k if n==0 else None,color=colors[j])
                        if not value:ax.plot(n+(j-1)*.25,3,'x',c=colors[j],ms=5)
                ax.axhline(90,ls='--',c='.25',lw=.8);ax.set_ylabel('Worst retention (%)  ·  × unavailable')
            ax.set_xticks(range(7),names,rotation=30);ax.set_title(f'{b}% of cuVS index bytes')
        axes[1].legend(loc='upper left',bbox_to_anchor=(1,1))
        save(fig,title)
