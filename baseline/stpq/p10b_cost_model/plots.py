"""Redraw entirely from CSV, without importing CUDA."""
from .core import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.titleweight':'bold','axes.labelcolor':'#24364b'})
PALETTE=['#606f85','#da782c','#096b70']
SHORT=['DEEP','DBpedia','Cohere','GIST']
def save(fig,name):
    for ext in ['png','pdf']:
        fig.savefig(OUT/(name+'.'+ext),dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def history():
    raw=rows(OUT/'MODEL_COMPARISON.csv')
    group=[r for r in raw if r['budget']=='100' and r['scope']=='all']
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.55),layout='constrained')
    for ax,col,title in zip(axes,['median_APE_pct','rho'],['Median APE (%)','Spearman rank correlation']):
        for j,(name,color) in enumerate(zip(MODELS,PALETTE)):
            vals=[float(next(r[col] for r in group if r['dataset']==d and r['model']==name)) for d in DS]
            x=np.arange(4)+(j-1)*.24
            if col=='rho':ax.scatter(x,vals,color=color,s=25,marker=['s','^','o'][j])
            else:ax.bar(x,vals,width=.225,color=color,label=name)
        ax.set_xticks(range(4),SHORT)
        ax.set_axisbelow(True);ax.grid(axis='y',color='#e3e7ec')
        ax.set_title(title)
    axes[0].legend(frameon=False,ncol=3,fontsize=7,handlelength=.9,columnspacing=.9)
    axes[0].set_ylim(0,107);axes[1].set_ylim(.82,1.008)
    fig.suptitle('P7.5  /  Native partition, 100% budget  ·  1,560 historical configurations',fontsize=9)
    save(fig,'Fig2_history')
    data=[r for r in rows(OUT/'HISTORICAL_POINTS.csv') if r['budget']=='100']
    fig,axes=plt.subplots(1,3,figsize=(7.05,2.83),sharex=True,sharey=True,layout='constrained')
    for ax,m in zip(axes,MODELS):
        for d,label,c in zip(DS,SHORT,['#6f59ad','#d67423','#087c79','#3d679c']):
            a=[r for r in data if r['dataset']==d]
            ax.scatter([1000*float(r['seconds']) for r in a],[1000*float(r[m]) for r in a],s=5,
                       alpha=.65,linewidth=0,color=c,label=label)
        ax.plot([.018,140],[.018,140],ls='--',lw=.9,c='black',label='y = x')
        ax.set(xscale='log',yscale='log',title=m,xlim=(.018,140),ylim=(.018,140))
        ax.set_aspect('equal')
    fig.suptitle('P7.5  /  Native partition, 100% budget  ·  batch latency',fontsize=9)
    axes[0].set_ylabel('Predicted (ms)');axes[1].set_xlabel('Measured (ms)')
    axes[-1].legend(frameon=False,fontsize=6,loc='lower right',handlelength=1.1,markerscale=1.8)
    save(fig,'Fig3_prediction')
def comparison():
    data=rows(OUT/'STRATEGY_COMPARISON.csv')
    targets=[(d,g) for d in DS for g in GOALS[d]]
    labels=['DEEP .95','DEEP .97','DBp .95','DBp .97','Cohere .96517','GIST .912']
    methods=['Min-Error','Min-Scan','Min-Compute','CM-5','CM-11']
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.48),layout='constrained')
    cmap=LinearSegmentedColormap.from_list('ret',['#fff0d5','#e4f0ec','#00665f'])
    for ax,view,title in zip(axes,['direct','retrospective'],['(a) Locked predictions','(b) Tuned on the same index']):
        vals=np.full((5,6),np.nan);txt={}
        for j,(d,g) in enumerate(targets):
            for i,k in enumerate(methods):
                x,=[r for r in data if r['view']==view and r['dataset']==d and float(r['target'])==g and r['strategy']==k]
                if x['retention']:
                    vals[i,j]=float(x['retention'])*100;txt[i,j]=f'{vals[i,j]:.1f}'
                else:txt[i,j]='Fail' if x['status']!='PASS' else 'N/A'
        ax.imshow(vals,vmin=70,vmax=100,cmap=cmap,aspect='auto')
        ax.set_facecolor('#f3e6e6')
        for (i,j),label in txt.items():
            ax.text(j,i,label,ha='center',va='center',fontsize=7,color='white' if vals[i,j]>=95 else '#142d3a')
        ax.set_xticks(range(6),labels,rotation=28,ha='right',fontsize=7)
        ax.set_yticks(range(5),methods if view=='direct' else ['']*5)
        ax.tick_params(length=0);ax.set_title(title,fontsize=9)
        for sp in ax.spines.values():sp.set_visible(False)
    fig.suptitle('P10-B  /  QPS relative to the fixed-index replay-pool Oracle (%)',fontsize=9)
    save(fig,'Fig1_retention')
    table=[r'\begin{tabular}{lrrrr}',r'\hline',r'Score & Pass & Direct (\%) & Pass & Tuned (\%) \\',r'\hline']
    summary=rows(OUT/'SUMMARY.csv')
    for k in methods:
        parts=[k]
        for mode in ('direct','retrospective'):
            x,=[r for r in summary if r['view']==mode and r['strategy']==k]
            parts.extend([x['passed']+'/6',f"{100*float(x['retention_median']):.1f}" if x['retention_median'] else '--'])
        table.append(' & '.join(parts)+r' \\')
    table += [r'\hline',r'\end{tabular}']
    (OUT/'strategy.tex').write_text('% Median paired throughput retention on passing targets only. CM-1 = Min-Compute here.\n'+'\n'.join(table)+'\n')
if __name__=='__main__':
    history()
    if (OUT/'STRATEGY_COMPARISON.csv').exists():comparison()
