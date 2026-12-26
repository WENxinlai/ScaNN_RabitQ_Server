from .common import *
os.environ['MPLCONFIGDIR']=str(CACHE/'mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'axes.grid':True,'grid.alpha':.18})
colors=['#006BA4','#D55E00','#009E73','#8A60A9','#44566C','#CA8861','#638C35']
names=['DEEP','DBpedia','Cohere','GIST','S100','S101','S102']
X=np.arange(7)
def save(fig,name):
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    for ext in ['png','pdf']:fig.savefig(dest/(name+'.'+ext),dpi=240,bbox_inches='tight',pad_inches=.1)
    plt.close(fig)
def bars(ax):
    ax.set_xticks(X,names,rotation=20)
def front(grid):
    peak=0;observed=[]
    for r,q in sorted(grid,reverse=True):
        if q>peak:peak=q;observed.append((r,q))
    return sorted(observed)
def plot():
    cal=table(OUT/'CALIBRATION_SUMMARY.csv')
    fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for k,m in enumerate(['p7','full','B','A']):
        y=[next(float(r['seconds'])*1000 for r in cal if r['dataset']==d and r['budget']=='120' and r['method']==m) for d in DATASETS]
        ax[0].bar(X+(k-1.5)*.2,y,.19,color=colors[k],label=['P7','All widths','B','A'][k])
    ax[0].set_yscale('log');ax[0].set_ylabel('Calibration (ms, log scale)')
    ax[0].set_title('Decision time including rejections')
    base=np.zeros(7)
    for j,(field,label) in enumerate(zip(['exact','project_scan','merge','model','replay'],['Exact GT','Project + scan','Merge','Model','Replay'])):
        y=np.array([next(float(r[field])*1000 for r in cal if r['dataset']==d and r['budget']=='120' and r['method']=='B') for d in DATASETS])
        ax[1].bar(X,y,.66,bottom=base,label=label,color=colors[j]);base+=y
    ax[1].set_title('B • component medians, 120% budget');ax[1].set_ylabel('Time (ms)')
    for a in ax:bars(a);a.legend(frameon=False,ncol=2,fontsize=8,loc='upper right');a.margins(y=.22)
    save(fig,'CALIBRATION')
    w=table(OUT/'WINDOWS.csv')
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for a,pct in zip(ax,['100','120']):
        for field,name,color,marker in [('hit_h','Contains reference h',colors[0],'o'),('exists90','Observed ≥90% exists',colors[1],'^'),('proxy_grid_ret','Chosen by proxy ≥90%',colors[2],'s')]:
            vals=[]
            for k in ['1','2','3','5','8']:
                sub=[x[field] for x in w if x['budget']==pct and x['route']=='B' and x['k']==k]
                vals.append(sum(v in ['True','YES'] if field!='proxy_grid_ret' else bool(v) and float(v)>=.9 for v in sub))
            a.plot(range(5),vals,marker=marker,color=color,label=name)
        a.set_xticks(range(5),['1','2','3','5','All']);a.set_xlabel('E2 window size');a.set_ylim(-.25,7.5)
        a.set_title(pct+'% budget');a.set_ylabel('Confirmed partitions (out of 7)')
    ax[0].legend(frameon=False,fontsize=8,loc='lower right')
    fig.suptitle('Confirmed grid evidence only • missing curves remain unknown')
    save(fig,'WINDOWS')
    b=table(OUT/'BUILD_SUMMARY.csv')
    fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for j,(k,name) in enumerate([('cuVS','cuVS'),('manual','Manual V5G'),('automatic','Automatic')]):
        ax[0].bar(X+(j-1)*.24,[float(r[k+'_median']) for r in b],.23,color=colors[j],label=name)
    ax[0].legend(frameon=False);ax[0].set_ylabel('Build time (s)');ax[0].set_title('From normalized GPU base to ready index')
    l,y,h=np.array([[float(r['ratio_'+k]) for r in b] for k in ['low','median','high']])
    ax[1].errorbar(X,y,yerr=[y-l,h-y],fmt='o',capsize=4,color=colors[0]);ax[1].axhline(1,color='#333',ls='--');ax[1].axhline(1.1,color=colors[1],ls=':')
    ax[1].set_title('Paired median with 95% CI');ax[1].set_ylabel('Automatic / cuVS time')
    for a in ax:bars(a)
    save(fig,'BUILD')
    t=table(OUT/'TARGETS.csv')
    fig,ax=plt.subplots(1,2,figsize=(11.5,4.6),layout='constrained')
    for a,pct in zip(ax,['100','120']):
        for j,d in enumerate(DATASETS):
            for m,marker in [('A','^'),('B','o'),('p7','s')]:
                rows=[r for r in t if r['method']==m and r['budget']==pct and r['dataset']==d]
                if not all(r.get('ret_ratio') for r in rows):continue
                a.scatter(float(rows[0]['mem_ratio'])*100,min(float(r['ret_ratio']) for r in rows)*100,marker=marker,s=65,facecolors='none' if m=='p7' else colors[j],edgecolors=colors[j],linewidth=1.6)
        a.axhline(90,color='#555',ls='--');a.axvline(100,color='#555',ls=':');a.set_title(pct+'% budget');a.set_xlabel('Index memory / cuVS (%)');a.set_ylabel('Worst measured retention (%)');a.set_xlim(75,122)
    ax[0].legend(handles=[Line2D([],[],color='black',marker=m,ls='',label=l) for l,m in [('A','^'),('B','o'),('P7','s')]],frameon=False,loc='lower left')
    fig.legend(handles=[Patch(color=c,label=l) for l,c in zip(names,colors)],loc='outside lower center',ncol=7,frameon=False)
    fig.suptitle('Paired retests • only indexes meeting every recall goal')
    save(fig,'MEMORY')
    grid=table(OUT/'GRID.csv');fig,axes=plt.subplots(4,2,figsize=(11,12),layout='constrained')
    legends=['cuVS','A','Ours','P7','Fixed reference']
    for d,a,label in zip(DATASETS,axes.flat,names):
        used=set();reject=[]
        for j,m in enumerate(['cuVS','A','B','p7','reference']):
            pick=next(x for x in t if x['budget']=='120' and x['method']==m and x['dataset']==d)
            if not pick['s']:reject.append(legends[j]);continue
            s=tuple(ast.literal_eval(pick['s']))
            pts=front([(float(r['recall']),float(r['qps'])) for r in grid if r['dataset']==d and tuple(ast.literal_eval(r['s']))==s])
            a.plot(*zip(*pts),color=colors[j],marker=['.','^','o','s','D'][j],ms=3+j,markerfacecolor='none',lw=1.5 if s not in used else 0,alpha=.93)
            used.add(s)
        a.set_yscale('log');a.set_ylabel('QPS');a.set_xlabel('recall@10');a.set_xlim(.87,1.002)
        a.set_title(label+(' • rejected: '+','.join(reject) if reject else ''))
    axes.flat[-1].axis('off')
    axes.flat[-1].legend(handles=[Line2D([],[],color=c,marker=m,label=n) for n,c,m in zip(legends,colors,['.','^','o','s','D'])],loc='center',frameon=False)
    fig.suptitle('120% budget • fixed-index observed Pareto points • C and R vary')
    save(fig,'CURVES')
    if not (OUT/'FRESH_TRIALS.csv').exists():return
    r=table(OUT/'FRESH_TRIALS.csv')
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for a,k,label in zip(ax,['changed','passed'],['Split differs from frozen partition','All recall goals reached after sweep']):
        for j,m in enumerate(['p7','main']):
            a.bar(X+(j-.5)*.36,[sum(x[k]=='True' for x in r if x['dataset']==d and x['method']==m) for d in DATASETS],.35,color=colors[j],label=['P7','P7.5'][j])
        bars(a);a.set_ylabel('Builds (out of 5)');a.set_title(label);a.set_ylim(0,6)
    fig.legend(*ax[0].get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False)
    save(fig,'STABILITY')
if __name__=='__main__':plot()
