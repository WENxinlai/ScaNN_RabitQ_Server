from .common import *
os.environ['MPLCONFIGDIR']=str(CACHE/'mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import matplotlib.patches as patches
from matplotlib.lines import Line2D
plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'axes.axisbelow':True,
 'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.labelcolor':'#233344','text.color':'#1b2b3c','axes.titleweight':'medium',
 'legend.frameon':False,'axes.edgecolor':'#9aa9ba','xtick.color':'#334459','ytick.color':'#334459'})
blue='#17658c';teal='#078477';amber='#db7528';pink='#a74462';ink='#2e4057';grey='#8599ac'
palette=[blue,teal,amber,pink,grey,ink]
def name(d):return {'DBPEDIA':'DBpedia','DEEP256':'DEEP-256','GIST':'GIST','COHERE':'Cohere'}.get(d,d.replace('LAION_','L-'))
def tab(key):return table(OUT/(key+'.csv'))
def save(fig,key):
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    for ext in ['png','pdf']:fig.savefig(dest/(key+'.'+ext),bbox_inches='tight',dpi=320,facecolor='white')
    plt.close(fig)
def panel(a,axis='x'):
    a.grid(axis=axis,color='#e4eaf0',lw=.65)
def line(a,x):
    a.axvline(x,color=ink,lw=.9,ls='--')
def series(xs,key):return np.array([float(x[key]) if x.get(key) else np.nan for x in xs])
def make():
    rows=tab('MAIN');ds=list(dict.fromkeys(x['dataset'] for x in rows));names=list(map(name,ds))
    y=np.arange(len(ds));one=[next(r for r in rows if r['dataset']==d) for d in ds]
    fig,axes=plt.subplots(1,2,figsize=(7.9,3.1),sharey=True,layout='constrained')
    a,b=axes
    for ax in axes:panel(ax)
    native=series(one,'mem_ratio')*100
    a.barh(y,native,height=.5,color=[teal if x<=100 else amber for x in native])
    for j,x in enumerate(native):a.text(max(x+1,102),j,f'{x:.1f}%',va='center',fontsize=8)
    a.set(yticks=y,yticklabels=names,xlim=(0,143),xlabel='Resident bytes / cuVS (%)',title='(a)  Actual index size')
    a.invert_yaxis();line(a,100)
    for j,d in enumerate(ds):
        group=[x for x in rows if x['dataset']==d and x.get('ret_ratio')]
        for k,x in enumerate(group):
            yp=j+.18*(k-(len(group)-1)/2)
            v,lo,hi=100*np.array([float(x[n]) for n in ['ret_ratio','ret_lo','ret_hi']])
            b.plot([lo,hi],[yp,yp],lw=1.2,c=grey)
            b.scatter(v,yp,s=18,c=blue if v>=95 else amber,zorder=4)
    for x in [90,95]:line(b,x)
    b.set(xlim=(84,112),title='(b)  Per-target throughput and 95% CI',xlabel='QPS / fixed 120% reference (%)')
    save(fig,'MEMORY_RETENTION')

    fig,axs=plt.subplots(2,4,figsize=(12,5.5),layout='constrained')
    grid=tab('GRID')
    for d,a in zip(ds,axs.flat):
        base=next(x for x in rows if x['dataset']==d);panel(a,'both')
        used=set()
        for s,co,m in [(base['s'],teal,'o'),(base['reference'],blue,'s'),('[]',amber,'^')]:
            if s in used:continue
            used.add(s)
            q=sorted([(float(x['recall']),float(x['qps'])) for x in grid if x['dataset']==d and tuple(ast.literal_eval(x['s']))==tuple(ast.literal_eval(s))],reverse=True)
            front=[]
            for pt in q:
                if not front or pt[1]>front[-1][1]:front.append(pt)
            if front:a.plot(*zip(*front),color=co,marker=m,ms=3,lw=1.35)
        for x in rows:
            if x['dataset']==d:a.axvline(float(x['target']),color='#909da8',lw=.65,ls=':')
        a.set(yscale='log',xlabel='recall@10',ylabel='QPS',title=name(d))
    ax=axs.flat[-1];ax.axis('off')
    ax.legend([Line2D([],[],color=c,marker=m,lw=1.5,ms=4) for c,m in [(teal,'o'),(blue,'s'),(amber,'^')]],['Ours','120% fixed reference','cuVS individual'],loc='upper left')
    ax.text(0,.53,'Observed Pareto points\nFixed split, varying C and R\nDotted lines mark targets.\nIdentical indexes drawn once.\nL denotes LAION Image.',transform=ax.transAxes,va='top',linespacing=1.5)
    save(fig,'FIXED_QPS_RECALL')

    rows2=tab('CALIBRATION_TRIALS')
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.1),sharey=True,layout='constrained')
    for a in axes:panel(a)
    a,b=axes
    for k,(method,j,label) in enumerate([('serial',0,'Cold serial'),('V2',0,'Shared GT'),('V2',1,'+ Replay map'),('V2',2,'+ Prefix')]):
        vals=[np.median([float(x['seconds'])*1000 for x in rows2 if x['dataset']==d and x['method']==method and int(x['step'])==j]) for d in ds]
        a.barh(y+(k-1.5)*.19,vals,height=.17,color=[grey,blue,amber,teal][k],label=label)
    a.set(yticks=y,yticklabels=names,title='(a)  Calibration median',xlabel='Milliseconds');a.invert_yaxis()
    a.legend(loc='upper right',fontsize=8)
    left=np.zeros(len(y))
    for k,(field,label) in enumerate([('gt','Exact GT'),('project','Projection'),('scan','Scan'),('merge','Merge'),('replay','Replay'),('other','Other')]):
        vals=[]
        for d in ds:
            z=[x for x in rows2 if x['dataset']==d and x['step']=='2' and x['method']=='V2']
            r=sorted(z,key=lambda x:float(x['seconds']))[len(z)//2]
            value=float(r[field]) if k<5 else float(r['seconds'])-sum(float(r[f]) for f in ('gt','project','scan','merge','replay'))
            vals.append(value*1000)
        b.barh(y,vals,left=left,height=.56,color=palette[k],label=label);left+=vals
    b.set(title='(b)  V2 median trial',xlabel='Milliseconds')
    b.legend(loc='upper right',ncol=2,fontsize=7.5,columnspacing=.8,handlelength=1.1)
    save(fig,'CALIBRATION')

    groups=[next(r for r in tab('BUILD_SUMMARY') if r['dataset']==d) for d in ds]
    fig,(a,b)=plt.subplots(1,2,figsize=(8,3.35),sharey=True,layout='constrained')
    for ax in (a,b):panel(ax)
    for j,(k,label) in enumerate([('cuVS','cuVS'),('manual','Manual'),('automatic','Ours')]):
        a.barh(y+.23*(j-1),series(groups,k+'_median'),height=.21,color=[amber,grey,teal][j],label=label)
    a.set(title='(a)  Full build from GPU base',xlabel='Median wall time (s)',yticks=y,yticklabels=names)
    a.invert_yaxis();a.legend(ncol=3,loc='lower right',fontsize=8,handlelength=1,columnspacing=.8)
    for j,x in enumerate(groups):
        v=float(x['ratio_median']);b.plot([float(x['ratio_low']),float(x['ratio_high'])],[j,j],c=grey)
        b.scatter(v,j,s=32,c=teal if v<=1.1 else pink,zorder=4)
    line(b,1);line(b,1.1);b.set(title='(b)  Paired median and 95% CI',xlabel='Automatic / cuVS build time')
    save(fig,'BUILD')

    fig,axs=plt.subplots(1,2,figsize=(7.7,3.2),sharey=True,layout='constrained')
    for a,k,title in zip(axs,['reached','qps90'],['(a)  Recall target','(b)  Recall and ≥90% QPS']):
        for j,d in enumerate(ds):
            for x in tab('STABILITY'):
                if x['dataset']!=d:continue
                i=int(x['trial']);ok=x[k]==x['targets']
                a.add_patch(patches.Rectangle((i-.47,j-.43),.94,.86,color=teal if ok and x['tier']=='1' else blue if ok else pink))
                a.text(i,j,x[k]+'/'+x['targets'],ha='center',va='center',color='white',fontsize=8)
        a.set(xlim=(.5,5.5),ylim=(6.5,-.5),yticks=y,yticklabels=names,xticks=range(1,6),xlabel='Build trial',title=title)
    axs[0].legend(handles=[patches.Patch(color=c,label=l) for c,l in [(teal,'Tier 1 pass'),(blue,'Tier 2 pass'),(pink,'Miss')]],loc='upper center',bbox_to_anchor=(1,-.19),ncol=3)
    save(fig,'STABILITY')

    data=tab('CUMULATIVE_FRESH')
    fig,axs=plt.subplots(1,3,figsize=(9,3.5),sharey=True,layout='constrained')
    for a,n in zip(axs,[100000,1000000,10000000]):
        panel(a);line(a,0)
        for j,d in enumerate(ds):
            g=[x for x in data if x['dataset']==d and x['state']!='N/A']
            for k,target in enumerate(sorted(set(x['target'] for x in g))):
                vals=series([x for x in g if x['target']==target],'saved_'+str(n))
                yp=j+.18*(k-.8)
                a.plot([min(vals),max(vals)],[yp,yp],color=grey,lw=1.5)
                a.scatter(np.median(vals),yp,color=teal if np.median(vals)>=0 else pink,s=19,zorder=4)
        a.set(yticks=y,yticklabels=names,ylim=(6.6,-.6),title=f'{n:,} queries',xlabel='Modeled seconds saved')
    fig.suptitle('One build and repeated full batches   /   Per-target median and range across eligible trials',fontsize=10)
    save(fig,'CUMULATIVE')
if __name__=='__main__':make()
