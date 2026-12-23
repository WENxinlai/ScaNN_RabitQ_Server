from .aggregate import *
os.environ['MPLCONFIGDIR']=str(CACHE/'mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
labels=['DBpedia','GIST','DEEP-256','Cohere','LAION S100']
colors=['#11639c','#cd5502','#007d69','#854692','#b12448']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'pdf.fonttype':42})
def save(fig,name):
    for fmt in ['png','pdf']:
        fig.savefig(OUT/(name+'.'+fmt),dpi=240,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def smart(ax):
    ax.grid(axis='y',color='#d5dce1',alpha=.75)
    ax.tick_params(direction='out')
def charts():
    w,bs,rat,qps,qs,quality,mem,stages,times=aggregate()
    def get(d,win,v):
        return next(r['median'] for r in bs if r['dataset']==d and r['window']==win and r['version']==v)
    x=np.arange(5)
    fig,(a,b)=plt.subplots(1,2,figsize=(12,4.6),layout='constrained',gridspec_kw={'width_ratios':[1.5,1]})
    for j,d in enumerate(DATASETS):
        a.plot(VERS[:-1],[get(d,'A',v) for v in VERS[:-1]],marker='o',color=colors[j],label=labels[j])
    a.set_yscale('log');a.set_ylabel('Encoding time (s, log scale)');a.set_title('A   Encoder ablation')
    a.legend(ncol=3,fontsize=8.5,loc='upper center',bbox_to_anchor=(.5,-.10))
    for i,v in enumerate(['V41','V5S']):
        b.bar(x+(i-.5)*.36,[get(d,'A',v) for d in DATASETS],width=.35,color=colors[i],label=['41 / 41','AbsMax / coarse-to-fine'][i])
    b.set_xticks(x,labels,rotation=22);b.legend(fontsize=8.5)
    b.set_ylabel('Encoding time (s)');b.set_title('B   Same CUDA backend and scatter layout')
    for ax in [a,b]:smart(ax)
    save(fig,'ABLATION')
    fig,axes=plt.subplots(1,3,figsize=(13,4.4),layout='constrained')
    for ax,win,title in zip(axes,'ABC',['A   Encoding','B   After partitioning','C   Complete build']):
        for j,v in enumerate(['V0',w,'cuVS']):
            ax.bar(x+(j-1)*.26,[get(d,win,v) for d in DATASETS],width=.25,label=v,color=[colors[0],colors[2],colors[1]][j])
        ax.set_xticks(x,labels,rotation=25);ax.set_title(title)
        ax.set_yscale('log');ax.set_ylabel('Median seconds (log scale)')
        smart(ax)
    axes[0].legend(fontsize=9,ncol=3,loc='upper right')
    axes[0].set_ylim(top=35)
    fig.supxlabel('A includes native fused inverted writes.  B and C end with a query-ready index.',fontsize=9)
    save(fig,'BUILD')
    def group(s):
        if s.startswith('search_'):return 'Search'
        if s.startswith('pack_'):return 'Pack'
        if 'bias' in s or 'beta' in s or 'center_projection' in s:return 'Bias'
        if s=='fused_mid':return 'Mid fused'
        if s=='fused_far':return 'Far fused'
        if 'projection' in s or s in ('full_residual','fused_head','head_fp16','fp16_head_write'):return 'Projection + head'
        return 'Other'
    fig,axes=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
    for ax,v in zip(axes,['V0',w]):
        bot=np.zeros(5)
        for key,color in zip(['Projection + head','Search','Pack','Bias','Mid fused','Far fused','Other'],colors+['#b08a1d','#7e8890']):
            sub=[r for r in stages if r['version']==v and r['window']=='A']
            vals=np.array([sum(r['gpu_event_s'] for r in sub if r['dataset']==d and group(r['stage'])==key) for d in DATASETS])
            if vals.sum()>0:
                ax.bar(x,vals,bottom=bot,label=key,color=color)
                bot+=vals
        ax.set_xticks(x,labels,rotation=18);ax.set_title(v+'    •    separate instrumented pass')
        ax.legend(fontsize=8,loc='upper right');ax.set_ylabel('CUDA event span (s)');smart(ax)
    save(fig,'HOTSPOTS')
    fig,(a,b)=plt.subplots(1,2,figsize=(11,5.1),sharey=True,layout='constrained')
    ticks=[];j=0
    for di,d in enumerate(DATASETS):
        for tc,r,t in POINTS[d][:-1]:
            ticks.append(f'{labels[di]}   {tc}/{r}')
            v=next(z for z in quality if z['version']==w and z['dataset']==d and int(z['top_c'])==tc)
            for ax,mid,lo,hi in [(a,*[float(v[k]) for k in ('v0_loss_pp','v0_lo95','v0_hi95')])]:
                ax.plot([lo,hi],[j,j],lw=2,c=colors[di]);ax.scatter(mid,j,color=colors[di])
            for ref,off,mark in [('V0',-.13,'o'),('V1',.13,'s')]:
                z=next(z for z in qs if z['dataset']==d and z['top_c']==tc and z['ref']==ref)
                b.plot([z['lo'],z['hi']],[j+off]*2,c=colors[di]);b.scatter(z['ratio'],j+off,c=colors[di],marker=mark,label='vs '+ref if not j else None)
            j+=1
    a.axvline(.02,c='#c14e1d',ls='--',label='Strict limit');a.axvline(0,c='gray',lw=.8)
    b.axvline(1,c='gray',ls='--')
    a.set_xlabel('Recall@10 loss vs V0 (pp)');b.set_xlabel('Throughput ratio')
    a.set_yticks(range(j),ticks);a.set_ylim(j-.4,-.6)
    for ax in [a,b]:ax.grid(axis='x',alpha=.3);ax.legend(loc='upper center',bbox_to_anchor=(.5,1.13),ncol=2)
    fig.suptitle(w+'   •   Paired 95% intervals by working point')
    save(fig,'REGRESSION')
if __name__=='__main__':charts()
