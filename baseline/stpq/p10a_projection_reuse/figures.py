"""All axes, captions and booktabs tables use the released CSVs."""
from .common import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
mpl.rcParams.update({'font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':10,
    'axes.titleweight':'semibold','font.family':'DejaVu Sans','pdf.fonttype':42,
    'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
    'axes.edgecolor':'#a9b7c4','text.color':'#182c41','axes.labelcolor':'#283e50',
    'xtick.color':'#334962','ytick.color':'#334962','ytick.major.size':0,
    'axes.axisbelow':True,'grid.color':'#dbe4eb','grid.linewidth':.55,
    'legend.frameon':False,'legend.handlelength':1.3,'legend.columnspacing':1.3})
palette=['#50667e','#05796c','#dc7f33']
cmap=['#3866a4','#c26b22','#7b62a1','#419f9b','#a9b6c4']
sets=['DEEP256','DBPEDIA','COHERE','GIST']
names=['DEEP','DBpedia','Cohere','GIST']
x=np.arange(4)
def save(fig,name):
    for ext in ('png','pdf'):
        fig.savefig(OUT/'figures'/(name+'.'+ext),dpi=300,bbox_inches='tight',
            pad_inches=.07,metadata={'CreationDate':None,'ModDate':None} if ext=='pdf' else None)
    plt.close(fig)
def legend(fig,colors,names,ncol=3):
    fig.legend(handles=[Patch(facecolor=c,label=n) for c,n in zip(colors,names)],ncol=ncol,
               loc='upper center',bbox_to_anchor=(.5,1.01))
def lookup(key):
    return {(r['window'],r['dataset'],r['method']):r for r in table(OUT/(key+'.csv'))}
def render():
    (OUT/'figures').mkdir(exist_ok=True)
    rows=table(OUT/'RAW_TRIALS.csv')
    ab=lookup('ABLATION');mem=lookup('MEMORY')
    def arr(b,m,k,src=ab):return np.array([float(src[b,d,m][k]) for d in sets])
    # Stack per-stage means so totals are exactly the observed mean wall time.
    fig,ax=plt.subplots(figsize=(7.1,3.25))
    fig.subplots_adjust(top=.84,left=.19,right=.93,bottom=.14)
    y=np.array([j*2.6+u for j in range(4) for u in range(2)])
    left=np.zeros(8)
    for cells,col in zip([['exact'],['project'],['scan','merge'],['replay'],['sample','route','model','other']],cmap):
        vals=[np.mean([sum(float(r[k+'_ms']) for k in cells) for r in rows if
            (r['dataset'],r['method'],r['window'],r['valid'])==(d,m,'B2','True') and int(r['j'])]) for d in sets for m in ('A0','A4')]
        ax.barh(y,vals,left=left,color=col,height=.76)
        left+=vals
    for j,v in zip(y,left):ax.text(v+9,j,f'{v:.1f}',va='center',fontsize=8)
    ax.set_yticks(y,[n+'   '+m for n in names for m in ('A0','A4')])
    ax.invert_yaxis();ax.set_xlim(0,max(left)*1.13);ax.grid(axis='x')
    ax.set_xlabel('Calibration wall time (ms)   /   B2, mean of six builds')
    legend(fig,cmap,['Exact neighbors','Projection path','Scan + merge','Replay','Other'],5)
    save(fig,'calibration')
    fig,axs=plt.subplots(1,2,figsize=(7.1,2.75),gridspec_kw={'width_ratios':[1.2,1]})
    fig.subplots_adjust(top=.81,wspace=.38,bottom=.19)
    ax=axs[0]
    for j,(m,label) in enumerate(zip(['A1','A1B','A2','A4'],['Residual','Delayed GEMM','Shared input','Combined'])):
        b='B2'
        med=1-arr(b,m,'vs_A0_median');low=1-arr(b,m,'vs_A0_hi');hi=1-arr(b,m,'vs_A0_lo')
        ax.errorbar(x+(j-1.5)*.18,med,yerr=[med-low,hi-med],fmt='o',markersize=4.5,color=cmap[j],capsize=2)
    ax.axhline(0,color='#66737d',lw=.8)
    ax.set_xticks(x,names,rotation=18);ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.grid(axis='y');ax.set_ylabel('B2 reduction vs A0');ax.set_title('Paired savings',loc='left')
    ax=axs[1];ms=['A0','A1','A1B','A2','A4']
    vals=[float(ab['B2','DBPEDIA',m]['ms_median']) for m in ms]
    ax.bar(ms,vals,color=['#8093a9']+cmap)
    for j,v in enumerate(vals):ax.text(j,v+30,f'{v:.0f}',ha='center',fontsize=8)
    ax.set_ylim(0,max(vals)*1.17);ax.set_title('DBpedia',loc='left')
    ax.grid(axis='y');ax.set_ylabel('B2 median (ms)')
    legend(fig,cmap,['A1  Residual','A1B  Delayed GEMM','A2  Shared input','A4  Combined'],4)
    save(fig,'ablation')
    def group(ax,win,peak=False):
        for j,m in enumerate(('A0','A4','N')):
            if not peak:
                med=arr(win,m,'ms_median')/1000
                err=[med-arr(win,m,'ms_q25')/1000,arr(win,m,'ms_q75')/1000-med]
            else:
                med=arr(win,m,'peak_max',mem)/1024
                err=None
            bars=ax.bar(x+(j-1)*.255,med,.235,color=palette[j],yerr=err,
                   error_kw={'elinewidth':.8,'capsize':1.5,'ecolor':'#182838'})
            if win=='B2':
                ax.bar_label(bars,fmt='%.3f',fontsize=7.6,padding=3)
        ax.grid(axis='y');ax.set_xticks(x,names);ax.set_ylim(0,ax.get_ylim()[1]*1.10)
        ax.set_ylabel('Peak VRAM (GiB)' if peak else 'Median wall time (s)')
    labs=['SMQ A0  /  P9.5','SMQ A4  /  P10-A','cuVS  /  individual 8-bit']
    fig,ax=plt.subplots(figsize=(7.1,2.8));fig.subplots_adjust(top=.82)
    group(ax,'B2');legend(fig,palette,labs);save(fig,'preparation')
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.95));fig.subplots_adjust(top=.75,wspace=.32)
    for j,ax in enumerate(axes):
        group(ax,'B3',j);ax.set_title(['Full build','Max. sampled process usage'][j],loc='left')
    legend(fig,palette,labs);save(fig,'build_peak')
    tex=[]
    def tab(caption,heads,data):
        tex.extend([r'\begin{table*}[t]',r'\centering\small',r'\caption{'+caption+'}',
            r'\begin{tabular}{l'+'r'*(len(heads)-1)+'}',r'\toprule',' & '.join(heads)+r' \\',r'\midrule'])
        tex.extend(' & '.join(row)+r' \\' for row in data)
        tex.extend([r'\bottomrule',r'\end{tabular}',r'\end{table*}',''])
    for win,title,ms in [('B1','Encoding with precomputed transforms',['A0','A2','N']),
                         ('B2','Quantization preparation after partitioning',['A0','A1','A1B','A2','A4','N']),
                         ('B3','Complete index construction',['A0','A4','N'])]:
        data=[]
        for d,n in zip(sets,names):
            r=ab[win,d,ms[-2]]
            data.append([n]+['%.1f'%float(ab[win,d,m]['ms_median']) for m in ms]+[
                '%.3f [%.3f, %.3f]'%tuple(float(r['vs_N_'+k]) for k in ['median','lo','hi'])])
        note=' Native encoding writes into prepared lists.' if win=='B1' else ''
        tab(title+'. Median milliseconds over six rounds on V100. Last column gives the median paired time ratio with a 95\\% bootstrap interval.'+note,
             ['Dataset']+ms+[ms[-2]+'/N'],data)
    data=[]
    for r in table(OUT/'QUERY_REGRESSION.csv'):
        data.append([names[sets.index(r['dataset'])],r['target'],r['C']+'/'+r['R'],r['recall'],r['N_recall'],
            '%.0f'%float(r['qps']),'%.0f'%float(r['N_qps']),
            '%.2f [%.2f, %.2f]'%tuple(float(r[k]) for k in ['speedup','lo','hi']) if r['lo'] else '--'])
    tab('Frozen full-batch query points at seed 100. N denotes individual 8-bit IVF-RaBitQ. Intervals resample six paired forward and reverse rounds.',
        ['Dataset','Target','C/R','A4 recall','N recall','A4 QPS','N QPS','A4/N QPS'],data)
    (OUT/'tables.tex').write_text('\n'.join(tex))
if __name__=='__main__':render()
