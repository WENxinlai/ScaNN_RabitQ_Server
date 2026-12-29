"""Regenerate from the archived numeric tables without loading vectors."""
from common import *
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
figdir=out/'figures'
figdir.mkdir(exist_ok=True)
names={'DEEP256':'DEEP-256','DBPEDIA':'DBpedia-1536','COHERE':'Cohere-768','GIST':'GIST-960'}
order=['DEEP256','DBPEDIA','COHERE','GIST']
legend=['SMQ','RaBitQ','SAQ8','SAQfit','FP16','MRQ','MRQ2','MRQ+']
cm=['#106b66','#c64f20','#315698','#8a66a8','#667581','#b2860e','#775028','#b03d63']
marks=['o','s','^','D','v','P','X','*']
labels=['SMQ','RaBitQ','SAQ 8','SAQ fit','FP16','MRQ (a)','MRQ (b)','MRQ+ (a)']
plt.rcParams.update({'font.size':8.4,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.linewidth':.65,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#6d787f','axes.labelcolor':'#222e33',
    'text.color':'#132831','xtick.color':'#314850','ytick.color':'#314850','legend.frameon':False})
def table(file):
    with (out/file).open() as fp:return list(csv.DictReader(fp))
def draw():
    source=table('MAIN.csv')
    a={(r['dataset'],r['method']):r for r in source}
    ranks=table('CANDIDATE_RETENTION.csv')
    lock=load('LOCK.json')
    def get(d,i):
        k='MRQ'+str(lock['inputs'][d]['mrq'][i-5]) if i in (5,6) else legend[i]
        return a.get((d,k),{})
    def panel(title,sub,ids,cols=2,rows=2):
        fig,ax=plt.subplots(rows,cols,figsize=(7.25,2.25*rows+1.15),squeeze=False)
        fig.text(.035,.962,title,size=12,weight='bold',va='top')
        fig.text(.036,.905 if rows==2 else .875,sub,fontsize=8.1,va='top')
        for r in ax.flat:
            r.grid(axis='y',color='#dbe3e6',lw=.6);r.set_axisbelow(True)
        h=[Line2D([0],[0],color=cm[j],lw=0,marker=marks[j],ms=6,label=labels[j]) for j in ids]
        fig.legend(handles=h,loc='lower center',ncol=min(len(h),5 if len(h)<6 else 4),columnspacing=1.3,handletextpad=.18,bbox_to_anchor=(.5,.002))
        fig.subplots_adjust(left=.102,bottom=(.18 if len(ids)>5 else .145) if rows==2 else .22,
                  top=.79 if rows==2 else .70,right=.979,hspace=.52,wspace=.33)
        return fig,list(ax.flat)
    def savefig(fig,name):
        for ext in ['png','pdf']:fig.savefig(figdir/(name+'.'+ext),dpi=300,
                metadata={'CreationDate':None,'ModDate':None} if ext=='pdf' else None)
        plt.close(fig)
    def dot(axes,keys,ys,ids,logs=True):
        for ax,key,title in zip(axes,keys,ys):
            ax.set_title(title,loc='left',weight='bold',size=9)
            for j,d in enumerate(order):
                for h,i in enumerate(ids):
                    v=get(d,i).get(key)
                    if v:ax.scatter(j+(h-(len(ids)-1)/2)*.12,float(v),c=cm[i],marker=marks[i],s=25)
            ax.set_xticks(range(4),['DEEP','DBpedia','Cohere','GIST'])
            ax.set_xlim(-.48,3.48)
            if logs:ax.set_yscale('log')
            ax.tick_params(axis='x',labelsize=8)
    fig,ax=panel('Inner product error at the nominal 8-bit setting','Full-code estimates  /  100k random pairs and all exact neighbors  /  FP16 shown for context',[0,1,2,4],2,1)
    dot(ax,['random','near100'],['Random IP RMSE','Top-100 IP RMSE'],[0,1,2,4])
    savefig(fig,'01_ip')
    fig,ax=panel('Reconstruction error','NMSE  /  Decoder vectors before score offsets  /  MRQ has no unique full-vector reconstruction',range(5),2,1)
    dot(ax,['nmse','original_nmse'],['Residual energy denominator','Original energy denominator'],range(5))
    savefig(fig,'02_reconstruction')
    fig,ax=panel('Preparing a queryable index','Median seconds  /  5 fresh trials  /  Fitting and calibration included in B2  /  No clustering',range(8))
    dot(ax[:2],['B1','B2'],['V100  ·  B1 encoding','V100  ·  B2 total'],[0,1,4])
    dot(ax[2:],['B1','B2'],['Xeon 24 cores  ·  B1 encoding','Xeon 24 cores  ·  B2 total'],[2,3,5,6,7])
    savefig(fig,'03_build')
    for key,title,sub,y,filename in [('MiB','Storage and neighbor error','Resident arrays in MiB  /  Includes native FP32 rerank arrays for MRQ  /  Log scale','Top-100 IP RMSE','04_storage'),
        ('near100','Neighbor error and ranking','Common pool  /  C = 64  /  Full representation before exact reranking  /  Horizontal scale is logarithmic','Recall@10 (%)','06_ranking')]:
        fig,ax=panel(title,sub,range(8))
        for r,d in zip(ax,order):
            r.set_title(names[d],loc='left',size=9,weight='bold')
            for j in range(8):
                row=get(d,j)
                if not row.get(key):continue
                r.scatter(float(row[key]),float(row['near100']) if key=='MiB' else 100*float(row['recall']),
                    color=cm[j],marker=marks[j],s=34,facecolors='none',alpha=.9)
            r.set_xscale('log')
            if key=='MiB':
                r.set_yscale('log');r.set_xlabel('Resident MiB')
            else:r.set_xlabel('Top-100 IP RMSE')
            r.set_ylabel(y);r.margins(.13,.13)
        savefig(fig,filename)
    # Collapse only genuinely identical series. Do not obscure the full-code ceiling.
    labels.extend(['Full codes¹','SMQ head only','MRQ / MRQ+ (a)'])
    marks.extend(['o','s','P'])
    cm.extend([cm[0],cm[1],cm[5]])
    fig,ax=panel('Survival of routed ground-truth neighbors',
                 'C = 64  /  ¹ SMQ, RaBitQ, SAQ 8, SAQ fit and FP16 coincide. The SMQ head includes local truncation.',
                 [8,9,10,6])
    for r,d in zip(ax,order):
        r.set_title(names[d],loc='left',size=9,weight='bold')
        def series(i,rep='full'):
            return [float(z['conditional'])*100 for z in ranks if z['dataset']==d
                    and z['method']==get(d,i)['method'] and z['representation']==rep]
        assert all(series(i)==series(0) for i in range(1,5))
        assert series(5)==series(7)
        for j,values in [(8,series(0)),(9,series(0,'head')),(10,series(5)),(6,series(6))]:
            r.plot(np.arange(4),values,c=cm[j],marker=marks[j],ms=4.6,mfc='white',
                   lw=1.2,linestyle='--' if j==9 else '-')
        r.set_xticks(range(4),['32','64','128','256']);r.set_xlabel('Retained candidates R')
        r.set_ylabel('Survival (%)');r.yaxis.set_major_locator(MaxNLocator(5))
        r.set_ylim(min(99.6,r.get_ylim()[0]),100+max(.02,(100-r.get_ylim()[0])*.1))
    savefig(fig,'05_retention')
    with (out/'quantizers.tex').open('w') as fp:
        print(r'\begin{tabular}{llrrrrr}',r'\hline',r'Data & Method & MiB & RMSE $\times10^5$ & Recall (\%) & B1 (s) & B2 (s) \\',r'\hline',sep='\n',file=fp)
        for d in order:
            for j in range(8):
                r=get(d,j)
                if not r.get('near100'):continue
                tag=(f"MRQ+ {lock['inputs'][d]['mrq'][0]}" if j==7 else r['method'] if j in (5,6) else labels[j])
                print(f"{names[d]} & {tag} & {float(r['MiB']):.1f} & {1e5*float(r['near100']):.2f} & {100*float(r['recall']):.3f} & {float(r['B1']):.4f} & {float(r['B2']):.4f} "+r'\\',file=fp)
            print(r'\hline',file=fp)
        print(r'\end{tabular}',file=fp)
def generate(rows,rank,missing):
    draw()
    from conclusions import report
    report(rows,rank,missing)
if __name__=='__main__':draw()
