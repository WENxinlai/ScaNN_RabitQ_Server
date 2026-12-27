"""All panels and booktabs fragments consume only the exported CSVs."""
from pathlib import Path
import csv,os
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch,Rectangle
from matplotlib.ticker import EngFormatter
out=Path('V100/stpq/final_evidence')/os.environ['EVIDENCE_RUN']
figs=out/'figures';tabs=out/'tables'
for folder in (figs,tabs):folder.mkdir(exist_ok=True)
mpl.rcParams.update({'font.size':8,'axes.titlesize':9,'axes.titleweight':'bold','axes.spines.top':False,
 'axes.spines.right':False,'axes.edgecolor':'#b3bdc7','axes.labelcolor':'#192c40','text.color':'#192c40',
 'pdf.fonttype':42,'pdf.compression':9,'xtick.major.size':2,'ytick.major.size':2,'legend.frameon':False,
 'axes.axisbelow':True,'savefig.bbox':'tight','savefig.pad_inches':.05})
blue,green,red,amber,ink='#275d98','#087865','#b54930','#d68425','#243550'
def csvdata(k):
    with (out/(k+'.csv')).open() as f:return list(csv.DictReader(f))
main=csvdata('MAIN');build=csvdata('BUILD');req=csvdata('REQUESTS_75');cover=csvdata('COVERAGE')
ds=[x['dataset'] for x in build]
names=dict(zip(ds,['DEEP','DBpedia','Cohere','GIST','Image S100','Image S101','Image S102']))
def name(x):return names[x['dataset']]
def tag(x):return name(x)+'  '+x['target']
captions=[]
def save(id,cap,src):
    for ext in ['pdf','png']:plt.savefig(figs/(id+'.'+ext),dpi=325,metadata={'CreationDate':None} if ext=='pdf' else {})
    plt.close()
    captions.append('### '+id+'\n\n'+cap+'\n\nSource files include '+src+'.')
def grid(a,k='x'):a.grid(axis=k,color='#dbe3eb',linewidth=.55)
def tex(id,header,body):
    lines=[r'\begin{tabular}{@{}l'+'r'*(len(header)-1)+'@{}}',r'\toprule']
    for j,r in enumerate([header]+body):
        lines.append(' & '.join(map(str,r))+r' \\')
        if j==0:lines.append(r'\midrule')
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    (tabs/(id+'.tex')).write_text('\n'.join(lines)+'\n')
def ci(a,x,key,j,c):
    v=float(x[key]);lo,hi=[float(x[key.split('_median')[0].replace('_ratio','')+'_'+w]) for w in ['lo','hi']]
    a.plot([lo,hi],[j]*2,lw=1.4,c=c);a.plot(v,j,'o',ms=4,c=c)
    a.text(hi+.035*(a.get_xlim()[1]-a.get_xlim()[0]),j,f'{v:.2f}',va='center',fontsize=7)
def headline():
    f,(a,b)=plt.subplots(1,2,figsize=(7.05,2.06),layout='constrained')
    a.set(xlim=(0,13.6),ylim=(5.6,-.6),xlabel='QPS ratio   /   cuVS individual',yticks=range(6),yticklabels=list(map(tag,main[:6])))
    b.set(xlim=(.6,1.03),ylim=(3.5,-.5),xlabel='Build time ratio   /   cuVS individual',yticks=range(4),yticklabels=list(map(name,build[:4])))
    for ax,title in [(a,'P8.5   ·   Query, seed 100'),(b,'P8.5   ·   Build, seeds 100–104')]:
        ax.set_title(title,loc='left');grid(ax);ax.axvline(1,color=ink,ls=':',lw=1)
    for j,x in enumerate(main[:6]):ci(a,x,'N_ratio',j,green)
    for j,x in enumerate(build[:4]):ci(b,x,'P_N_median',j,blue)
    save('system','P8.5 relative to cuVS IVF-RaBitQ individual at common recall targets. The left panel uses independent query retests after grid selection. The right panel uses the median of five paired build-time ratios. Bars indicate pointwise 95% bootstrap intervals.','MAIN.csv and BUILD.csv')
    tex('system',['Dataset','Target','Recall','QPS','vs. N','vs. pool','MiB'],[[name(x),x['target'],x['P_recall'] or 'reject',*([f"{float(x[k]):.{p}f}" if x[k] else '--' for k,p in [('P_qps',0),('N_ratio',2),('ref_ratio',3)]]),f"{int(x['bytes'])/2**20:.1f}" if x['shape'] else '--'] for x in main])
    tex('build',['Dataset','Pairs','P (s)','N (s)','P/N','IQR','95\\% CI'],[[name(x),x['P_N_pairs'],*[f'{float(x[k]):.3f}' for k in ['P_median','N_median','P_N_median','P_N_iqr']],f"[{float(x['P_N_lo']):.3f}, {float(x['P_N_hi']):.3f}]"] for x in build])
def transfer():
    v=[x for x in cover if x['scope']=='all' and x['group'] in names]
    f,(l,r)=plt.subplots(1,2,figsize=(7,2.55),layout='constrained',gridspec_kw={'width_ratios':[1,1.3]})
    for j,x in enumerate(v):
        k=int(x['ready']);m=int(x['goals']);a=int(x['recall']);p=int(x['joint'])
        for ax,val,y,clr in [(l,k/5,j,blue),(l,(5-k)/5,j,red),(r,a/m,j-.15,blue),(r,p/m,j+.15,green)]:
            if val:ax.barh(y,val,left=k/5 if clr==red else 0,height=.32 if ax==r else .48,color=clr)
        l.text(1.03,j,f"{k} / {5-k}",va='center')
        r.text(1.03,j,f"{a}, {p} / {m}",va='center')
    for ax,h in [(l,'P8.5   ·   Ready / rejected'),(r,'Recall, joint / targets')]:
        ax.set(xlim=(0,1.42),xticks=[0,.5,1],xticklabels=['0','50%','100%'],ylim=(6.6,-.6),yticks=range(7),yticklabels=list(names.values()) if ax==l else ['']*7)
        ax.set_title(h,loc='left');grid(ax)
    for ax,items in [(l,[(blue,'Ready'),(red,'Rejected')]),(r,[(blue,'Recall met'),(green,'Also ≥90% of pool QPS')])]:
        ax.legend(handles=[Patch(color=c,label=n) for c,n in items],loc='upper left',bbox_to_anchor=(0,-.08),ncol=2,fontsize=7)
    save('coverage','P8.5 across five partition seeds. Rejected requests remain in the denominator. Each split has five build attempts and one to three targets per attempt.','COVERAGE.csv')
    f,a=plt.subplots(figsize=(6.6,4.35),layout='constrained')
    for i,x in enumerate(main):
        col=[z for z in req if tag(z)==tag(x)]
        for j,z in enumerate(col):
            q=z['ref_ratio']
            if q:
                val=float(q);c=green if val>=.9 else red;txt=f'{100*val:.1f}'+('*' if z['identical_path']=='True' else '')
            elif z['status']=='REJECT':c='#ede9e4';txt='Reject'
            else:c='#ffda9a';txt='Miss' if z['absolute']=='False' else 'No ref.'
            a.add_patch(Rectangle((j-.49,i-.47),.98,.94,color=c,lw=0))
            a.text(j,i,txt,ha='center',va='center',color='white' if q else ink)
    a.set(xlim=(-.5,4.5),ylim=(14.5,-.5),yticks=range(15),yticklabels=list(map(tag,main)),xticks=range(5),xticklabels=['100  full','101','102','103','104'])
    a.xaxis.tick_top();a.axvline(.5,c=ink,lw=1.3)
    a.set_xlabel('P8.5 QPS / same-partition pool winner (%)     •     * same point     •     red <90%')
    save('transfer','P8.5 retention uses a single fixed index from each same-partition pool, including the primary index. Only seed 100 used the complete grid. An asterisk marks an identical setting. Miss denotes failure on the evaluated points.','REQUESTS_75.csv')
def equal():
    data=csvdata('LAION_CASE')
    f,axs=plt.subplots(1,4,figsize=(7.05,2.08))
    for a,(key,label,scale) in zip(axs,[('nmse','NMSE × 1,000',1e3),('RMSE','IP RMSE × 10⁴',1e4),('max_recall','Max recall@10',1),('min_scans','Rows (k) at .97',.001)]):
        a.set_title(label,fontsize=8);grid(a,'y')
        for j,col in enumerate([blue,amber]):
            for i,v in enumerate(data[j::2]):
                t=i+(j-.5)*.37
                if v[key]:a.bar(t,float(v[key])*scale,width=.34,color=col)
                else:a.text(t,15,'Miss',rotation=90,fontsize=7,ha='center',color=red)
        a.set_xticks(range(3),['100','101','102']);a.set_xlim(-.5,2.5)
        if key=='max_recall':a.set_ylim(.965,.98);a.axhline(.97,c=ink,lw=1,ls='--')
    f.subplots_adjust(left=.065,right=.996,wspace=.48,bottom=.27,top=.8)
    f.legend(handles=[Patch(color=c,label=l) for c,l in [(blue,'P8 F   192/160/160'),(amber,'P8 S   224/64/224')]],ncol=2,loc='lower center',title=None)
    save('equal_bytes','Equal index size on the P8 full-training spherical partitions of LAION Image S100–102. Both indices occupy 646,970,884 bytes. The right panel shows minimum observed mean rows per query at recall@10 of at least 0.97.','LAION_CASE.csv')
    tex('equal_bytes',['Split','P8','NMSE','IP RMSE','Max recall','Rows','QPS'],[[name(x),x['method'][-1],*[f'{float(x[k]):.7f}' for k in ['nmse','RMSE']],x['max_recall'],*[f'{float(x[k]):.0f}' if x[k] else '--' for k in ['min_scans','min_qps']]] for x in data])
def dedup():
    data=csvdata('DEDUP');body=[]
    f,axes=plt.subplots(1,2,figsize=(7.1,2.35))
    for a,window,unit,u in zip(axes,['cold','hot'],['s','ms'],[1,1000]):
        src=[x for x in data if x['window']==window]
        for j,x in enumerate(src):
            for i,c in zip('PN',[green,blue]):
                v,l,h=[float(x[i+'_'+k])*u for k in ['median','q25','q75']]
                pos=j+(.175 if i=='P' else -.175)
                a.barh(pos,v,height=.32,color=c)
                a.errorbar(v,pos,xerr=[[v-l],[h-v]],fmt='none',ecolor=ink,capsize=2,lw=1)
                a.text(h*1.025,pos,f'{v:.2f}',va='center',fontsize=7)
            body.append(['Cohere' if j==0 else 'LAION',window,*[f"{float(x[k])*1000:.2f}" for k in ['P_median','N_median']],f"{float(x['N_over_P']):.2f}",f"[{float(x['ci_lo']):.2f}, {float(x['ci_hi']):.2f}]"])
        a.set_title('Cold start' if window=='cold' else 'Index reuse',loc='left')
        a.set(xlabel=f'Time for 10,000 queries ({unit})',yticks=range(2),yticklabels=['Cohere','LAION'] if a==axes[0] else ['',''],ylim=(1.45,-.45))
        a.set_xlim(0,a.get_xlim()[1]*1.15);grid(a)
    f.legend(handles=[Patch(color=blue,label='cuVS individual'),Patch(color=green,label='SpectraDedup P8.5')],loc='lower center',ncol=2)
    f.subplots_adjust(left=.095,right=.98,top=.87,bottom=.32,wspace=.15)
    save('dedup','Host-to-host cross-set duplicate detection. Bars show five-round medians with interquartile ranges. Both paths verify Top10 candidates against a resident FP32 base. Cohere uses a validation split. Original-order LAION uses retrospective selection.','DEDUP.csv')
    tex('dedup',['Task','Window','P (ms)','N (ms)','N/P','95\\% CI'],body)
def ann(aux):
    src=csvdata('ANN_POINTS')
    colors={'Ours':green,'individual':blue,'flat':ink,'pq16':red,'pq32':amber,'cagra':'#6350af'}
    titles={'Ours':'Ours','individual':'cuVS individual','flat':'IVF-Flat','pq16':'IVF-PQ LUT16','pq32':'IVF-PQ LUT32','cagra':'CAGRA'}
    methods=['flat','pq16','pq32','cagra'] if aux else ['Ours','individual']
    f,axes=plt.subplots(4,2,figsize=(7.05,6.45),layout='constrained')
    for a,d in zip(axes.flat,ds):
        a.set_title(names[d]+('   /   10K' if d=='COHERE' or d.startswith('LAION') else '   /   1K'),loc='left')
        for m in methods:
            subset=[x for x in src if x['dataset']==d and x['method']==m and x['recall'] and x['qps']]
            frontier=[]
            for x in sorted(subset,key=lambda z:(float(z['recall']),float(z['qps'])),reverse=True):
                if x['phase']=='retest':continue
                if not frontier or float(x['qps'])>frontier[-1][1]:frontier.append((float(x['recall']),float(x['qps'])))
            c=colors[m]
            if frontier:a.plot(*zip(*frontier),color=c,lw=1.35,marker='.',ms=3)
            elif m=='Ours':a.text(.06,.1,'P8.5 rejected',color=red,transform=a.transAxes,backgroundcolor='white')
            else:a.text(.07,.1,'Missing '+titles[m],transform=a.transAxes)
            for x in subset:
                if x['phase']=='retest':a.plot(float(x['recall']),float(x['qps']),'D',mec=c,mfc='white',ms=4)
        a.set(xlabel='recall@10',ylabel='QPS',yscale='log')
        a.yaxis.set_major_locator(mpl.ticker.LogLocator(subs=(1,3),numticks=6))
        a.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        a.yaxis.set_major_formatter(EngFormatter(places=0,sep=''))
        grid(a,'both')
    a=axes.flat[-1];a.axis('off')
    handles=[Line2D([],[],color=colors[m],label=titles[m]) for m in methods]
    if not aux:handles.append(Line2D([],[],marker='D',mfc='white',color=ink,ls='none',label='Paired retest'))
    a.legend(handles=handles,loc='center left',title='Historical baselines' if aux else 'P8.5 seed 100 / P8 native')
    save('ann_appendix' if aux else 'ann',
         ('Historical cuVS baselines from P8 and its earlier stage-2 sources. Protocols differ, so these curves are descriptive only.' if aux else 'Seed 100 discovery curves use P8.5 for Ours and P8 for native cuVS. Hollow diamonds denote independent P8.5 retests.')+
         ' Lines connect nondominated observations only. The labels 1K and 10K denote query batch sizes.','ANN_POINTS.csv')
def diagnostic():
    data=csvdata('SEED_DIAG')
    fresh=[x for x in data if x['scope']=='full diagnostic']
    body=[]
    for x in fresh:
        for y in [next(y for y in data if tag(y)==tag(x) and y['seed']=='101'),x]:
            body.append([tag(y),y['scope'].split()[0],*[y[m+'_C']+'/'+y[m+'_R'] for m in ['P','ref']],
                         *[f"{float(y[m+'_qps']):.0f}" for m in ['P','ref']],f"{float(y['ref_ratio']):.3f}" if y['ref_ratio'] else '--'])
    if body:tex('diagnostic',['Case','Grid','P','Ref','P QPS','Ref QPS','Ratio'],body)
if __name__=='__main__':
    headline();transfer();equal();dedup();ann(False);ann(True);diagnostic()
    (out/'CAPTIONS.md').write_text('# Figure captions\n\n'+'\n\n'.join(captions)+'\n')
