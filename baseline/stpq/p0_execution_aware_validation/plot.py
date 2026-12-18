import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *
COLORS=['#0072B2','#D55E00','#009E73','#CC79A7','#6A3D9A']
def save(fig,name):
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    fig.savefig(dest/(name+'.png'),dpi=360,bbox_inches='tight');fig.savefig(dest/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'legend.fontsize':7,'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42,'ps.fonttype':42})
    a=read(OUT/'ANALYSIS.json');u=a['uniform'];width=a['width'];protocol=lock()
    fig,axes=plt.subplots(1,3,figsize=(7.2,2.5));labels=['8/8\nB0','8/8/8\nB1','9/7\nB2','10/8/7\nB3']
    native=float(next(r for r in csv.DictReader((ROOT/'V100/stpq/pure_quant_comparison/SUMMARY.csv').open()) if r['dataset']=='LAION' and r['method_key']=='rabitq_individual')['neighbor_rmse_mean'])
    for ax,key,title in zip(axes,['neighbor_IP_RMSE','final_recall','stage1_GT_coverage'],['(a) Neighbor IP RMSE','(b) Recall@10','(c) Candidate coverage@R']):
        vals=[r[key]*(1e4 if key=='neighbor_IP_RMSE' else 1) for r in u];ax.bar(range(4),vals,color=COLORS[:4],width=.65);ax.set_xticks(range(4),labels);ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        for i,v in enumerate(vals):ax.text(i,v,f'{v:.3f}' if key=='neighbor_IP_RMSE' else f'{v:.5f}',ha='center',va='bottom',fontsize=6.3)
        if key=='neighbor_IP_RMSE':ax.set_ylabel('RMSE (x 1e-4)');ax.set_ylim(0,1.35);ax.axhline(native*1e4,color='black',ls='--',lw=.8,label='cuVS individual');ax.legend(loc='lower right')
        elif key=='final_recall':
            ax.set_ylim(.9568,.9607);ax.axhline(protocol['full_fp16']['LAION'],color='gray',ls=':',lw=.8,label='Full FP16')
            ax.axhline(.95814,color='#B2182B',ls='--',lw=.8,label='0.20 pp threshold');ax.legend(loc='upper left',fontsize=6)
        else:ax.set_ylim(.95965,.96002)
    fig.suptitle('LAION: mixed precision vs. uniform quantization (Stage 1 = 256D)',fontsize=9)
    fig.tight_layout();save(fig,'FIG1_UNIFORM_MIXED')
    for experiment in ['PCA','STPQ']:
        fig,axes=plt.subplots(1,3,figsize=(7.2,2.6))
        for ax,ds in zip(axes,DS):
            rr=sorted([r for r in width if r['dataset']==ds and r['experiment']==experiment],key=lambda r:r['stage1_dim']);x=[r['stage1_dim'] for r in rr]
            ax.plot(x,[r['stage1_GT_coverage'] for r in rr],'o-',color=COLORS[0],markersize=3,label='Stage-1 coverage')
            ax.plot(x,[r['final_recall'] for r in rr],'s-',color=COLORS[1],markersize=3,label='Final recall')
            ax.axhline(protocol['full_fp16'][ds],color='gray',ls=':',label='Full FP16 reference');ax.axhline(protocol['full_fp16'][ds]-.002,color='#B2182B',ls='--',label='0.20 pp threshold')
            ax.set(title=ds,xlabel='Stage-1 dimensions');ax.grid(alpha=.2)
        axes[0].set_ylabel('Recall / candidate coverage');handles,labs=axes[0].get_legend_handles_labels();fig.legend(handles,labs,loc='lower center',ncol=4,bbox_to_anchor=(.5,-.05));fig.tight_layout();save(fig,'FIG2_WIDTH_'+experiment)
        fig,axes=plt.subplots(1,2,figsize=(7.2,2.6))
        for i,ds in enumerate(DS):
            rr=sorted([r for r in width if r['dataset']==ds and r['experiment']==experiment],key=lambda r:r['stage1_dim']);dh=sum(FROZEN[ds][0][:FROZEN[ds][2]])
            for ax,key,label in zip(axes,['E1','E2'],['Cumulative spectral energy E1','Squared spectral energy E2']):
                ax.plot([r[key] for r in rr],[r['stage1_GT_coverage'] for r in rr],'o-',color=COLORS[i],markersize=3,label=ds)
                deployed=next(r for r in rr if r['stage1_dim']==dh);ax.scatter([deployed[key]],[deployed['stage1_GT_coverage']],s=70,marker='*',color=COLORS[i],edgecolor='black',linewidth=.4,zorder=4)
                ax.set_xlabel(label+(' (nominal)' if experiment=='STPQ' else ''));ax.set_ylabel('Stage-1 candidate coverage');ax.grid(alpha=.2)
        axes[0].scatter([],[],s=70,marker='*',color='white',edgecolor='black',label='Deployed width')
        axes[0].legend();fig.tight_layout();save(fig,'FIG3_SPECTRAL_'+experiment)
    selections=read(OUT/'constrained_allocator/SELECTION_LOCK.json')['selected']
    fig,axes=plt.subplots(2,3,figsize=(7.2,4.3),sharex='col')
    for col,ds in enumerate(DS):
        rr=[]
        for rule in ['S0','S2','S4','S5']:
            r=next(r for r in selections if r['dataset']==ds and r['rule']==rule and r['scope']==('original' if rule=='S0' else 'A_or_B'));rr.append(r)
        deployed=read(PRIOR/'offline'/ds/'configs'/('_'.join(f'D{d}B{b}' for d,b in zip(FROZEN[ds][0],FROZEN[ds][1]))+f'_S{FROZEN[ds][2]}')/'RESULT.json')
        ratios=[r.get('ratio_vs_uniform8',r.get('distortion_ratio_vs_uniform8')) for r in rr]+[deployed['theoretical_ratio_vs_uniform8']]
        hs=[r['stage1_dim'] for r in rr]+[deployed['stage1_dim']]
        axes[0,col].bar(range(5),ratios,color=COLORS);axes[0,col].set_yscale('log');axes[0,col].set_title(ds)
        axes[1,col].bar(range(5),hs,color=COLORS);axes[1,col].axhline(256,color='black',ls='--',lw=.8);axes[1,col].set_xticks(range(5),['Original','+8 bit','+256D','+Kernel','Deployed'],rotation=35)
        for i,h in enumerate(hs):axes[1,col].text(i,h+5,str(h),ha='center',fontsize=6)
        for ax in axes[:,col]:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0,0].set_ylabel('Theoretical distortion / U8');axes[1,0].set_ylabel('Stage-1 dimensions (proxy)');fig.tight_layout();save(fig,'FIG4_ALLOCATION_CONSTRAINTS')
    for experiment in ['PCA','STPQ']:
        fig,axes=plt.subplots(1,3,figsize=(7.2,2.7))
        for ax,ds in zip(axes,DS):
            rr=sorted([r for r in width if r['dataset']==ds and r['experiment']==experiment],key=lambda r:r['stage1_dim']);bottom=np.zeros(len(rr))
            for color,key,label in zip(COLORS,['route_loss_pp','stage1_pruning_loss_pp','stage2_ranking_loss_pp'],['Routing','Stage-1 pruning','Stage-2 ranking']):
                v=np.array([r[key] for r in rr]);ax.bar(range(len(rr)),v,bottom=bottom,color=color,label=label);bottom+=v
            ax.set_xticks(range(len(rr)),[r['stage1_dim'] for r in rr],rotation=45);ax.set(title=ds,xlabel='Stage-1 dimensions');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        axes[0].set_ylabel('Absolute recall loss (pp)');fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,bbox_to_anchor=(.5,-.07));fig.tight_layout();save(fig,'FIG5_LOSS_'+experiment)
    print('Figures: 8 PDF + 8 PNG')
if __name__=='__main__':main()
