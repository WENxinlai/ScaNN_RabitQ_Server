"""Plot the approved two-stage GANNS re-evaluation without raw faint points."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'V100/anns_ganns_expanded'

def frontier(rows):
    rows=[r for r in rows if r.get('valid',True) and r.get('qps',0)>0]
    out=[]; best=-1
    for r in sorted(rows,key=lambda z:(z['recall_at_10'],z['qps']),reverse=True):
        if r['qps']>best: out.append(r); best=r['qps']
    return list(reversed(out))

def main():
    t2i=json.loads((OUT/'T2I.json').read_text()); laion=json.loads((OUT/'LAION.json').read_text()); high=json.loads((OUT/'LAION_dmin32_Mbuild128.json').read_text())
    fig,axes=plt.subplots(2,2,figsize=(13,9),squeeze=False)
    colors={'GANNS expanded search':'tab:red','GANNS high-quality build':'tab:purple'}
    for i,(name,items) in enumerate([('T2I',[("GANNS expanded search",t2i)]),('LAION',[("GANNS expanded search",laion),("GANNS high-quality build",high)])]):
      for j,batch in enumerate((1000,10000)):
        ax=axes[i,j]; ymax=0
        for label,d in items:
          rows=frontier([r for r in d['measurements'] if r['batch_size']==batch]); xs=[r['recall_at_10'] for r in rows]; ys=[r['qps']/1000 for r in rows]
          ax.plot(xs,ys,'-o',label=label,color=colors[label],markersize=3,linewidth=1.5); ymax=max(ymax,max(ys))
        ax.set(title=f'{name} 1M, batch={batch}',xlabel='recall@10',ylabel='QPS',xlim=(.85,1.0),ylim=(0,ymax*1.1)); ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}k')); ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.suptitle('GANNS two-stage re-evaluation (measured Pareto points)',fontsize=12); fig.tight_layout(); fig.savefig(OUT/'QPS_RECALL_EXPANDED.png',dpi=180); plt.close(fig)
    # Build-time comparison for GANNS configurations only.
    fig,ax=plt.subplots(figsize=(7,4.5)); labels=['T2I\nexpanded search','LAION\nexpanded search','LAION\nhigh-quality build']; vals=[t2i['build_mean_s'],laion['build_mean_s'],high['build_mean_s']]; errs=[t2i['build_sd_s'],laion['build_sd_s'],high['build_sd_s']]; bars=ax.bar(labels,vals,yerr=errs,capsize=4,color=['tab:red','tab:red','tab:purple']); ax.set_ylabel('fresh build time (s)'); ax.set_title('GANNS 1M build time, three repeats'); ax.grid(axis='y',alpha=.25)
    for b,v,e in zip(bars,vals,errs): ax.text(b.get_x()+b.get_width()/2,v+e+max(vals)*.02,f'{v:.2f}s',ha='center')
    fig.tight_layout(); fig.savefig(OUT/'BUILD_TIME_EXPANDED.png',dpi=180); plt.close(fig)
    print(OUT/'QPS_RECALL_EXPANDED.png'); print(OUT/'BUILD_TIME_EXPANDED.png')
if __name__=='__main__': main()
