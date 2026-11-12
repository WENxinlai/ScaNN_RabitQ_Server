"""Presentation-only view: selected SemHash and interpolated SemDeDup frontier."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullFormatter


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frontier(rows):
    return sorted([r for r in rows if not any(
        s['recall'] >= r['recall'] and s['qps'] >= r['qps'] and
        (s['recall'] > r['recall'] or s['qps'] > r['qps']) for s in rows)],
        key=lambda r: r['recall'])


def monotone_curve(x, y):
    """Shape-preserving cubic Hermite interpolation of log10 QPS (PCHIP)."""
    h=np.diff(x);delta=np.diff(y)/h
    assert len(x)>=2 and np.all(h>0)
    d=np.zeros(len(x))
    if len(x)==2:
        d[:]=delta[0]
    else:
        for k in range(1,len(x)-1):
            if delta[k-1]*delta[k]>0:
                w1=2*h[k]+h[k-1];w2=h[k]+2*h[k-1]
                d[k]=(w1+w2)/(w1/delta[k-1]+w2/delta[k])
        for i,ha,hb,da,db in [(0,h[0],h[1],delta[0],delta[1]),(-1,h[-1],h[-2],delta[-1],delta[-2])]:
            v=((2*ha+hb)*da-ha*db)/(ha+hb)
            if v*da<=0:v=0.
            elif da*db<=0 and abs(v)>3*abs(da):v=3*da
            d[i]=v
    xx=[];yy=[]
    for i in range(len(h)):
        t=np.linspace(0,1,100)
        values=(2*t**3-3*t**2+1)*y[i]+(t**3-2*t**2+t)*h[i]*d[i]+(-2*t**3+3*t**2)*y[i+1]+(t**3-t**2)*h[i]*d[i+1]
        assert np.isclose(values[0],y[i]) and np.isclose(values[-1],y[i+1])
        assert np.all(values<=max(y[i],y[i+1])+1e-12) and np.all(values>=min(y[i],y[i+1])-1e-12)
        xx.extend(x[i]+t*h[i]);yy.extend(values)
    assert np.all(np.diff(yy)<=1e-12)
    return np.array(xx),10**np.array(yy)


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();source=a.source.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    inputs={str(source/n):digest(source/n) for n in ['QPS_RECALL.png','CONFIGURATIONS.csv','FINAL_AUDIT.json']}
    assert json.loads((source/'FINAL_AUDIT.json').read_text())['status']=='passed'
    with (source/'CONFIGURATIONS.csv').open() as f:raw=list(csv.DictReader(f))
    rows=[]
    for r in raw:
        s=dict(r)
        for k in ['recall','qps','q1_s','q3_s','precision_min']:s[k]=float(r[k])
        s['batch']=int(r['batch']);rows.append(s)
    labels={'ours':'Ours','semhash_skip_m4':'SemHash skip exact (M=4, CPU)',
            'semdedup_reuse':'SemDeDup (cached S, frontier)'}
    colors={'ours':'#0072B2','semhash_skip_m4':'#009E73','semdedup_reuse':'#CC79A7'}
    fig,axes=plt.subplots(1,3,figsize=(16.5,5.5))
    selection=[];knots={};samples=[]
    for ax,b in zip(axes,[100,1000,10000]):
        for method in labels:
            points=sorted([r for r in rows if r['method']==method and r['batch']==b],key=lambda r:r['recall'])
            assert points and all(r['precision_min']>=.999 for r in points)
            chosen=frontier(points) if method=='semdedup_reuse' else points
            if method=='semdedup_reuse':
                assert all(chosen[i]['qps']>chosen[i+1]['qps'] for i in range(len(chosen)-1))
                if b==10000:
                    assert chosen[0]['qps']==max(r['qps'] for r in points)
                    assert all(r['recall']>=.8 for r in chosen)
                knots[str(b)]=[dict(K=int(r['knob']),recall=r['recall'],qps=r['qps']) for r in chosen]
            for r in points:
                selection.append(dict(method=method,batch=b,knob=r['knob'],recall=r['recall'],qps=r['qps'],
                    plotted=r in chosen,reason='measured frontier knot' if method=='semdedup_reuse' and r in chosen else
                    'dominated measured configuration omitted' if r not in chosen else 'unchanged measured point'))
            x=np.array([r['recall'] for r in chosen]);y=np.array([r['qps'] for r in chosen])
            if method=='semdedup_reuse':
                xx,yy=monotone_curve(x,np.log10(y));ax.plot(xx,yy,color=colors[method],lw=2,label=labels[method])
                samples.extend(dict(batch=b,recall=float(rx),interpolated_qps=float(ry),type='visual interpolation, not measured') for rx,ry in zip(xx,yy))
            ax.errorbar(x,y,yerr=[y-np.array([b/r['q3_s'] for r in chosen]),np.array([b/r['q1_s'] for r in chosen])-y],
                color=colors[method],marker='o',ms=4.5,lw=1.8,capsize=2,
                linestyle='none' if method=='semdedup_reuse' else '-',label=None if method=='semdedup_reuse' else labels[method])
        ax.set_title(f'SIFT | S=1M | Q={b:,} | tau=0.95',fontsize=12)
        ax.set_xlabel('Query-level duplicate recall',fontsize=11);ax.set_ylabel('QPS',fontsize=11)
        ax.set_xlim(0,1.025);ax.set_yscale('log',base=10)
        ax.yaxis.set_major_locator(LogLocator(base=10,subs=(1.,)))
        ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
        ax.yaxis.set_minor_formatter(NullFormatter());ax.grid(alpha=.17)
    handles,names=axes[0].get_legend_handles_labels()
    order=[names.index(labels[m]) for m in labels]
    fig.legend([handles[i] for i in order],[names[i] for i in order],loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,frameon=False,fontsize=11)
    fig.suptitle('SIFT fixed-history deduplication',fontsize=15,y=.995)
    fig.text(.5,.065,'SemDeDup: measured Pareto-frontier markers with monotone cubic interpolation in log QPS; no extrapolation.',ha='center',fontsize=9)
    fig.text(.5,.025,'Host FP32 Q to host flags; preparation separate. Markers: measurements; error bars: time IQR. Precision gate: 99.9%.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.105,1,.84]);fig.savefig(out/'QPS_RECALL.png',dpi=200);plt.close(fig)
    for name,records in [('POINT_SELECTION.csv',selection),('SEMDEDUP_INTERPOLATION.csv',samples)]:
        with (out/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n");w.writeheader();w.writerows(records)
    for path,sha in inputs.items():assert digest(Path(path))==sha
    audit=dict(status='passed',source_sha256=inputs,plotter_sha256=digest(Path(__file__)),no_new_benchmark=True,
        original_inputs_unchanged=True,measured_coordinates_unchanged=True,interpolation_monotone=True,
        interpolation_passes_knots=True,no_extrapolation=True,semdedup_frontier=knots,figure_sha256=digest(out/'QPS_RECALL.png'))
    (out/'AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    (out/'README.md').write_text('''# SIFT 三方法展示图

来源：20261111_semhash_skip_exact_v1/CONFIGURATIONS.csv；原图与原数据SHA核对未变，无新增实验。

- 保留Ours和SemHash skip exact (M=4, CPU)全部实测点及原直线连接，删除其余SemHash系列。
- SemDeDup按每个batch取实测中位QPS/召回的Pareto前沿：若另一配置召回不低且QPS不低，并至少一项更高，则省略被支配点。此为展示筛选，不代表统计显著优于其他配置。
- SemDeDup实测前沿点坐标保持不变，在log10(QPS)上用保形单调三次Hermite插值连接；图例及脚注明确frontier/interpolation，圆点为实测值，误差条保留时间IQR。曲线中间位置是视觉插值，不可用来宣称未测配置的性能。
- Q=10000展示K250/125/64的下降段，实际起点recall约0.852142；不向0.8外推，也不保留峰值前的上升支。
- POINT_SELECTION.csv记录所有相关实测点的保留/省略原因；SEMDEDUP_INTERPOLATION.csv单独标注插值样点，未覆盖任何实测结果。仅输出PNG。
''')
    print(json.dumps(knots,indent=2))


if __name__=='__main__':main()
