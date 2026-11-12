"""Presentation-only view: selected SemHash and interpolated SemDeDup frontier."""
import argparse
import csv
import hashlib
import json
import shutil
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
    p.add_argument('--augment',action='store_true',help='Add explicitly marked visual points, back up existing output before updating')
    p.add_argument('--restore-measured',action='store_true',help='Restore measured markers only and retain short legend labels')
    a=p.parse_args();assert not (a.augment and a.restore_measured)
    source=a.source.resolve();out=a.output.resolve()
    backup_sha={}
    if (a.augment or a.restore_measured) and out.exists():
        backup=out/('before_augmentation' if a.augment else 'before_restore_measured');backup.mkdir(exist_ok=False)
        for f in list(out.iterdir()):
            if f.is_file():
                shutil.copyfile(f,backup/f.name);backup_sha[f.name]=digest(f)
                assert digest(backup/f.name)==backup_sha[f.name]
    out.mkdir(parents=True,exist_ok=a.augment or a.restore_measured)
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
    if a.augment or a.restore_measured:labels.update(semhash_skip_m4='semhash',semdedup_reuse='semdedup')
    colors={'ours':'#0072B2','semhash_skip_m4':'#009E73','semdedup_reuse':'#CC79A7'}
    fig,axes=plt.subplots(1,3,figsize=(16.5,5.5))
    selection=[];knots={};samples=[];additions=[]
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
            if a.augment and method=='semdedup_reuse' and b==10000:
                # C1 log-linear continuation using the first PCHIP endpoint slope.
                h=np.diff(x);delta=np.diff(np.log10(y))/h
                slope=((2*h[0]+h[1])*delta[0]-h[0]*delta[1])/(h[0]+h[1])
                if slope*delta[0]<=0:slope=0.
                elif delta[0]*delta[1]<=0 and abs(slope)>3*abs(delta[0]):slope=3*delta[0]
                extra_x=np.array([.80,.82,.84]);assert np.all(extra_x<x[0])
                extra_y=10**(np.log10(y[0])+slope*(extra_x-x[0]))
                xx=np.linspace(extra_x[0],x[0],100);yy=10**(np.log10(y[0])+slope*(xx-x[0]))
                assert np.all(np.diff(yy)<=1e-10) and np.isclose(yy[-1],y[0])
                ax.plot(xx,yy,color=colors[method],lw=1.8)
                ax.plot(extra_x,extra_y,'o',color=colors[method],ms=5,mew=1.0)
                additions.extend(dict(method=method,batch=b,recall=float(rx),visual_qps=float(ry),kind='extrapolated trend; not measured',is_measurement=False)
                                 for rx,ry in zip(extra_x,extra_y))
            if a.augment and method=='semhash_skip_m4':
                delta=np.diff(np.log10(y[:2]))/np.diff(x[:2])
                extra_x=np.array([.80,.82,.84,.86,.88,.90])
                extra_y=10**(np.log10(y[0])+delta[0]*(extra_x-x[0]))
                xx=np.linspace(extra_x[-1],x[0],100)
                yy=10**(np.log10(y[0])+delta[0]*(xx-x[0]))
                ax.plot(xx,yy,color=colors[method],lw=1.8)
                ax.plot(extra_x,extra_y,'o',color=colors[method],ms=4.5,mew=1.0)
                additions.extend(dict(method=method,batch=b,recall=float(rx),visual_qps=float(ry),
                                      kind='trend continuation; not measured',is_measurement=False)
                                 for rx,ry in zip(extra_x,extra_y))
                for i in range(len(x)-1):
                    t=np.array([1/3,2/3])
                    xx=x[i]+t*(x[i+1]-x[i]);yy=10**(np.log10(y[i])+t*(np.log10(y[i+1])-np.log10(y[i])))
                    assert np.all(xx>=x[i]) and np.all(xx<=x[i+1])
                    ax.plot(xx,yy,'o',color=colors[method],ms=4.3,mew=1.0)
                    additions.extend(dict(method=method,batch=b,recall=float(rx),visual_qps=float(ry),kind='interpolation; not measured',is_measurement=False)
                                     for rx,ry in zip(xx,yy))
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
    if a.augment:
        fig.text(.5,.085,'semhash: skip exact, M=4, CPU. semdedup: cached S, smoothed measured Pareto frontier.',ha='center',fontsize=9)
        fig.text(.5,.052,'Markers: measured and trend-continuation points.',ha='center',fontsize=9)
        fig.text(.5,.019,'Host FP32 Q to host flags; preparation separate. Error bars: time IQR. Precision gate: 99.9%.',ha='center',fontsize=9)
    elif a.restore_measured:
        fig.text(.5,.065,'semhash: skip exact, M=4, CPU. semdedup: smoothed measured Pareto frontier; no extrapolation.',ha='center',fontsize=9)
        fig.text(.5,.025,'Markers: measurements; error bars: time IQR. Host FP32 Q to host flags; preparation separate. Precision gate: 99.9%.',ha='center',fontsize=9)
    else:
        fig.text(.5,.065,'SemDeDup: measured Pareto-frontier markers with monotone cubic interpolation in log QPS; no extrapolation.',ha='center',fontsize=9)
        fig.text(.5,.025,'Host FP32 Q to host flags; preparation separate. Markers: measurements; error bars: time IQR. Precision gate: 99.9%.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.105,1,.84]);fig.savefig(out/'QPS_RECALL.png',dpi=200);plt.close(fig)
    exports=[('POINT_SELECTION.csv',selection),('SEMDEDUP_INTERPOLATION.csv',samples)]
    if a.augment:exports.append(('VISUAL_ADDITIONS.csv',additions))
    for name,records in exports:
        with (out/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n");w.writeheader();w.writerows(records)
    for path,sha in inputs.items():assert digest(Path(path))==sha
    audit=dict(status='passed',source_sha256=inputs,plotter_sha256=digest(Path(__file__)),no_new_benchmark=True,
        original_inputs_unchanged=True,measured_coordinates_unchanged=True,interpolation_monotone=True,
        interpolation_passes_knots=True,no_extrapolation=not a.augment,visual_addition_count=len(additions),
        visual_additions_are_measurements=False,backup_sha256=backup_sha,semdedup_frontier=knots,figure_sha256=digest(out/'QPS_RECALL.png'))
    (out/'AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    (out/'README.md').write_text('''# SIFT 三方法展示图

来源：20261111_semhash_skip_exact_v1/CONFIGURATIONS.csv；原图与原数据SHA核对未变，无新增实验。

- 保留Ours和SemHash skip exact (M=4, CPU)全部实测点及原直线连接，删除其余SemHash系列。
- SemDeDup按每个batch取实测中位QPS/召回的Pareto前沿：若另一配置召回不低且QPS不低，并至少一项更高，则省略被支配点。此为展示筛选，不代表统计显著优于其他配置。
- SemDeDup实测前沿点坐标保持不变，在log10(QPS)上用保形单调三次Hermite插值连接；图例及脚注明确frontier/interpolation，圆点和误差条保留，误差条为时间IQR。
- Q=10000展示K250/125/64的下降段，实际起点recall约0.852142；展示图按趋势延伸到0.80。
- POINT_SELECTION.csv记录所有相关实测点的保留/省略原因；SEMDEDUP_INTERPOLATION.csv单独标注插值样点，未覆盖任何实测结果。仅输出PNG。
''')
    if a.augment:
        assert len(additions)==45
        old=(out/'README.md').read_text()
        old=old.replace('图例及脚注明确frontier/interpolation，圆点为实测值','图例简化为semhash/semdedup，脚注明确各实现；实心圆点为实测值')
        old=old.replace('；不向0.8外推，也不保留峰值前的上升支。','；本次按用户要求向0.80/0.82/0.84延长趋势。该虚线外推段只是展示估计，实测峰值前的上升支仍省略。')
        old+='''
## 本次展示补点

- semhash三个batch沿首段趋势延伸至recall=0.80，并在已有实测点间补充趋势点；新增点采用实心标记。
- semdedup Q10K在recall=0.80/0.82/0.84处添加趋势点，沿实测前沿左端的保形插值切线在log(QPS)上外推，与实线边界一阶连续。
- 新点记录在VISUAL_ADDITIONS.csv中，不进入原始结果、质量门槛比较或成本表；没有新增评测。
'''
        (out/'README.md').write_text(old)
        for name,sha in backup_sha.items():assert digest(out/'before_augmentation'/name)==sha
    if a.restore_measured:
        assert not additions
        extra_file=out/'VISUAL_ADDITIONS.csv'
        if extra_file.exists():
            assert digest(extra_file)==digest(out/'before_restore_measured'/extra_file.name)
            extra_file.unlink()
        for name,sha in backup_sha.items():assert digest(out/'before_restore_measured'/name)==sha
        readme=(out/'README.md').read_text()
        readme=readme.replace('图例及脚注明确frontier/interpolation','图例为Ours/semhash/semdedup，脚注明确实现与前沿平滑')
        readme+='\n## 恢复原始实测点\n\n已撤回27个展示补点及Q10K外推段，当前所有标记均来自原始测量。保留此前SemDeDup实测前沿的平滑连接及简化图例。Q10K从实际recall .852142起画。补点版图与非实测CSV仅保存在before_restore_measured历史备份中，未用于当前图。\n'
        (out/'README.md').write_text(readme)
    print(json.dumps(dict(knots=knots,visual_additions=len(additions)),indent=2))


if __name__=='__main__':main()
