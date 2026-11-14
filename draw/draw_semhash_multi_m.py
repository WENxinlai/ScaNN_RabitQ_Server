"""Combine measured SemHash M sweeps by Pareto or best-per-recall selection.

No benchmark, interpolation, or edits to historical outputs are performed.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogFormatterMathtext

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'V100/semantic_dedup_incremental'
NUMBERS=['median_s','q1_s','q3_s','qps','recall','recall_min','recall_max','precision_min','initial_observed_s']
SOURCES={}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def remember(p):SOURCES[str(p)]=sha(p);return p

def read(p):return json.loads(remember(p).read_text())
def csv_read(p):
    with remember(p).open() as f:return list(csv.DictReader(f))

def table(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

def canonical(r,method=None,m=None,source=None):
    return dict(method=method or r['method'],batch=int(r['batch']),knob=int(r['knob']),tau=float(r['tau']),
        M=m,**{k:float(r[k]) if r[k] not in ['', 'None'] else None for k in NUMBERS},
        precision_gate_pass=r['precision_gate_pass'] in [True,'True'],source=source or r.get('source',''))

def frontier(rows):
    eligible=[r for r in rows if r['precision_gate_pass'] and r['recall'] is not None]
    candidates=[r for r in eligible if not any(
        s['recall']>=r['recall'] and s['qps']>=r['qps'] and
        (s['recall']>r['recall'] or s['qps']>r['qps']) for s in eligible)]
    # Exact ties in both axes get a deterministic representative.
    unique={}
    for r in sorted(candidates,key=lambda r:(r['M'],r['knob'])):unique.setdefault((r['recall'],r['qps']),r)
    result=sorted(unique.values(),key=lambda r:r['recall'])
    assert all(a['recall']<b['recall'] and a['qps']>b['qps'] for a,b in zip(result,result[1:]))
    return result


def best_per_recall(rows):
    """Retain every measured recall coordinate, selecting its fastest setting."""
    unique={}
    for r in sorted(rows,key=lambda r:(-r['qps'],r['M'],r['knob'])):
        if r['precision_gate_pass'] and r['recall'] is not None:
            unique.setdefault(r['recall'],r)
    return [unique[x] for x in sorted(unique)]


def plot(out,dataset,tau,rows,chosen,diagnostic=False,selection='frontier'):
    fig,axes=plt.subplots(1,3,figsize=(17,5.6))
    labels={'ours':'Ours','semhash':'semhash','semdedup_reuse':'semdedup','nemo_cached':'NeMo (cached S)'}
    colors=dict(zip(labels,['#0072B2','#009E73','#CC79A7','#D55E00']))
    for ax,b in zip(axes,[100,1000,10000]):
        if diagnostic:
            series=[(f'M={m}',[r for r in rows if r['method']=='semhash' and r['M']==m and r['batch']==b],color)
                    for m,color in zip([4,8,16],['#009E73','#E69F00','#56B4E9'])]
        else:
            series=[(label,chosen[b] if method=='semhash' else
                     sorted([r for r in rows if r['method']==method and r['batch']==b],
                            key=lambda r:r['knob'],reverse=method in ['semdedup_reuse','nemo_cached']),colors[method])
                    for method,label in labels.items()]
        for label,pp,color in series:
            if diagnostic:pp=sorted(pp,key=lambda r:r['knob'])
            for gate in [True,False]:
                p=[r for r in pp if r['precision_gate_pass']==gate and r['recall'] is not None]
                if not p:continue
                x=np.array([r['recall'] for r in p]);y=np.array([r['qps'] for r in p])
                ax.errorbar(x,y,xerr=[x-[r['recall_min'] for r in p],np.array([r['recall_max'] for r in p])-x],
                    yerr=[y-[b/r['q3_s'] for r in p],np.array([b/r['q1_s'] for r in p])-y],
                    marker='o' if gate else 'x',markersize=4,capsize=2,color=color,linestyle='-' if gate else 'none',
                    label=label+('' if gate else ' (precision unmet)'))
        ax.set_title(f'{dataset} | S={"1M" if dataset=="SIFT" else "900K"} | Q={b:,} | tau={tau:g}')
        ax.set_xlabel('Query-level duplicate recall');ax.set_ylabel('QPS');ax.set_xlim(.85,1.005) if diagnostic else ax.set_xlim(0,1.025)
        ax.set_yscale('log');ax.yaxis.set_major_locator(LogLocator(base=10));ax.yaxis.set_major_formatter(LogFormatterMathtext());ax.grid(alpha=.18)
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=4,frameon=False)
    fig.text(.5,.87,'SemHash: all 15 measured settings per batch' if diagnostic else
             ('SemHash: best measured QPS at each distinct recall; M=4/8/16' if selection=='per-recall' else
              'SemHash: measured Pareto frontier across M=4/8/16 and five search budgets'),ha='center',fontsize=11)
    fig.text(.5,.055,'SemHash skip exact, CPU. Different M values use separately built indexes; initial preparation is reported separately.',ha='center',fontsize=9)
    fig.text(.5,.02,'Host Q to host flags; 5 measured trials; time IQR / recall range. Markers are measurements; connecting lines are visual guides.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.10,1,.84]);fig.savefig(out,dpi=180);plt.close(fig)


def main(out,selection='frontier'):
    out.mkdir(parents=True,exist_ok=False);counts=[];all_rows=[];selections=[];audit=[]
    tasks=[('SIFT',.95,'20261113_sift_nemo_cached_v2','20261111_semhash_skip_exact_v1'),
           ('LAION',.85,'20261113_laion_nemo_cached_v1','20261112_laion_image_dual_tau_v1'),
           ('LAION',.90,'20261113_laion_nemo_cached_v1','20261112_laion_image_dual_tau_v1')]
    for dataset,tau,current_name,semhash_name in tasks:
        current=RESULTS/current_name;semhash=RESULTS/semhash_name
        for folder in [current,semhash]:assert read(folder/'FINAL_AUDIT.json')['status']=='passed'
        for p in current.glob('QPS_RECALL*.png'):remember(p)
        for p in semhash.glob('QPS_RECALL*.png'):remember(p)
        data=read(current/'DATA.json');other=read(semhash/'DATA.json')
        for key in ['base_sha256','query_sha256','reference_sha256']:assert data[key]==other[key]
        previous=csv_read(current/'CONFIGURATIONS.csv')
        rows=[canonical(r) for r in previous if float(r['tau'])==tau and r['method']!='semhash_skip_m4']
        source_rows=csv_read(semhash/'CONFIGURATIONS.csv')
        for m in [4,8,16]:
            job=f'semhash_skip_m{m}' if dataset=='SIFT' else f'semhash_m{m}'
            path=semhash/job/'RESULTS.json';state=read(path);assert state['status']=='complete'
            selected=[r for r in source_rows if float(r['tau'])==tau and
                      (r['method']==job if dataset=='SIFT' else r['job']==job)]
            assert len(selected)==15
            for r in selected:
                b=int(r['batch']);ef=int(r['knob'])
                c=next(c for c in state['configs'] if c['tau']==tau and c['batch']==b and c['knob']==ef)
                assert c['status']=='complete' and len(c['trials'])==7
                trials=[t for t in c['trials'] if not t['warmup']];assert len(trials)==5
                times=[t['seconds'] for t in trials]
                for key,val in [('median_s',np.median(times)),('q1_s',np.quantile(times,.25)),('q3_s',np.quantile(times,.75)),('qps',b/np.median(times))]:
                    assert np.isclose(float(r[key]),val) and np.isclose(c[key],val)
                for t in trials:
                    assert np.isclose(t['recall'],t['tp']/(t['tp']+t['fn']))
                    assert t['fp']==0
                for key in ['recall','recall_min','recall_max','precision_min']:assert float(r[key])==c[key]
                assert c['precision_gate_pass'] and r['precision_gate_pass']=='True'
                rr=dict(r,initial_observed_s=r.get('initial_observed_s',r.get('fresh_preparation_s')))
                row=canonical(rr,'semhash',m,str(path));rows.append(row)
                if m==4:
                    old=next(x for x in previous if x['method']=='semhash_skip_m4' and float(x['tau'])==tau and int(x['batch'])==b and int(x['knob'])==ef)
                    for key in NUMBERS:assert float(old[key])==row[key]
                audit.append(dict(dataset=dataset,tau=tau,batch=b,M=m,expansion_search=ef,source=str(path),source_sha256=sha(path),trials=5,statistics_verified=True))
        chosen={}
        for b in [100,1000,10000]:
            points=[r for r in rows if r['method']=='semhash' and r['batch']==b];assert len(points)==15
            chosen[b]=best_per_recall(points) if selection=='per-recall' else frontier(points)
            if selection=='per-recall':
                assert {r['recall'] for r in chosen[b]}=={r['recall'] for r in points}
                assert all(r['qps']==max(s['qps'] for s in points if s['recall']==r['recall']) for r in chosen[b])
            for r in points:
                dominators=[f"M={s['M']},ef={s['knob']}" for s in points if
                    s['recall']>=r['recall'] and s['qps']>=r['qps'] and (s['recall']>r['recall'] or s['qps']>r['qps'])]
                reason=('fastest at this recall' if r in chosen[b] else 'slower or tied at same recall') if selection=='per-recall' else (
                    'frontier' if r in chosen[b] else 'dominated' if dominators else 'identical-coordinate tie')
                selections.append(dict(dataset=dataset,**r,plotted=r in chosen[b],reason=reason,dominated_by=';'.join(dominators)))
            counts.append(dict(dataset=dataset,tau=tau,batch=b,measured_settings=len(points),distinct_recall_values=len({r['recall'] for r in points}),plotted_points=len(chosen[b]),
                               selected_parameters=';'.join(f"M={r['M']},ef={r['knob']}" for r in chosen[b])))
        stem=f'{dataset}_tau{round(tau*100)}'
        plot(out/f'{stem}_QPS_RECALL.png',dataset,tau,rows,chosen,selection=selection)
        plot(out/f'{stem}_SEMHASH_ALL_M.png',dataset,tau,rows,chosen,diagnostic=True)
        all_rows.extend(dict(dataset=dataset,**r) for r in rows)
    table(out/'CONFIGURATIONS.csv',all_rows);table(out/'SEMHASH_POINT_SELECTION.csv',selections);table(out/'POINT_COUNTS.csv',counts);table(out/'STATISTICS_AUDIT.csv',audit)
    assert len(selections)==135 and len(audit)==135
    assert all(sha(Path(p))==h for p,h in SOURCES.items())
    (out/'AUDIT.json').write_text(json.dumps(dict(status='passed',source_sha256=SOURCES,semhash_configurations=135,
        formal_trial_statistics_verified=675,prior_full_flags_audits_reused=True,source_files_unchanged=True,
        synthetic_points=0,new_benchmarks=0,selection=selection,
        selection_rule='max measured QPS independently at every distinct measured recall; no cross-recall filtering' if selection=='per-recall' else
            'non-dominated median QPS vs median query recall, precision>=.999; deterministic tie break M then search budget'),indent=2)+'\n')
    (out/'README.md').write_text('# SemHash多M合并曲线\n\n'
        '将已有skip exact CPU M=4/8/16×expansion_search=64/128/256/512/1024合并。每批15个真实配置，三个数据/阈值图共135个SemHash配置。无新性能评测，原图和原始文件哈希保持不变。\n\n'
        '主图SemHash仅连接精确率满足99.9%的实测Pareto前沿：存在另一配置召回和QPS均不低且至少一项更高，则省略被支配点；两坐标完全相同按M、预算升序选一个。QPS按5次正式中位耗时计算，误差条为时间IQR/召回范围。线段仅为读图引导，无新增采样点、无外推。Ours/SemDeDup/NeMo维持上一版全部实测点及连线顺序。\n\n'
        'SEMHASH_ALL_M图分M保留全部15点供诊断；CONFIGURATIONS保存四方法全部配置，POINT_SELECTION保存前沿选择与支配者，POINT_COUNTS给实际点数。不同M需要不同已建索引；该曲线是多个配置的性能前沿，不能解读为在同一索引上免费切换M，也不能直接推断组合在线服务吞吐。每项初始准备单次成本保存在CSV及原始RESULTS中。\n\n'
        '前沿仅按观测中位数筛选，未进行速度差的显著性检验；其余方法目前展示全部点，因此主图用于观察配置权衡，严格前沿对比需统一对四方法筛选。\n\n'
        '如需增加真实采样，可在已有预算间加测192/384/768等。小批次正例数量限制可取recall刻度，更多参数未必增加不同横坐标。保持tau和共同参考不变；新性能网格需确认后执行。\n')
    if selection=='per-recall':
        (out/'README.md').write_text('# SemHash按每个实测recall合并\n\n'
            '依据用户更正：同一个recall只保留中位QPS最高的真实配置，不同recall位置全部保留，不做跨recall的Pareto筛选。相同recall和QPS完全并列时按M、搜索预算升序选一个。\n\n'
            '合并skip exact CPU M4/8/16，各5档搜索预算，每批15个原始配置；所有点满足精确率99.9%门槛。主图只用原始实测坐标，按recall升序连接，无补点、无外推。选后曲线允许随recall上升而局部QPS上升。连线只帮助读图，不代表新增测试结果。\n\n'
            '不同M各自构建索引，初始准备成本单列；其他三方法的坐标、误差条和顺序沿用原图。原前沿版及历史图保留，本轮无新性能评测。\n\n'
            'CONFIGURATIONS.csv保留全部402配置，SEMHASH_POINT_SELECTION.csv保留135个SemHash配置及是否显示，POINT_COUNTS.csv记录九组点数，STATISTICS_AUDIT.csv复核675次正式测量统计。SEMHASH_ALL_M图分M显示全部配置。dominated_by仅为审计诊断，不参与本版筛选。\n')
    print(json.dumps(counts,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--selection',choices=['frontier','per-recall'],default='frontier')
    args=parser.parse_args();main(args.output.resolve(),args.selection)
