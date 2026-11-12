"""Merge audited SIFT NeMo results with the latest three-method comparison."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogFormatterMathtext

from baseline.incremental_dedup.common import ROOT, metrics, sha_file, write_json
from draw.draw_sift_dedup_presentation import frontier, monotone_curve


def read(path):
    return json.loads(path.read_text())


def table(path, rows):
    with path.open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


def main(output=None):
    root=ROOT/'V100/semantic_dedup_incremental'
    original=root/'20261111_sift_four_methods_v1'
    latest=root/'20261111_semhash_skip_exact_v1'
    reuse=root/'20261111_sift_reuse_degree_v1'
    lowk=root/'20261111_semdedup_lowk_v1'
    out=output or root/'20261112_sift_four_latest_v1'; out.mkdir(parents=True,exist_ok=False)
    data=read(original/'DATA.json'); lock=read(original/'LOCK.json')
    inputs={}
    for run in [original,latest,reuse,lowk]:
        assert read(run/'FINAL_AUDIT.json')['status']=='passed'
        assert read(run/'DATA.json')==data
        other=read(run/'LOCK.json')
        for key in ['tau','batches','warmups','repeats','gpu_uuid','cpus','precision_gate']:
            assert lock[key]==other[key], (run.name,key)
        for name in ['DATA.json','LOCK.json','FINAL_AUDIT.json','QPS_RECALL.png']:
            inputs[str(run/name)]=sha_file(run/name)
    assert sha_file(data['reference_path'])==data['reference_sha256']
    truth=np.load(data['reference_path'])['truth']
    with (latest/'CONFIGURATIONS.csv').open() as f:
        selected=[r for r in csv.DictReader(f) if r['method'] in ['ours','semhash_skip_m4','semdedup_reuse']]
    with (original/'CONFIGURATIONS.csv').open() as f:
        selected += [r for r in csv.DictReader(f) if r['method']=='nemo']
    for path in [latest/'CONFIGURATIONS.csv',original/'CONFIGURATIONS.csv',
                 root/'20261112_sift_presentation_v1/QPS_RECALL.png']:
        inputs[str(path)]=sha_file(path)
    rows=[]; audits=[]; prep_records={}
    for src in selected:
        method=src['method']; batch=int(src['batch']); knob=int(src['knob'])
        if method in ['ours','nemo']: folder=original/method
        elif method=='semhash_skip_m4': folder=latest/method
        else: folder=(lowk if knob<500 else reuse)/f'semdedup_k{knob}'
        result_path=folder/'RESULTS.json'; state=read(result_path)
        assert state['status']=='complete'
        inputs[str(result_path)]=sha_file(result_path)
        c=next(c for c in state['configs'] if c['batch']==batch and c['knob']==knob)
        assert c['status']=='complete' and len(c['trials'])==7
        prep=state['preparation']
        initial=(prep['host_data_load_s']+prep['ray_initialization_s']+prep['history_serialization_s']
                 if method=='nemo' else float(src['initial_observed_s']))
        prep_records[str(folder)]=dict(method=method,index_parameter=knob if method=='semdedup_reuse' else None if method=='nemo' else 4 if method=='semhash_skip_m4' else 2000,
            source=str(result_path),initial_observed_s=initial,preparation=prep)
        for t in c['trials']:
            path=folder/f'b{batch}_k{knob}_r{t["rep"]}.csv'
            with path.open() as f: saved=list(csv.DictReader(f))
            assert [int(r['query_row_id']) for r in saved]==list(range(batch))
            ref=np.array([int(r['reference']) for r in saved],dtype=bool)
            pred=np.array([int(r['delete']) for r in saved],dtype=bool)
            assert np.array_equal(ref,truth[:batch])
            for key,value in metrics(pred,ref).items(): assert value==t[key]
            assert np.isclose(t['qps'],batch/t['seconds'])
            audits.append(dict(method=method,batch=batch,knob=knob,rep=t['rep'],path=str(path),sha256=sha_file(path),**metrics(pred,ref)))
        timed=[t for t in c['trials'] if not t['warmup']]; assert len(timed)==5
        times=[t['seconds'] for t in timed]
        computed=dict(median_s=float(np.median(times)),q1_s=float(np.quantile(times,.25)),q3_s=float(np.quantile(times,.75)),
            qps=batch/float(np.median(times)),recall=float(np.median([t['recall'] for t in timed])),
            recall_min=min(t['recall'] for t in timed),recall_max=max(t['recall'] for t in timed),
            precision_min=min(t['precision'] for t in timed))
        for key,value in computed.items(): assert np.isclose(float(src[key]),value)
        rows.append(dict(method=method,batch=batch,knob=knob,tau=.95,**computed,
            precision_gate_pass=computed['precision_min']>=.999,positive_count=int(truth[:batch].sum()),
            initial_observed_s=initial,source=str(result_path)))
    assert len(rows)==75 and len(audits)==525
    table(out/'CONFIGURATIONS.csv',rows); table(out/'FLAGS_AUDIT.csv',audits)
    write_json(out/'SOURCES_AND_PREPARATION.json',list(prep_records.values()))
    table(out/'CUMULATIVE_COST.csv',[dict(method=r['method'],batch=r['batch'],knob=r['knob'],batches=n,
        initial_observed_s=r['initial_observed_s'],total_s=r['initial_observed_s']+n*r['median_s']) for r in rows for n in [1,10,100,1000]])
    methods=['ours','semhash_skip_m4','semdedup_reuse','nemo']
    labels=dict(zip(methods,['Ours','semhash','semdedup','NeMo']))
    colors=dict(zip(methods,['#0072B2','#009E73','#CC79A7','#D55E00']))
    targets=[]
    for b in [100,1000,10000]:
        for target in [.9,.95,.99]:
            for method in methods:
                options=[r for r in rows if r['method']==method and r['batch']==b and r['precision_gate_pass'] and r['recall_min']>=target]
                best=max(options,key=lambda r:r['qps']) if options else None
                targets.append(dict(method=method,batch=b,target=target,status='reached' if best else 'not_reached',
                    knob=best['knob'] if best else None,qps=best['qps'] if best else None,
                    recall_min=best['recall_min'] if best else None,precision_min=best['precision_min'] if best else None))
    table(out/'TARGETS.csv',targets)
    selections=[]; interpolation=[]
    for presentation in [True,False]:
        fig,axes=plt.subplots(1,3,figsize=(17,5.8))
        for ax,b in zip(axes,[100,1000,10000]):
            for method in methods:
                points=sorted([r for r in rows if r['method']==method and r['batch']==b],key=lambda r:r['recall'])
                assert all(r['precision_gate_pass'] for r in points)
                chosen=frontier(points) if presentation and method=='semdedup_reuse' else points
                x=np.array([r['recall'] for r in chosen]); y=np.array([r['qps'] for r in chosen])
                smooth=presentation and method=='semdedup_reuse'
                if smooth:
                    xx,yy=monotone_curve(x,np.log10(y)); ax.plot(xx,yy,color=colors[method],label=labels[method])
                    interpolation.extend(dict(batch=b,recall=float(rx),visual_qps=float(ry),measured=False) for rx,ry in zip(xx,yy))
                ax.errorbar(x,y,xerr=[x-[r['recall_min'] for r in chosen],np.array([r['recall_max'] for r in chosen])-x],
                    yerr=[y-[b/r['q3_s'] for r in chosen],np.array([b/r['q1_s'] for r in chosen])-y],
                    color=colors[method],marker='o',markersize=4,capsize=2,linestyle='none' if smooth else '-',
                    label=None if smooth else labels[method])
                if presentation:
                    selections.extend(dict(method=method,batch=b,knob=r['knob'],recall=r['recall'],qps=r['qps'],
                        plotted=r in chosen,reason='measured frontier' if smooth and r in chosen else 'dominated; see all-points figure' if r not in chosen else 'original measured point') for r in points)
            ax.set_title(f'SIFT | S=1M | Q={b:,} | tau=0.95')
            ax.set_xlabel('Query-level duplicate recall'); ax.set_ylabel('QPS'); ax.set_xlim(0,1.025)
            ax.set_yscale('log'); ax.yaxis.set_major_locator(LogLocator(base=10)); ax.yaxis.set_major_formatter(LogFormatterMathtext())
            ax.grid(alpha=.18)
        handles,names=axes[0].get_legend_handles_labels()
        fig.legend(handles,names,loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(.5,.94))
        fig.suptitle('SIFT fixed-history deduplication | four methods')
        fig.text(.5,.09,'semhash: skip exact, M=4, CPU. semdedup: cached S. NeMo: re-cluster S+Q for each batch (included in time).',ha='center',fontsize=9)
        fig.text(.5,.055,'Markers: measurements; error bars: time IQR / recall range. '+('SemDeDup: smoothed measured Pareto frontier; no extrapolation.' if presentation else 'All 75 measured configurations retained.'),ha='center',fontsize=9)
        fig.text(.5,.02,'Host FP32 Q to host flags; initial preparation separate; precision >=99.9%. Historical runs; no new timing.',ha='center',fontsize=9)
        fig.tight_layout(rect=[0,.13,1,.84]);fig.savefig(out/('QPS_RECALL.png' if presentation else 'QPS_RECALL_ALL_POINTS.png'),dpi=180);plt.close(fig)
    table(out/'POINT_SELECTION.csv',selections);table(out/'SEMDEDUP_INTERPOLATION.csv',interpolation)
    for path,digest in inputs.items(): assert sha_file(path)==digest
    write_json(out/'AUDIT.json',dict(status='passed',configurations=75,trials_rechecked=525,
        methods=dict(ours=21,semhash_skip_m4=15,semdedup_reuse=24,nemo=15),
        identical_data_and_protocol_verified=True,source_sha256=inputs,plotter_sha256=sha_file(Path(__file__)),
        no_new_measurements=True,all_source_files_unchanged=True,no_extrapolation=True,
        presentation='Only SemDeDup uses measured Pareto frontier plus visual interpolation; all markers measured',
        plots={p.name:sha_file(p) for p in out.glob('*.png')}))
    lines=['# SIFT 四方法最新汇总','',
        '仅汇总历史实测，无新增速度测试。S1M、Q100/1000/10000、tau=.95；统一FP32输入、同一精确参考，Q内重复保留；主存Q到主存完整标记，2预热+5正式，初始准备单列。源DATA逐字相同，GPU方法同V100，CPU0–7。',
        '', '- Ours：21配置。', '- semhash：skip record exact，M=4，CPU，15配置；保留用户已选展示设置，不混入M8/16。',
        '- semdedup：cached S，K8000至64共8档，24配置；更低K历史显存预检跳过，无测量点。',
        '- NeMo：15配置，K500/1000/2000/4000/8000；Q–Q删除影响已屏蔽，S保留，每批S+Q重聚类、排序及簇内比较全部计时。没有替换为复用历史索引版本。',
        '', '已重读525次调用的逐条删除标记，核对完整参考及TP/FP/FN/TN，重新计算中位时间/IQR/召回范围，75配置精确率均为1.0。NeMo以11月四方法新口径结果为源，未混用10月旧批内去重协议。',
        '', 'QPS_RECALL.png沿用三方法展示风格：SemDeDup取实测Pareto前沿并作log-QPS保形插值，Q10K自实际recall .852142起；原始实测标记不变，无补点/外推。NeMo加入全部实测点。QPS_RECALL_ALL_POINTS.png保留全部75个配置；筛选详情见POINT_SELECTION.csv。',
        '', 'CONFIGURATIONS.csv原始汇总，TARGETS.csv在90/95/99%召回目标下取所有正式重复均达标且精确率满足99.9%的最快实测点。CUMULATIVE_COST.csv给初始+多批成本（重复同类批次的算术估计），SOURCES_AND_PREPARATION.json记录各来源及初始化细项。NeMo初始项为Ray启动+历史序列化+主存加载，其每批重聚类费用继续包含在每批耗时。',
        '', '各方法来自不同历史轮次；速度差没有同轮配对显著性检验。NeMo与cached S方法的工程执行流程不同，CPU SemHash与GPU方法的设备不同，比较时需连同这些设置披露。',
        '', '## Q=10000：各方法最快实测配置（同时列出实际质量）','',
        '|方法|参数|每批秒数|QPS|重复召回率|删除精确率|','|---|---:|---:|---:|---:|---:|']
    for method in methods:
        r=max([r for r in rows if r['method']==method and r['batch']==10000],key=lambda r:r['qps'])
        lines.append(f"|{labels[method]}|{r['knob']}|{r['median_s']:.6f}|{r['qps']:.2f}|{r['recall']:.2%}|{r['precision_min']:.2%}|")
    lines += ['', '上表各方法质量不同，仅用于同时展示速度与实际召回；同质量目标比较请使用TARGETS.csv。']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    print(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path)
    main(parser.parse_args().output)
