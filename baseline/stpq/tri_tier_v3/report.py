import csv
import json
import numpy as np
from .common import *

def aggregate(ds,method,path,origin):
    raw=list(csv.DictReader(path.open()));batch=10000 if ds=='COHERE' else 1000
    result=[]
    for tc in TCS:
        rr=[r for r in raw if int(r['batch'])==batch and int(r['top_c'])==tc]
        assert len(rr)==6 and {(r['direction'],int(r['group'])) for r in rr}=={(d,g) for d in ('forward','reverse') for g in range(3)}
        sec=np.array([float(r['seconds']) for r in rr]);recs=[float(r['recall']) for r in rr]
        result.append(dict(dataset=ds,method=method,display_name=NAMES[method],batch=batch,top_c=tc,
            seconds_median_group_mean=float(np.median(sec)),qps=batch/float(np.median(sec)),recall=float(np.mean(recs)),
            recall_min=min(recs),recall_max=max(recs),seconds_min=float(sec.min()),seconds_max=float(sec.max()),
            origin=origin,raw_source=str(path.relative_to(ROOT)),raw_sha256=file_sha(path)))
    return result

def pareto(rows):
    return [r for r in rows if not any(v['recall']>=r['recall'] and v['qps']>=r['qps'] and (v['recall']>r['recall'] or v['qps']>r['qps']) for v in rows)]

def main():
    points=[];stage=[];correctness={};storage={};source={};completes={}
    archive=ROOT/'V100/stpq/fixed_cuvs_partition_ablation'
    for ds in DATASETS:
        completes[ds]=json.loads((OUT/ds/'COMPLETE.json').read_text());assert completes[ds]['status']=='pass'
        correctness[ds]=json.loads((OUT/ds/'CORRECTNESS.json').read_text());assert correctness[ds]['status']=='pass'
        storage[ds]=json.loads((OUT/ds/'INDEX_AUDIT.json').read_text())
        assert storage[ds]['resident_mib']<=storage[ds]['native_resident_mib']
        points+=aggregate(ds,'v3',OUT/ds/'RAW.csv','current_run')
        for method in ('rabitq_individual','ours','fp16'):
            path=archive/'runs'/ds/method/'RAW.csv';points+=aggregate(ds,method,path,'archived_reaggregated')
            result=json.loads((path.parent/'RESULT.json').read_text())
            source[f'{ds}/{method}']=dict(raw_sha256=file_sha(path),result_sha256=file_sha(path.parent/'RESULT.json'),
                resident_mib=result['builds'][0]['index_bytes']/2**20)
        raw=list(csv.DictReader((OUT/ds/'STAGE_RAW.csv').open()))
        for on in ('True','False'):
            med={n:float(np.median([float(r['milliseconds']) for r in raw if r['beta_head_enabled']==on and r['stage']==n])) for n in ('preprocess','coarse','routing','stage1','merge_rerank')}
            for n,ms in med.items():
                stage.append(dict(dataset=ds,stage=n,beta_head_enabled=on=='True',milliseconds_median=ms,
                    share_of_summed_stage_medians=ms/sum(med.values()),measure='CUDA events, separate diagnostics',samples=9,
                    off_mode_interpretation='Only Stage1 delta is compared; off rerank output is not a quality measurement'))
    assert len(points)==104
    write_csv(OUT/'BENCH_RESULTS.csv',points);write_csv(OUT/'STAGE_BREAKDOWN.csv',stage);dump(OUT/'ARCHIVE_SOURCES.json',source)
    front=[]
    for ds in DATASETS:
        for method in NAMES:front+=pareto([r for r in points if r['dataset']==ds and r['method']==method])
    write_csv(OUT/'PARETO_POINTS.csv',front)
    lines=['# P1-A：等显存三段式 STPQ CUDA v3','',
        'COHERE 1M×768D / 10K queries；GIST 1M×960D / 1K queries。固定原生 cuVS K=2000 分区与 P0.6b 入选表示。代码仅在 tri_tier_v3，新测量仅在本目录；生产、旧 CUDA/cuVS 与历史结果不修改。',
        '', '## 实际常驻显存与精度门槛','',
        '| 数据集 | v3 MiB | cuVS 8-bit MiB | P0.6b Recall | v3 Recall | 偏差 pp | 最终内核模式 |',
        '|---|---:|---:|---:|---:|---:|---|']
    for ds in DATASETS:
        cc=correctness[ds];r=cc['modes'][cc['selected_mode']]
        lines.append(f'| {ds} | {storage[ds]["resident_mib"]:.3f} | {storage[ds]["native_resident_mib"]:.3f} | {r["offline_recall10"]:.6f} | {r["recall10"]:.6f} | {r["delta_vs_offline_pp"]:.3f} | {r["mode_name"]} |')
    lines+=['', '常驻按 GPU 张量实际 storage 指针去重计字节，完整计入码字、scale、两 FP16 β、中心、P′、IDs/offsets/零向量映射。输入查询、临时路由/候选与审计工作区不计入索引。',
        '', '## 主预算点的完整查询比较','',
        '| 数据集 | 方法 | top_c | Recall@10 | QPS | v3 / 该方法 | 数据来源 |', '|---|---|---:|---:|---:|---:|---|']
    primary=[]
    for ds in DATASETS:
        tc=CONFIG[ds][3];rr=[r for r in points if r['dataset']==ds and r['top_c']==tc];ours=next(r for r in rr if r['method']=='v3')
        for row in rr:
            ratio=ours['qps']/row['qps'];primary.append(dict(**row,v3_speedup=ratio))
            lines.append(f'| {ds} | {row["display_name"]} | {tc} | {row["recall"]:.6f} | {row["qps"]:.2f} | {ratio:.3f}× | {row["origin"]} |')
    lines+=['']
    for ds in DATASETS:
        old=source[f'{ds}/ours']['resident_mib'];new=storage[ds]['resident_mib']
        lines.append(f'{ds} 旧 STPQ v2 常驻 {old:.3f} MiB，v3 为 {new:.3f} MiB，减少 {(1-new/old)*100:.2f}%。')
    write_csv(OUT/'MAIN_POINT_COMPARISON.csv',primary)
    targets=[]
    lines+=['', '## 固定 Recall 门槛的最快实测点','', '| 数据集 | 门槛 | 方法 | top_c | 实际 Recall | QPS | v3 / 该方法 |', '|---|---:|---|---:|---:|---:|---:|']
    for ds in DATASETS:
        target=.95 if ds=='COHERE' else .90;chosen={}
        for method in NAMES:
            rr=[r for r in points if r['dataset']==ds and r['method']==method and r['recall_min']>=target]
            chosen[method]=max(rr,key=lambda r:r['qps']) if rr else None
        for method,row in chosen.items():
            if row is None:continue
            ratio=chosen['v3']['qps']/row['qps'] if chosen['v3'] else None
            targets.append(dict(**row,target=target,v3_speedup=ratio))
            lines.append(f'| {ds} | {target:.2f} | {row["display_name"]} | {row["top_c"]} | {row["recall"]:.6f} | {row["qps"]:.2f} | {ratio:.3f}× |')
    write_csv(OUT/'TARGET_QPS.csv',targets)
    lines+=['', '以上比率为相同主预算或相同 Recall 门槛下的实测点比较，各方法实际 Recall 不完全相等；无插值。旧三条曲线是历史运行的原始 6 组时间重新取中位数，不是本次同机交错重跑；跨时间运行波动未消除。',
        '', '## 分阶段耗时（主点，独立 CUDA events）','', '| 数据集 | 阶段 | 中位数 ms | 阶段占比 % |', '|---|---|---:|---:|']
    for r in stage:
        if r['beta_head_enabled']:lines.append(f'| {r["dataset"]} | {r["stage"]} | {r["milliseconds_median"]:.6f} | {r["share_of_summed_stage_medians"]*100:.2f} |')
    for ds in DATASETS:
        on=next(r for r in stage if r['dataset']==ds and r['stage']=='stage1' and r['beta_head_enabled'])
        off=next(r for r in stage if r['dataset']==ds and r['stage']=='stage1' and not r['beta_head_enabled'])
        delta=on['milliseconds_median']-off['milliseconds_median']
        total=sum(r['milliseconds_median'] for r in stage if r['dataset']==ds and r['beta_head_enabled'])
        lines.append(f'\n{ds} Stage1 β on/off：{on["milliseconds_median"]:.6f}/{off["milliseconds_median"]:.6f} ms，差 {delta:.6f} ms；差值占 β-on 分阶段中位数之和 {delta/total*100:.2f}%。')
    lines+=['', '阶段占比以各阶段中位数之和归一化；它不同于完整 wall-clock QPS。merge_rerank 包含三段精排、最终选择及统一零向量/ID处理。β off 仅用于 Stage1 时间差诊断，其候选选择会变化，因此差值含选择路径和计时波动，不是纯 β load/add 指令成本；off 精排输出不作质量结论。',
        '', '## β 抵消和头部精度审计','', '| 数据集 | 模式 | Recall | 相对离线 pp | FP32公式最大分数误差 |', '|---|---|---:|---:|---:|']
    for ds in DATASETS:
        for r in correctness[ds]['modes']:lines.append(f'| {ds} | {r["mode_name"]} | {r["recall10"]:.6f} | {r["delta_vs_offline_pp"]:.3f} | {r["max_abs_score_error"]:.7g} |')
    for ds in DATASETS:
        c=correctness[ds];lines.append(f'\n{ds} FP16 β_delta 相比直接抵消的最大偏置误差 {c["beta_cancellation_max_abs_error"]:.7g}，Top10集合变化 query 数 {c["delta_vs_direct_changed_query_top10_sets"]}。')
    lines+=['', '先测试用户指定 delta 公式；只有其偏差超过0.02 pp时，才启用已批准的 FP32头部查询补偿与两个 FP16 β直接抵消。补偿为 Σ(q_FP32−q_FP16)·head_FP16；所有方案保持两份 FP16 β的4B/vec存储。最终计时模式见表及 CORRECTNESS.json。',
        '', '## 计时、核查与 P1-B','',
        '- 13档 top_c=4/8/16/24/32/48/64/96/128/256/512/1024/2000，R/local_k为128/32和64/16。tc2000在v3同一共享堆内处理（约32KiB动态共享内存），无静默换口径。',
        '- GPU FP32 query→GPU原始Top10 IDs；含旋转、L2选簇、路由、WMMA、精排与输出/零向量处理。排除建库、JIT、I/O和初始传输。正反序各2warm+3组×3次同步wall-clock，取6组每调用均值的中位数。全部原始组保留。',
        '- 两集分区、输入、PCA/旋转、码字、scale、beta与P0.6b来源逐项SHA-256；actual storage字节与历史库存完全对齐。归档baseline保持不变，没有使用polished。',
        '- v3采用已核验的原坐标L2路由；cuVS归档基线保留原生旋转FP32 L2路由，历史边界差异见 fixed_cuvs_partition_ablation/ROUTING_AUDIT.csv。固定分区不意味着逐位相同的候选簇集合。',
        '- FP32尾查询配合满256/16级半整数解码，禁用TF32和FP16降精度归约。小规模CUDA oracle测试、4-bit低高半字节、部分32-query tile、tc2000堆与无效候选检查通过。',
        '- P1-B判断基于本轮两集显存/精度通过，以及目标门槛下是否快于历史cuVS；尚不能外推LAION的解码成本或速度。']
    go=all(any(r['dataset']==ds and r['method']=='rabitq_individual' and r['v3_speedup']>1 for r in targets) for ds in DATASETS)
    lines.append('\n'+('建议进入 P1-B 的实现与验证阶段；不自动启动下一轮。' if go else '暂不建议直接进入 P1-B 性能推广；先定位当前瓶颈。'))
    lines+=['', '## 文件','', '- BENCH_RESULTS.csv、STAGE_BREAKDOWN.csv、MAIN_POINT_COMPARISON.csv、TARGET_QPS.csv、AUDIT.json。',
        '- P1A_RECALL_QPS.png：四方法严格 Pareto 实测点，不平滑、不插值；PARETO_POINTS.csv 保留绘图来源。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,5.6))
    styles={'v3':('#0072B2','o'),'rabitq_individual':('#D55E00','s'),'ours':('#009E73','^'),'fp16':('#CC79A7','D')}
    for ds,ax in zip(DATASETS,axes):
        for method,(color,marker) in styles.items():
            rr=sorted([r for r in front if r['dataset']==ds and r['method']==method],key=lambda r:r['recall'])
            ax.scatter([r['recall'] for r in rr],[r['qps'] for r in rr],color=color,marker=marker,label=NAMES[method],s=35)
        ax.set(xlabel='recall@10',ylabel='QPS',title=f'{ds}: queries={10000 if ds=="COHERE" else 1000:,}',yscale='log');ax.grid(alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.045),ncol=2)
    fig.suptitle('Fixed cuVS partition: equal-storage STPQ v3 (strict Pareto points)')
    fig.text(.5,.01,'Baselines: archived raw groups reaggregated by median; Full FP16 uses K-tiling.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.23,1,.93));fig.savefig(OUT/'P1A_RECALL_QPS.png',dpi=180);plt.close(fig)
    return dict(status='pass',new_query_points=26,all_comparison_points=len(points),stage_rows=len(stage),correctness=correctness,
        memory=storage,p1b_recommended=go,main_comparisons=primary,target_comparisons=targets,archive_sources=source)

if __name__=='__main__':print(main())
