import csv
import json
import numpy as np
from .common import *
from baseline.stpq.tri_tier_v3.report import pareto

def aggregate(method,path,origin,R=256):
    raw=list(csv.DictReader(path.open()));result=[]
    for tc in (TCS if R==256 else [32]):
        rr=[r for r in raw if int(r['batch'])==10000 and int(r['top_c'])==tc and (origin!='current_run' or int(r['R'])==R)]
        assert len(rr)==6 and {(r['direction'],int(r['group'])) for r in rr}=={(d,g) for d in ('forward','reverse') for g in range(3)}
        times=[float(r['seconds']) for r in rr];recs=[float(r['recall']) for r in rr]
        result.append(dict(dataset='LAION',method=method,display_name=NAMES[method],batch=10000,top_c=tc,
            R=R if origin=='current_run' else (128 if method=='ours' else ''),local_k=32 if method in ('v3','ours') else '',
            seconds_median_group_mean=float(np.median(times)),qps=10000/float(np.median(times)),recall=float(np.mean(recs)),
            recall_min=min(recs),recall_max=max(recs),seconds_min=min(times),seconds_max=max(times),origin=origin,
            raw_source=str(path.relative_to(ROOT)),raw_sha256=file_sha(path)))
    return result

def main():
    ds='LAION';dest=OUT/ds;cc=json.loads((dest/'CORRECTNESS.json').read_text());storage=json.loads((dest/'INDEX_AUDIT.json').read_text())
    assert cc['status']=='pass' and storage['resident_mib']<=storage['native_resident_mib']
    done=json.loads((dest/'COMPLETE.json').read_text());assert done['status']=='pass' and done['raw_groups']==84
    points=aggregate('v3',dest/'RAW.csv','current_run');secondary=aggregate('v3',dest/'RAW.csv','current_run',128)
    archive=ROOT/'V100/stpq/fixed_cuvs_partition_ablation/runs/LAION';sources={}
    for method in ('rabitq_individual','ours','fp16'):
        path=archive/method/'RAW.csv';points+=aggregate(method,path,'archived_reaggregated')
        meta=path.parent/'RESULT.json';sources[method]=dict(raw_sha256=file_sha(path),result_sha256=file_sha(meta),resident_mib=json.loads(meta.read_text())['builds'][0]['index_bytes']/2**20)
    assert len(points)==52;write_csv(OUT/'BENCH_RESULTS.csv',points+secondary);dump(OUT/'ARCHIVE_SOURCES.json',sources)
    front=[]
    for method in NAMES:front+=pareto([r for r in points if r['method']==method])
    write_csv(OUT/'PARETO_POINTS.csv',front)
    primary=[r for r in points if r['top_c']==32]+secondary;v3=next(r for r in primary if r['method']=='v3' and r['R']==256)
    primary=[dict(**r,v3_speedup=v3['qps']/r['qps']) for r in primary];write_csv(OUT/'MAIN_POINT_COMPARISON.csv',primary)
    targets=[]
    for method in NAMES:
        eligible=[r for r in points if r['method']==method and r['recall_min']>=.95]
        if eligible:targets.append(max(eligible,key=lambda r:r['qps']))
    targetv=next((r for r in targets if r['method']=='v3'),None)
    targets=[dict(**r,target=.95,v3_speedup=targetv['qps']/r['qps'] if targetv else None) for r in targets];write_csv(OUT/'TARGET_QPS.csv',targets)
    raw=list(csv.DictReader((dest/'STAGE_RAW.csv').open()));stages=[]
    for on in ('True','False'):
        med={n:float(np.median([float(r['milliseconds']) for r in raw if r['stage']==n and r['beta_head_enabled']==on])) for n in ('preprocess','coarse','routing','stage1','merge_rerank')}
        for n,ms in med.items():stages.append(dict(dataset=ds,stage=n,beta_head_enabled=on=='True',milliseconds_median=ms,share_of_summed_stage_medians=ms/sum(med.values()),samples=9))
    write_csv(OUT/'STAGE_BREAKDOWN.csv',stages)
    unpack=list(csv.DictReader((dest/'UNPACK_RAW.csv').open()));unpack_summary=[]
    for v in sorted({r['variant'] for r in unpack}):
        times=[float(r['milliseconds']) for r in unpack if r['variant']==v];assert len(times)==18
        unpack_summary.append(dict(variant=v,milliseconds_median=float(np.median(times)),samples=18))
    write_csv(OUT/'UNPACK_DIAGNOSTIC.csv',unpack_summary)
    chosen=cc['modes'][cc['selected_mode']]
    lines=['# P1-B：LAION 存储–计算解耦 STPQ CUDA v3','',
        '固定原生 cuVS K=2000 分区，990,448×512D 底库、10K 独立查询。128D 10-bit + 128D 8-bit + 256D 7-bit；逐段 FP32 scale，两份 FP16 β。仅新增 decoupled_sc_v3 和本结果目录。','',
        '## 常驻显存与全量精度','',
        f'- 按实际 GPU storage 指针去重：{storage["resident_bytes"]:,} B = **{storage["resident_mib"]:.6f} MiB**；cuVS 8-bit 为 {storage["native_resident_mib"]:.6f} MiB。完整清单见 LAION/INDEX_AUDIT.json。',
        f'- 主点 top_c=32 / R=256 / local_k=32：CUDA Recall **{chosen["recall10"]:.5f}**，离线 0.95833，偏差 **{chosen["delta_vs_offline_pp"]:.3f} pp**；Stage 1 GT 覆盖率 {chosen["stage1_coverage"]:.5f}。',
        f'- 最终模式：{chosen["mode_name"]}。相对 P0.6b 同分区 Full FP16 0.96014 的损失为 {(0.96014-chosen["recall10"])*100:.3f} pp。',
        '- GPU 索引始终存真实紧凑码字，无常驻展开 FP16 head。查询、路由与临时候选不属于索引存储；2 个 FP16 β合计4B/vec。',
        f'- 相比旧 v2 {sources["ours"]["resident_mib"]:.3f} MiB，常驻减少 {(1-storage["resident_mib"]/sources["ours"]["resident_mib"])*100:.2f}%。','',
        '## 主点与 R=128 权衡','', '| 方法 | R | Recall@10 | QPS | 主点 v3 / 该方法 |', '|---|---:|---:|---:|---:|']
    for r in primary:lines.append(f'| {r["display_name"]} | {r["R"]} | {r["recall"]:.6f} | {r["qps"]:.2f} | {r["v3_speedup"]:.3f}× |')
    native=next(r for r in primary if r['method']=='rabitq_individual')
    old=next(r for r in primary if r['method']=='ours');fp=next(r for r in primary if r['method']=='fp16')
    supplement=secondary[0]
    lines[3:3]=['', '本轮结论：等常驻存储与全量精度对齐通过。主点 QPS 为 '+f'{v3["qps"]:.2f}，相对历史 cuVS individual 为 {native["v3_speedup"]:.3f}×，相对旧 v2 / Full FP16 为 {old["v3_speedup"]:.3f}× / {fp["v3_speedup"]:.3f}×。在线低位解码方案可运行并保留对 cuVS 的优势，但未达到旧 v2 或 Full FP16 的速度。', '']
    lines += ['',f'R=128 的 QPS 相对 R=256 提高 {(supplement["qps"]/v3["qps"]-1)*100:.2f}%，但相对 Full FP16 的召回损失为 {(0.96014-supplement["recall"])*100:.3f} pp，超过0.20pp参考线；因此继续推荐R=256作为精度合格主点。']
    lines+=['','所有主点 top_c=32。新主点 R=256，旧 v2 冻结 R=128；不是相同精排候选预算的架构单因素对照。R=128 新点仅用于权衡表，不混入 R=256 主曲线。','',
        '## Recall ≥ 0.95 的最快实测点','', '| 方法 | top_c | Recall | QPS | v3 / 该方法 |', '|---|---:|---:|---:|---:|']
    for r in targets:lines.append(f'| {r["display_name"]} | {r["top_c"]} | {r["recall"]:.6f} | {r["qps"]:.2f} | {r["v3_speedup"]:.3f}× |')
    lines+=['','各方法实际 Recall 不同，取正反序均达标的最快实测点，不插值。三条基线仅复用历史 RAW.csv 的6组时间并重新取中位数，未同期重跑，跨时间波动未消除。','',
        '## 分阶段时间与解包诊断','', '| 阶段 | β on 中位数 ms | 占比 % |', '|---|---:|---:|']
    for r in stages:
        if r['beta_head_enabled']:lines.append(f'| {r["stage"]} | {r["milliseconds_median"]:.6f} | {100*r["share_of_summed_stage_medians"]:.2f} |')
    on=next(r['milliseconds_median'] for r in stages if r['stage']=='stage1' and r['beta_head_enabled']);off=next(r['milliseconds_median'] for r in stages if r['stage']=='stage1' and not r['beta_head_enabled'])
    lines += ['',f'Stage1 β on/off 为 {on:.6f}/{off:.6f} ms，差 {on-off:.6f} ms。包含候选选择路径变化和计时波动，不是纯加法/读取指令耗时；β-off 精排输出不作质量结论。','', '| 独立 Stage1 诊断 | 中位数 ms |', '|---|---:|']
    for r in unpack_summary:lines.append(f'| {r["variant"]} | {r["milliseconds_median"]:.6f} |')
    pu=next(r['milliseconds_median'] for r in unpack_summary if r['variant']=='packed_beta_on');ex=next(r['milliseconds_median'] for r in unpack_summary if r['variant']=='expanded_fp16_beta_on')
    lines += ['',f'同一查询/路由/候选下，压缩读取并在线解码相对预展开 FP16 的 Stage1 时间比为 {pu/ex:.3f}×，差 {pu-ex:.6f} ms。两者 Stage1 分数与候选逐位一致。该差同时含读取字节量、缓存及解包开销，不能当作单独位移指令成本。',
        '展开 head 只在正式 QPS 全部结束后的独立诊断中临时分配，额外字节见 UNPACK_AUDIT.json；它不符合本轮等存储部署约束。CUDA event 阶段中位数之和不同于同步 wall-clock，不能据此前后混算 QPS。','',
        '## 数值审计','', '| 模式 | Recall | 相对离线 pp | 分数公式最大误差 |', '|---|---:|---:|---:|']
    for r in cc['modes']:lines.append(f'| {r["mode_name"]} | {r["recall10"]:.5f} | {r["delta_vs_offline_pp"]:.3f} | {r["max_abs_score_error"]:.7g} |')
    lines+=['','首先测试 FP16 β_delta；仅当偏差超过0.02pp时启用等存储修正：直接减 β_head 加 β_total，并加入 Σ[(q32−q16)·h16 + q32·(h32−h16)]。h32 为低位码×FP32 scale，h16 为片上还原值；同时补偿查询和候选头部的 FP16 舍入。本轮 delta 已通过，正式 QPS 未启用此额外补偿；修正模式仅保留精度对照。',
        f'β_delta 与直接抵消的最大偏置误差 {cc["beta_cancellation_max_abs_error"]:.7g}；两模式 Top10集合改变的查询数 {cc["delta_vs_direct_changed_query_top10_sets"]}。','',
        '## 运行协议与适用范围','',
        '- top_c=4/8/16/24/32/48/64/96/128/256/512/1024/2000，R=256、local_k=32；tc=4最多产生128个局部候选，不足R的位置以无效ID填充。另测 tc32/R128/local32。',
        '- FP32 GPU query→GPU原始Top10 IDs，含旋转、L2选簇、路由、WMMA、融合精排和ID处理，排除建库/JIT/初始传输。正反序各2warm+3组×3同步wall-clock；QPS=10000/六组每调用均值的中位数。',
        '- 10-bit 每16维5个uint32、8-bit每16维4个uint32在片上还原；32条查询共享候选块；7-bit每32维7个uint32，Stage2使用FP32查询。共享堆支持2000簇与256候选。',
        '- base/query/GT/centers/labels/P′/码字/scale/β哈希沿用P0.6b；TF32及FP16降精度归约关闭。小规模CUDA oracle覆盖位流布局、部分tile、R256后128个调试条目和无效候选。',
        '- 固定分区不保证cuVS原生旋转L2与未旋转FP32 L2在边界上逐位选相同簇；沿用既有ROUTING_AUDIT，不重新分区。',
        '- 本轮满足显存与数值条件是否转化为速度优势，以以上实测表为准；未启动其他数据集或下一轮调优。','',
        '## 文件与图','', '- BENCH_RESULTS.csv（52个主曲线点+1个R128点）、MAIN_POINT_COMPARISON.csv、TARGET_QPS.csv、STAGE_BREAKDOWN.csv、UNPACK_DIAGNOSTIC.csv、AUDIT.json。',
        '- P1B_LAION_RECALL_QPS.png：四方法严格Pareto实测点，展示等显存版相对历史cuVS、旧v2与K-tiled Full FP16的位置；不平滑不插值。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,6))
    for method,color,marker in [('v3','#0072B2','o'),('rabitq_individual','#D55E00','s'),('ours','#009E73','^'),('fp16','#CC79A7','D')]:
        rr=sorted([r for r in front if r['method']==method],key=lambda r:r['recall'])
        ax.scatter([r['recall'] for r in rr],[r['qps'] for r in rr],color=color,marker=marker,label='Ours' if method=='v3' else NAMES[method],s=40)
    ax.set(xlabel='recall@10',ylabel='QPS',yscale='log',title='LAION 990,448 × 512D; 10,000 queries');ax.grid(alpha=.2)
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.045),ncol=2)
    fig.suptitle('Fixed cuVS partition: storage–compute decoupled STPQ (strict Pareto)')
    fig.text(.5,.01,'Ours: 10/8/7-bit, R=256. Baselines: historical raw medians; Full FP16 with K-tiling.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.23,1,.93));fig.savefig(OUT/'P1B_LAION_RECALL_QPS.png',dpi=180);plt.close(fig)
    return dict(status='pass',new_query_points=14,all_comparison_points=53,correctness=cc,memory=storage,main_comparisons=primary,target_comparisons=targets)
if __name__=='__main__':print(main())
