import csv
import json
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from .common import *

def records(path):return list(csv.DictReader(path.open()))
def main():
    lockpath=OUT/'allocator/SELECTION_LOCK.json';assert file_sha(lockpath)==lockpath.with_suffix('.sha256').read_text().strip()
    lock=json.loads(lockpath.read_text());manual=records(ROOT/'V100/stpq/equal_bit_p06b/P1_CANDIDATES.csv');auto=[];bench=[];rawsources={}
    for ds in DATASETS:
        mr=next(r for r in manual if r['dataset']==ds);vs=records(OUT/'offline'/ds/'RESULTS.csv')
        for sel in [r for r in lock['selections'] if r['dataset']==ds]:
            row=dict(**sel)
            if sel['status']=='selected':
                v=next(r for r in vs if json.loads(r['dims'])==sel['dims'] and json.loads(r['bits'])==sel['bits'])
                row.update(resident_mib=float(v['resident_mib']),neighbor_rmse=float(v['neighbor_rmse']),neighbor_rmse_ratio_vs_rabitq=float(v['neighbor_rmse_ratio_vs_rabitq']),
                    final_recall10=float(v['final_recall10']),stage1_recall10_in_R=float(v['stage1_recall10_in_R']),delta_recall_pp=float(v['delta_recall_pp']),origin=v['origin'],
                    manual_dims=mr['dims'],manual_bits=mr['bits'],manual_resident_mib=float(mr['resident_mib']),manual_neighbor_rmse=float(mr['neighbor_rmse']),manual_recall10=float(mr['final_recall10']),
                    memory_delta_vs_manual_mib=float(v['resident_mib'])-float(mr['resident_mib']),neighbor_rmse_ratio_vs_manual=float(v['neighbor_rmse'])/float(mr['neighbor_rmse']),
                    recall_delta_vs_manual_pp=(float(v['final_recall10'])-float(mr['final_recall10']))*100,passes_quality_reference=float(v['neighbor_rmse_ratio_vs_rabitq'])<1 and float(v['delta_recall_pp'])<=.20)
            auto.append(row)
        path=OUT/'interleaved'/ds/'RAW.csv';raw=records(path);assert len(raw)==18;rawsources[ds]=file_sha(path)
        historical=ROOT/('V100/stpq/p1b_laion_sc_gpu' if ds=='LAION' else 'V100/stpq/p1a_tri_tier_gpu')/'BENCH_RESULTS.csv';old=records(historical)
        inv=json.loads((path.parent/'INDEX_AUDIT.json').read_text());tc,R,lk=BUDGET[ds]
        for method in NAMES:
            rr=[r for r in raw if r['method']==method];assert len(rr)==6
            assert {(int(r['round']),r['direction']) for r in rr}=={(j,d) for j in range(3) for d in ('forward','reverse')}
            med=float(np.median([float(r['seconds']) for r in rr]));qps=int(rr[0]['batch'])/med
            hist=next(v for v in old if v['dataset']==ds and v['method']==method and int(v['top_c'])==tc and (method!='v3' or int(v.get('R') or R)==R))
            hs=float(hist['qps']);rc=[float(r['recall']) for r in rr];hm=inv[method]['index_bytes']/2**20
            if method=='v3':oldmem=json.loads((historical.parent/ds/'INDEX_AUDIT.json').read_text())['resident_mib']
            else:oldmem=json.loads((ROOT/'V100/stpq/fixed_cuvs_partition_ablation/runs'/ds/method/'RESULT.json').read_text())['builds'][0]['index_bytes']/2**20
            bench.append(dict(dataset=ds,method=method,display_name=NAMES[method],batch=int(rr[0]['batch']),top_c=tc,R=R if method=='v3' else '',local_k=lk if method=='v3' else '',
                seconds_median_group_mean=med,qps=qps,recall=float(np.mean(rc)),recall_min=min(rc),recall_max=max(rc),resident_mib=hm,
                historical_qps=hs,qps_change_pct=(qps/hs-1)*100,historical_recall=float(hist['recall']),recall_change_pp=(float(np.mean(rc))-float(hist['recall']))*100,
                historical_resident_mib=oldmem,resident_change_mib=hm-oldmem,raw_source=str(path.relative_to(ROOT)),raw_sha256=file_sha(path),historical_source=str(historical.relative_to(ROOT)),historical_source_sha256=file_sha(historical)))
    for row in bench:
        raw=records(ROOT/row['raw_source']);rr=[r for r in raw if r['method']==row['method']];times=[float(r['seconds']) for r in rr]
        row.update(group_seconds_min=min(times),group_seconds_max=max(times),group_seconds_iqr=float(np.percentile(times,75)-np.percentile(times,25)))
        for direction in ('forward','reverse'):
            row[direction+'_seconds_median']=float(np.median([float(r['seconds']) for r in rr if r['direction']==direction]))
    for row in bench:
        v=next(r for r in bench if r['dataset']==row['dataset'] and r['method']=='v3');row['v3_speedup']=v['qps']/row['qps']
        for direction in ('forward','reverse'):row['v3_speedup_'+direction]=row[direction+'_seconds_median']/v[direction+'_seconds_median']
    write_csv(OUT/'AUTO_ALLOCATOR_RESULTS.csv',auto);write_csv(OUT/'INTERLEAVED_MAIN_BENCH.csv',bench)
    lines=['# P2-A：底库特征值分配器验证与同卡交错主点校验','',
        '分配器默认η=0.70预先固定，0.65/0.75仅作敏感性；选型锁定后才进行查询可见的误差/召回核验，没有根据验证结果重新分配位宽。任务2单独验证既有P1主点，未用自动配置替代。','',
        '## 分配器输入、模型与无查询选型审计','',
        '- 仅输入底库残差PCA降序特征值、底库/非零行数等存储计数、精确cuVS常驻上限、32维对齐和高斯标定常数。PCA来自100000条底库残差、seed100、FP64二阶矩特征分解。未重新训练或读取测试查询。',
        '- D_k = c(b_k) × sum(lambda_i in segment k) × 4^(-b_k)，FP16段理论失真记0；Stage1累计谱能量占比≥η。该指标是重建失真的模型，不等同于近邻内积RMSE，也未建模β补偿、查询方向或计算时间。均匀8bit理论值是同一高斯模型参考，不是cuVS实测误差；固定256D标定也未显式建模段长变化与非高斯分布。',
        '- 三段均为正的32维倍数。先枚举A=(16,8,4)，只接受显存/谱能量合格且理论失真严格低于均匀8bit的解，取失真最小者；否则在显存/谱能量合格的B=(10,8,7)中取失真最小者。并列依次按常驻字节、维度元组排序。',
        '- 存储包含真实打包码、非FP16段每向量1个FP32 scale、两个FP16 β、int32 IDs/offsets、FP32 centers/norms/P′、int64映射与零ID；不含原始底库或离线展开工作区。',
        '- c(b)一次性在8192×256D标准高斯向量（seed100）上标定：41档rho∈[.55,1]、半整数中升码、最大余弦选码、FP32 LS scale。c(b)=归一化平方重建误差×4^b，不使用任何真实数据集或查询调节。',
        '- allocator.py独立进程只允许读取SPECTRA_ONLY.json；文件访问钩子实际阻止query路径访问。SELECTION_LOCK.json及SHA先产生，后续验证启动时再次核对。文件打开审计与标定细节保存在allocator/SELECTION_LOCK.json。',
        '- 无查询数据用于本轮自动选型，但方法族/门槛来自前序科研设计，已有测试集曾用于人工网格探索。本轮不能替代新的独立留出集泛化验证。','',
        '| bits | c(b) |','|---:|---:|']
    for b,c in lock['constants'].items():lines.append(f'| {b} | {c:.8f} |')
    lines+=['','## 默认η=0.70选型与人工推荐点','',
        '| 数据集 | 模式/三段维度 | Stage1维度/能量 | 常驻MiB | Neighbor RMSE | RMSE/native | Recall | 相对FP16损失pp | 求解ms |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in auto:
        if not r['default']:continue
        if r['status']!='selected':lines.append(f'| {r["dataset"]} | 无可行解 | — | — | — | — | — | — | {r["solve_ms"]:.3f} |');continue
        lines.append(f'| {r["dataset"]} | {r["mode"]}: {r["dims"]} | {r["stage1_dim"]}/{r["stage1_energy_fraction"]:.4f} | {r["resident_mib"]:.3f} | {r["neighbor_rmse"]:.8g} | {r["neighbor_rmse_ratio_vs_rabitq"]:.3f} | {r["final_recall10"]:.5f} | {r["delta_recall_pp"]:.3f} | {r["solve_ms"]:.3f} |')
    lines+=['','| 数据集 | 人工推荐维度/bits | 人工MiB | 人工RMSE | 人工Recall | 自动显存差MiB | 自动/人工RMSE | 自动Recall差pp |', '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in auto:
        if r['default'] and r['status']=='selected':lines.append(f'| {r["dataset"]} | {r["manual_dims"]}/{r["manual_bits"]} | {r["manual_resident_mib"]:.3f} | {r["manual_neighbor_rmse"]:.8g} | {r["manual_recall10"]:.5f} | {r["memory_delta_vs_manual_mib"]:.3f} | {r["neighbor_rmse_ratio_vs_manual"]:.3f} | {r["recall_delta_vs_manual_pp"]:.3f} |')
    lines+=['','人工对照为P0.6b P1_CANDIDATES.csv的推荐点（先最小R/local_k，再最低损失），不冒称穷举全空间全局最优。两者在各集同一指定top_c/R/local_k、β_head on、FP16 β_total下比较。新点只各补一次全量离线召回与原pair口径误差；未扩大扫描预算。比较遵守同一显存上限，实际字节数并不完全相等。Full FP16是FP16操作数评分参考，不是FP32精确检索上界；负召回损失按原值保留。','',
        '## η敏感性','', '| 数据集 | η | 模式/维度 | 可行A / 优于8bit的A | 可行B | 理论失真/均匀8bit | 求解ms |','|---|---:|---|---|---:|---:|---:|']
    for r in auto:lines.append(f'| {r["dataset"]} | {r["eta"]:.2f} | {r.get("mode","—")}/{r.get("dims","—")} | {r["feasible_A"]}/{r["A_better_than_uniform8"]} | {r["feasible_B"]} | {r.get("distortion_ratio_vs_uniform8",float("nan")):.4f} | {r["solve_ms"]:.3f} |')
    lines+=['','求解时间只含CPU枚举、显存/谱能量检查及最小值选择，不含PCA、高斯标定、文件I/O、编码或验证；为单次运行，非稳定延迟基准。',
        '本次三集均回退B，且三档η不改变选择；最优点谱能量均超过0.97，η下界没有约束住这些最优点。自动结果的Stage1维度高于已有256D CUDA上限，当前只做离线模拟；不能把以下既有P1主点QPS配到自动配置上。只约束谱能量下界而不惩罚粗排计算量，会偏向更宽的Stage1。模式A被模型排除不等于其近邻RMSE或GPU性能实测更差。','',
        '## 三集主点同卡同日交错实测','',
        '| 数据集 | 方法 | Recall均值[min,max] | 常驻MiB | QPS | Ours/该方法 | 历史QPS | QPS变化% | Recall变化pp |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in bench:lines.append(f'| {r["dataset"]} | {r["display_name"]} | {r["recall"]:.6f} [{r["recall_min"]:.6f},{r["recall_max"]:.6f}] | {r["resident_mib"]:.3f} | {r["qps"]:.2f} | {r["v3_speedup"]:.3f}× | {r["historical_qps"]:.2f} | {r["qps_change_pct"]:+.2f} | {r["recall_change_pp"]:+.3f} |')
    lines+=['','### 组间范围及交错方向审计','', '| 数据集 | 方法 | 六组耗时范围ms | 正序中位ms | 反序中位ms | 正序Ours/该方法 | 反序Ours/该方法 |', '|---|---|---:|---:|---:|---:|---:|']
    for r in bench:lines.append(f'| {r["dataset"]} | {r["display_name"]} | {r["group_seconds_min"]*1000:.3f}–{r["group_seconds_max"]*1000:.3f} | {r["forward_seconds_median"]*1000:.3f} | {r["reverse_seconds_median"]*1000:.3f} | {r["v3_speedup_forward"]:.3f}× | {r["v3_speedup_reverse"]:.3f}× |')
    laion=next(r for r in bench if r['dataset']=='LAION' and r['method']=='rabitq_individual')
    lines+=['',f'LAION cuVS的正/反序组呈明显耗时差异：方向内Ours加速比分别{laion["v3_speedup_forward"]:.3f}×/{laion["v3_speedup_reverse"]:.3f}×，合并六组中位数为{laion["v3_speedup"]:.3f}×。所有组均保留，未删离群点或择优方向。不能将合并比值称为已消除顺序影响的固定加速常数，也不能将历史偏差完全归因于时间漂移；本轮没有定位其机制。']
    lines+=['','同卡交错缩小跨时间漂移影响，不能保证消除所有时钟/温度/缓存波动。三方法同时常驻在同一进程中；显存表为每个索引的必需storage去重值，不是三索引进程峰值。cuVS保留的构建workspace另记INDEX_AUDIT，未混入常驻索引。各方法实际Recall不同，比值不是插值到完全相同Recall。','',
        '- 固定主点：LAION32/256/32、Cohere96/128/32、GIST64/64/16；分别10K/10K/1K完整查询及精确Top10 GT。P1已冻结CUDA与模式不变（LAION/Cohere delta，GIST直接抵消+头部补偿）。',
        '- 每集同一进程保留三个索引，A-B-C-C-B-A重复3轮；每个方法时段2warm+3次同步wall-clock均值，每方法共6组，以中位数组均值计算QPS。每次测量含GPU FP32query到GPU原始Top10IDs全部旋转、路由、扫描、精排和零向量处理；排除构建/JIT/初始传输。',
        '- cuVS 8-bit individual / LUT16沿用隔离原生库与固定分区；FP16沿用K-tiling。native簇成员与固定labels逐位核验，所有输入/分区hash复核。保留原生微小Recall波动，不择优报告。',
        '- 三条历史比较来自P1-A/P1-B当时的raw中位数聚合；显存变化列见CSV，三方法均应与历史实际字节一致。',
        '- 不修改生产文件、既有CUDA/cuVS/结果；TF32和FP16降精度归约关闭。独占GPU监控、源码/保护文件hash及结束状态见AUDIT.json。','',
        '## 结论与交付','']
    for ds in DATASETS:
        a=next(r for r in auto if r['dataset']==ds and r['default']);vv=next(r for r in bench if r['dataset']==ds and r['method']=='v3');native=next(r for r in bench if r['dataset']==ds and r['method']=='rabitq_individual');fp=next(r for r in bench if r['dataset']==ds and r['method']=='fp16')
        lines.append(f'- {ds}：自动选型离线质量参考门槛{"通过" if a.get("passes_quality_reference") else "未通过"}；既有P1主点QPS {vv["qps"]:.2f}，相对同轮cuVS / Full FP16为 {native["v3_speedup"]:.3f}× / {fp["v3_speedup"]:.3f}×。')
    lines+=['','AUTO_ALLOCATOR_RESULTS.csv、INTERLEAVED_MAIN_BENCH.csv、AUDIT.json；allocator/为锁定选型及文件访问记录，offline/为三点验证与原始SSE，interleaved/为54个原始计时组与逐索引库存。本轮未生成PNG；历史图保持不变。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return dict(status='pass',allocator_rows=len(auto),benchmark_rows=len(bench),raw_groups=54,timed_calls=162,allocator_default=[r for r in auto if r['default']],bench=bench,raw_sources=rawsources)
if __name__=='__main__':print(main())
