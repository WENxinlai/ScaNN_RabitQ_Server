"""Report the completed quantization phase without inventing pending recall results."""
import csv
import json
import math
from .common import *
from .report import pareto,plots,label

def main():
    rows=[];selections={};counts={}
    for ds in DATASETS:
        folder=OUT/ds
        status=folder/('QUANT_COMPLETE.json' if (folder/'QUANT_COMPLETE.json').exists() else 'COMPLETE.json')
        complete=json.loads(status.read_text());assert complete['status']=='pass';counts[ds]=complete
        selections[ds]=json.loads((folder/'SELECTIONS.json').read_text())
        files=list((folder/'configs').glob('*/RESULT.json'));assert len(files)==complete['total_records']
        for path in files:
            r=json.loads(path.read_text());inv=list(csv.DictReader((path.parent/'INVENTORY.csv').open()))
            assert sum(int(v['bytes']) for v in inv)==r['resident_bytes']
            blocks=list(csv.DictReader((path.parent/'ERROR_BLOCKS.csv').open()))
            for kind in ('random','neighbor'):
                bb=[v for v in blocks if v['pair_kind']==kind];n=sum(int(v['count']) for v in bb)
                assert n==(100000 if kind=='random' or ds=='GIST' else 1000000)
                rmse=math.sqrt(sum(float(v['squared_error_sum']) for v in bb)/n)
                assert math.isclose(rmse,r[kind+'_rmse'],rel_tol=1e-12)
            assert r['orthogonality_max_error']<1e-5 and r['passing']==(r['mem_ratio_vs_rabitq']<=1 and r['neighbor_rmse_ratio_vs_rabitq']<1)
            r.setdefault('execution_mode','original_idle_gpu');rows.append(r)
    main_rows=[r for r in rows if r['phase']=='grid'];passing=[r for r in main_rows if r['passing']]
    assert len(main_rows)==159 and len(rows)==171
    write_csv(OUT/'RESULTS.csv',rows);write_csv(OUT/'QUANT_RESULTS.csv',rows)
    fields=list(dict.fromkeys(k for r in rows for k in r));write_csv(OUT/'PASSING_CONFIGS.csv',passing,fields=fields)
    ablation=[r for r in rows if r['phase'].startswith('ablation_')];write_csv(OUT/'ABLATION.csv',ablation)
    write_csv(OUT/'BETA16.csv',[r for r in rows if r['phase']=='beta16'])
    front=[]
    for ds in DATASETS:front+=pareto([r for r in main_rows if r['dataset']==ds])
    write_csv(OUT/'PARETO.csv',front);plots(front,ablation)
    lines=['# P0.6：纯量化阶段结果（剩余召回核查待空闲 GPU）','',
        '**已完成全部 159 个主网格配置与 12 个消融/β16 记录；Cohere、GIST 的召回核查尚未执行，不能据本报告认定 P1 通过。**',
        'LAION 沿用原空闲 GPU6 完成的结果；Cohere/GIST 经用户明确授权，在检查显存余量、限制自身分配并监测余量的共享 V100 上串行计算。没有计时或 QPS/峰值比较。',
        '', '| 数据集 | 核心通过/主网格 | 最优配置 | 常驻 MiB | Random RMSE | Neighbor RMSE | Neighbor/native |',
        '|---|---:|---|---:|---:|---:|---:|']
    best={}
    for ds in DATASETS:
        rr=[r for r in main_rows if r['dataset']==ds];good=[r for r in rr if r['passing']]
        r=min(good or rr,key=lambda r:(r['neighbor_rmse'],r['resident_bytes']));best[ds]=r
        lines.append(f'| {ds} | {len(good)}/{len(rr)} | {r["line"]}: {label(r)} | {r["resident_mib"]:.2f} | {r["random_rmse"]:.7g} | {r["neighbor_rmse"]:.7g} | {r["neighbor_rmse_ratio_vs_rabitq"]:.4f} |')
    lines += ['', '## β 与旋转消融','', '| 数据集 | 配置 | Neighbor RMSE | Neighbor/native | 改善 %（相对前一组） |', '|---|---|---:|---:|---:|']
    for ds in DATASETS:
        previous=None
        for phase,name in [('ablation_none','无 β / 无旋转'),('ablation_beta','仅 β'),('ablation_beta_rot','β + 旋转')]:
            r=next(r for r in ablation if r['dataset']==ds and r['phase']==phase)
            gain='—' if previous is None else f'{(1-r["neighbor_rmse"]/previous)*100:.2f}'
            lines.append(f'| {ds} | {name} | {r["neighbor_rmse"]:.7g} | {r["neighbor_rmse_ratio_vs_rabitq"]:.4f} | {gain} |');previous=r['neighbor_rmse']
        target=selections[ds]['best_core'];r=next(r for r in ablation if r['dataset']==ds and r['phase']=='ablation_beta_rot')
        assert r['neighbor_rmse']==target['neighbor_rmse'] and r['beta_sha256']==target['beta_sha256']
    lines += ['', '## β 存储精度','', '| 数据集 | FP32 β MiB / RMSE | FP16 β MiB / RMSE | FP16 β 核心通过 |', '|---|---|---|---|']
    for ds in DATASETS:
        old=selections[ds]['best_core'];r=next(r for r in rows if r['dataset']==ds and r['phase']=='beta16')
        lines.append(f'| {ds} | {old["resident_mib"]:.2f} / {old["neighbor_rmse"]:.7g} | {r["resident_mib"]:.2f} / {r["neighbor_rmse"]:.7g} | {r["passing"]} |')
    lines += ['', '## 召回状态与适用范围','']
    for ds in DATASETS:
        files=list((OUT/ds/'recall').glob('*.json'))
        if not files:lines.append(f'- {ds}：召回待空闲 GPU，未作 P1 判断。')
        for path in files:
            r=json.loads(path.read_text());lines.append(f'- {ds}/{r["line"]}：Stage 1 覆盖 {r["stage1_recall10_in_R"]:.5f}，最终 Recall {r["final_recall10"]:.5f}，相对 Full FP16 损失 {r["delta_recall_pp"]:.3f} pp；P1 数值参考线通过：{r["p1_candidate"]}。')
    lines += ['', '## 口径与审计','',
        '- 估计器、维度/位宽、41 档截断、FP32 LS scales、β、随机种子、数据/分区/PCA/pair 哈希均未因共享运行而改变。只改变运行调度与显存保护。',
        '- 共享 admission 至少 22 GiB free，PyTorch 分配上限 16 GiB，监测 free 低于 4 GiB 时仅停自己的 worker。OOM 尝试不当作完整测量；配置恢复会核验参数、源/输入哈希和 SSE。',
        '- 常驻显存是必需索引张量字节，不是 GPU 总占用或 NVML 峰值，故不会把其他进程显存计入本方法。共享会影响速度和可用资源，本轮不据此报告性能。',
        '- 所有配置均用全量随机 100k 对、全 query 精确 Top100 近邻对。真值/估计 FP32，SSE FP64。保留随机与近邻 RMSE、平均有符号误差、各自相对 native 倍数。',
        '- α=<x,w>/||w||² 是 LS 重建缩放，不保证统计无偏。β 使用完整存储表示；理想误差为 <q−c,r̂−r>。GIST 零底库向量估计恒为 0。',
        '- Actual packed 2–10-bit codes、每段 FP32 scale、β、完整 P′ 与历史查询元数据全部计费。编码实际字节、正交性与原始 SSE 聚合均已复核；预算使用归档 native 精确值。',
        '- A/B 最优点只按本轮近邻误差选取，核心通过不等于召回达标。当前共享授权不扩展为 QPS 或召回的共享执行。',
        '', '## 文件','',
        '- RESULTS.csv / QUANT_RESULTS.csv：171 条量化记录；PASSING_CONFIGS.csv：主网格核心通过点。',
        '- P06_TRADEOFFS.png：严格 Pareto 非支配实测点，无插值；原始点集 PARETO.csv。',
        '- ABLATION_BETA_ROT.png：匹配配置的 β/旋转消融，柱顶两位小数。',
        '- AUDIT.json：整体任务与共享运行状态；QUANT_AUDIT.json：量化阶段审计。',
        '- 完整协议 PROTOCOL.md；本次授权变更 SHARED_QUANT_PROTOCOL.md。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');dump(OUT/'BEST_CONFIGS.json',best)
    return dict(status='pass',scope='quantization_only',grid_records=len(main_rows),total_records=len(rows),
        passing_grid_records=len(passing),counts=counts,recall_complete=False,pareto_verified=True)
