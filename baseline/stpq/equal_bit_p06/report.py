import csv
import json
import math
import numpy as np
from .common import *

def pareto(rows):
    kept=[];best=float('inf')
    for r in sorted(rows,key=lambda r:(r['resident_bytes'],r['neighbor_rmse'],r['config_id'])):
        if r['neighbor_rmse']<best:kept.append(r);best=r['neighbor_rmse']
    for r in kept:
        assert not any(v['resident_bytes']<=r['resident_bytes'] and v['neighbor_rmse']<=r['neighbor_rmse'] and
                       (v['resident_bytes']<r['resident_bytes'] or v['neighbor_rmse']<r['neighbor_rmse']) for v in rows)
    return kept

def label(r):return ' + '.join(f'{d}D {"FP16" if b==16 else str(b)+"-bit"}' for d,b in zip(r['dims'],r['bits']) if d)

def main():
    rows=[];recall=[];selections={};inputs={};completed={}
    for ds in DATASETS:
        dest=OUT/ds;complete=json.loads((dest/'COMPLETE.json').read_text());assert complete['status']=='pass'
        completed[ds]=complete;selections[ds]=json.loads((dest/'SELECTIONS.json').read_text())
        inputs[ds]=json.loads((dest/'INPUTS.json').read_text())
        records=sorted((dest/'configs').glob('*/RESULT.json'));assert len(records)==complete['total_records']
        accepted,_=grid(ds);assert complete['grid_configurations']==len(accepted)
        for path in records:
            r=json.loads(path.read_text());assert r['orthogonality_max_error']<1e-5
            inv=list(csv.DictReader((path.parent/'INVENTORY.csv').open()))
            assert sum(int(v['bytes']) for v in inv)==r['resident_bytes']
            blocks=list(csv.DictReader((path.parent/'ERROR_BLOCKS.csv').open()))
            for kind in ('random','neighbor'):
                bb=[b for b in blocks if b['pair_kind']==kind];count=sum(int(b['count']) for b in bb)
                assert count==(100000 if kind=='random' or ds=='GIST' else 1000000)
                rmse=math.sqrt(sum(float(b['squared_error_sum']) for b in bb)/count)
                assert math.isclose(rmse,r[kind+'_rmse'],rel_tol=1e-12)
            assert r['passing']==(r['mem_ratio_vs_rabitq']<=1 and r['neighbor_rmse_ratio_vs_rabitq']<1)
            rows.append(r)
        for path in sorted((dest/'recall').glob('*.json')):recall.append(json.loads(path.read_text()))
    assert len(recall)==sum(v['recall_checks'] for v in completed.values())
    rmap={r['config_id']+'_'+r['dataset']:r for r in recall}
    for r in rows:
        query=rmap.get(r['config_id']+'_'+r['dataset'])
        if query:r.update({k:v for k,v in query.items() if k not in r})
    grid_rows=[r for r in rows if r['phase']=='grid'];passed=[r for r in grid_rows if r['passing']]
    write_csv(OUT/'RESULTS.csv',rows)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    write_csv(OUT/'PASSING_CONFIGS.csv',passed,fields=fields)
    write_csv(OUT/'RECALL.csv',recall,fields=None if recall else ['dataset','config_id','eligible'])
    ablation=[r for r in rows if r['phase'].startswith('ablation_')];write_csv(OUT/'ABLATION.csv',ablation)
    half=[r for r in rows if r['phase']=='beta16'];write_csv(OUT/'BETA16.csv',half)
    front=[]
    for ds in DATASETS:front+=pareto([r for r in grid_rows if r['dataset']==ds])
    write_csv(OUT/'PARETO.csv',front)
    lines=['# P0.6：固定 cuVS 分区、等常驻显存离线量化验证','',
        f'完成 {len(grid_rows)} 个预算内主网格配置、{len(rows)-len(grid_rows)} 个消融/β精度记录，以及 {len(recall)} 个冻结预算召回核查。无 QPS/耗时基准，无生产或 CUDA 修改。',
        '', '## 核心验收：显存与近邻误差','',
        '| 数据集 | 通过/主网格 | 最优配置 | MiB | 显存/native | Random RMSE | Neighbor RMSE | Neighbor/native |',
        '|---|---:|---|---:|---:|---:|---:|---:|']
    best={}
    for ds in DATASETS:
        rr=[r for r in grid_rows if r['dataset']==ds];good=[r for r in rr if r['passing']]
        r=min(good or rr,key=lambda r:(r['neighbor_rmse'],r['resident_bytes'],r['config_id']));best[ds]=r
        lines.append(f'| {ds} | {len(good)}/{len(rr)} | {r["line"]}: {label(r)} | {r["resident_mib"]:.2f} | {r["mem_ratio_vs_rabitq"]:.4f} | {r["random_rmse"]:.7g} | {r["neighbor_rmse"]:.7g} | {r["neighbor_rmse_ratio_vs_rabitq"]:.4f} |')
    allpass=all(any(r['passing'] for r in grid_rows if r['dataset']==ds) for ds in DATASETS)
    lines += ['', '**三集均找到量化核心门槛通过点。**' if allpass else '**未在三集全部找到量化核心门槛通过点。**',
        '核心门槛只含完整常驻存储和近邻内积 RMSE；下表的召回核查独立决定本轮 P1 参考线是否通过。',
        '', '## 各线最优结果','', '| 数据集 | 方法线 | 通过数 | 最优配置 ID | MiB | Neighbor RMSE |', '|---|---|---:|---|---:|---:|']
    for ds in DATASETS:
        for line in (['A','B'] if ds=='LAION' else ['A']):
            rr=[r for r in grid_rows if r['dataset']==ds and r['line']==line];good=[r for r in rr if r['passing']]
            r=min(good or rr,key=lambda r:(r['neighbor_rmse'],r['resident_bytes']))
            lines.append(f'| {ds} | {line} | {len(good)} | `{r["config_id"]}` | {r["resident_mib"]:.2f} | {r["neighbor_rmse"]:.7g} |')
    lines += ['', '## 附带召回与 P1 判断','',
        '| 数据集/线 | top_c / R / local_k | Stage 1 GT覆盖 | 最终 Recall@10 | Full FP16 Recall | 损失 pp | P1 数值参考线 |',
        '|---|---|---:|---:|---:|---:|---|']
    for ds in DATASETS:
        for line,cfg in selections[ds]['recall_selected'].items():
            if cfg is None:
                lines.append(f'| {ds}/{line} | — | — | — | — | — | 无核心通过点，未测 |');continue
            r=rmap[cfg['config_id']+'_'+ds]
            lines.append(f'| {ds}/{line} | {r["top_c"]}/{r["R"]}/{r["local_k"]} | {r["stage1_recall10_in_R"]:.6f} | {r["final_recall10"]:.6f} | {r["fp16_baseline_recall10"]:.6f} | {r["delta_recall_pp"]:.3f} | {"通过" if r["p1_candidate"] else "未通过"} |')
    ready=[r['dataset']+'/'+r['line'] for r in recall if r['p1_candidate']]
    lines += ['', ('具备本轮 P1 数值条件：'+', '.join(ready)+'。') if ready else '在本轮已核查的各集最优配置中，没有配置同时具备核心通过与召回损失 ≤0.20 pp 的 P1 数值条件；未核查其他通过点的召回。',
        'P1 数值通过不等于 CUDA 速度或实现可用性已验证。本轮没有启动 P1。A 保留 FP16 前段布局；B 需要额外的 9/10-bit 前段解码适配。',
        'Stage 1 保留 FP16 查询/前段与 FP32 累加，不使用 β。Stage 2 在 Top-R 上以本轮完整 FP32 LS+β 公式重算（含前段），不沿用旧 int8-tail kernel 的半精度解码或粗排分数。这是明确的离线算法评估，不是现有 CUDA 逐位复现。',
        '', '## β 与段内旋转消融','',
        '每集采用最低近邻误差的核心通过配置；若无通过点才使用明确标记的失败诊断点。三组维数、位宽和 LS 规则固定，仅改变 β/旋转。',
        '', '| 数据集 | 对照 | MiB | Random RMSE | Neighbor RMSE | 相对前一组误差改善 % |',
        '|---|---|---:|---:|---:|---:|']
    ablation_notes=[]
    for ds in DATASETS:
        previous=None
        for phase,name in [('ablation_none','无 β / 无旋转'),('ablation_beta','仅 β'),('ablation_beta_rot','β + 旋转')]:
            r=next(r for r in ablation if r['dataset']==ds and r['phase']==phase)
            improvement='—' if previous is None else f'{(1-r["neighbor_rmse"]/previous)*100:.2f}'
            lines.append(f'| {ds} | {name} | {r["resident_mib"]:.2f} | {r["random_rmse"]:.7g} | {r["neighbor_rmse"]:.7g} | {improvement} |')
            previous=r['neighbor_rmse']
        target=selections[ds]['best_core']
        ablation_notes.append(f'{ds} 消融基点：`{target["config_id"]}`；核心通过：{selections[ds]["core_target_passed"]}。')
        reproduced=next(r for r in ablation if r['dataset']==ds and r['phase']=='ablation_beta_rot')
        assert reproduced['neighbor_rmse']==target['neighbor_rmse'] and reproduced['beta_sha256']==target['beta_sha256']
    lines += [''] + [note+'\n' for note in ablation_notes]
    lines += ['', '## FP16 β 精度核对','',
        '| 数据集 | FP32 β MiB | FP16 β MiB | FP32 β Neighbor RMSE | FP16 β Neighbor RMSE | FP16 β 仍通过核心门槛 |',
        '|---|---:|---:|---:|---:|---|']
    for r in half:
        old=selections[r['dataset']]['best_core']
        lines.append(f'| {r["dataset"]} | {old["resident_mib"]:.2f} | {r["resident_mib"]:.2f} | {old["neighbor_rmse"]:.7g} | {r["neighbor_rmse"]:.7g} | {r["passing"]} |')
    lines += ['', '## 估计器、数据与公平性','',
        '- α=<x,w>/||w||² 是普通最小二乘重建缩放，不是 P0.5 的 ||x||²/<x,w>，也不能单凭公式称为统计无偏。41 档 ρ=0.55…1.00，以 FP64 余弦充分统计量选码，实际存一个 FP32 α。无 CAQ。',
        '- β=<c,r>−<c,r̂> 包括 FP16 前段舍入和所有量化段。用完整存储表示计算建库端 FP64 点积后，存 FP32 β。理想算术下，评分为 <q,c>+<q−c,r̂>+<c,r>，误差为 <q−c,r̂−r>；这不等于把 r̂ 替换为精确 r。',
        '- 段内 seed100 Gaussian QR 旋转合并为 P′，A 的 FP16 head 保持原 PCA 列。所有 P′ 正交性误差 <1e−5；9/10-bit 等非字节位宽采用真实紧凑位流，每行 ceil(d*b/8) 字节。',
        '- 输入、分区、base-only PCA、随机 100k 与全 query 精确 Top100 配对沿用 P0/P0.5，强制 SHA-256。GIST 十个零向量不编码、估计为 0；旧 GT Top10 与缓存 Top100 前缀集合一致。',
        '- 常驻包括码字、逐段 FP32 scale、逐向量 β、完整 FP32 P′、中心/范数、int32 IDs/offsets、int64 映射/零向量表；不含原始库、工作区或离线误差缓存。段码全库实际编码并核验字节；元数据沿用已审计查询布局。',
        '- 所有主网格候选先按完整精度 native 常驻门槛筛选。示例也不例外；所有排除点及原因字节在 GRID_EXCLUDED.csv。只比较归档 native individual，不使用 polished 或异常 fast。',
        '- 原始真值、查询投影与评分为 FP32；SSE/有符号误差在 FP64 累加。共享相同段的编码/配对贡献不改变样本或估计式；所有唯一段都编码全体非零底库。',
        '- 最优点按本轮 query 集的近邻 RMSE 选择，属探索性配置筛选；没有独立测试集泛化或 QPS 结论。',
        '', '## 图与交付','',
        '- `P06_TRADEOFFS.png`：主网格全局严格 Pareto 非支配实测点，按 A/B 配色；黑星与虚线为 native 门槛。只显示点，不连线、不插值。精确点集见 PARETO.csv。',
        '- `ABLATION_BETA_ROT.png`：三组固定配置消融的 Neighbor RMSE / native；低于 1 达到误差门槛。柱顶两位小数，无平滑。',
        '- RESULTS.csv 含主网格、消融和 β16；PASSING_CONFIGS.csv 只收录核心通过的主网格，已测召回字段附在对应行。',
        '- AUDIT.json、每配置 RESULT/INVENTORY/ERROR_BLOCKS、分段哈希、选择与召回记录、后台日志均保留。全部既有代码与结果保护哈希在运行前后相同。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');dump(OUT/'BEST_CONFIGS.json',best)
    plots(front,ablation)
    return dict(status='pass',grid_records=len(grid_rows),total_records=len(rows),passing_grid_records=len(passed),
        all_datasets_core_pass=allpass,p1_candidates=ready,recall_checks=len(recall),inputs=inputs,completed=completed,
        max_orthogonality_error=max(r['orthogonality_max_error'] for r in rows),pareto_verified=True)

def plots(front,ablation):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(16,5))
    for ds,ax in zip(DATASETS,axes):
        for line,name,color,marker in [('A','FP16 head + layered tail','#0072B2','o'),('B','Quantized head reference','#D55E00','s')]:
            rr=[r for r in front if r['dataset']==ds and r['line']==line]
            ax.scatter([r['resident_mib'] for r in rr],[r['neighbor_rmse'] for r in rr],label=name,color=color,marker=marker,s=40)
        native=archived(ds,'rabitq_individual')
        ax.axvline(native['resident_mib'],color='#333333',ls='--',lw=1);ax.axhline(native['neighbor_rmse'],color='#333333',ls=':',lw=1)
        ax.scatter([native['resident_mib']],[native['neighbor_rmse']],marker='*',s=140,color='#333333',label='cuVS RaBitQ (individual)')
        ax.set(title=ds,xlabel='Resident index storage (MiB)',ylabel='Neighbor IP RMSE',yscale='log');ax.grid(alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3)
    fig.suptitle('Fixed identical cuVS partition: P0.6 strict Pareto points (no interpolation)')
    fig.tight_layout(rect=(0,.12,1,.93));fig.savefig(OUT/'P06_TRADEOFFS.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4.5))
    for ds,ax in zip(DATASETS,axes):
        phases=['ablation_none','ablation_beta','ablation_beta_rot']
        rr=[next(r for r in ablation if r['dataset']==ds and r['phase']==p) for p in phases]
        values=[r['neighbor_rmse_ratio_vs_rabitq'] for r in rr]
        bars=ax.bar(range(3),values,color=['#777777','#E69F00','#0072B2'])
        ax.axhline(1,c='#333333',ls='--',lw=1);ax.bar_label(bars,labels=[f'{v:.2f}' for v in values],padding=3)
        ax.set(xticks=range(3),xticklabels=['No beta\nNo rotation','Beta only','Beta +\nrotation'],title=ds,ylabel='Neighbor RMSE / cuVS')
        ax.set_ylim(0,max(1,max(values))*1.18);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Matched-configuration ablation: center-residual beta and segment rotation')
    fig.tight_layout(rect=(0,0,1,.93));fig.savefig(OUT/'ABLATION_BETA_ROT.png',dpi=180);plt.close(fig)

if __name__=='__main__':print(main())
