import json
import math
from .common import *

def label(r):return ' + '.join(f'{d}D/{"FP16" if b==16 else str(b)+"b"}' for d,b in zip(r['dims'],r['bits']) if d)

def main():
    protocol=load_protocol();rows=[];inputs={}
    for ds in DATASETS:
        complete=json.loads((OUT/ds/'COMPLETE.json').read_text());assert complete['status']=='pass'
        selected=select(ds,protocol['selection_policy']);rr=[]
        for cfg in selected:
            folder=OUT/ds/'selected'/cfg['config_id'];rep=json.loads((folder/'REPRESENTATION.json').read_text())
            assert rep['resident_bytes']==cfg['resident_bytes'] and rep['parent_codes_scales_projections_verified']
            for path in sorted(folder.glob('beta*_R*_K*.json')):
                r=json.loads(path.read_text());assert r['config_id']==cfg['config_id']
                assert r['resident_bytes']==cfg['resident_bytes'] and r['route_sha256']==complete['route_sha256']
                assert r['gt_denominator']==r['n_queries']*10
                assert math.isclose(r['delta_recall_pp'],(r['full_fp16_gt_hits']-r['final_gt_hits'])*100/r['gt_denominator'],abs_tol=1e-12)
                assert math.isclose(r['stage1_loss_pp']+r['stage2_net_loss_pp'],r['delta_recall_pp'],abs_tol=1e-12)
                expected=r['mem_ratio_vs_rabitq']<=1 and r['neighbor_rmse_ratio_vs_rabitq']<1 and r['delta_recall_pp']<=.20
                assert r['passing']==expected;rr.append(r)
        expected={(cfg['config_id'],on,r,k) for cfg in selected for on in (False,True) for r,k in budgets(ds,protocol['adapt_local_k'])}
        assert {(r['config_id'],r['beta_head_enabled'],r['R'],r['local_k']) for r in rr}==expected
        assert len(rr)==len(expected)==complete['recall_points'];rows+=rr
        inputs[ds]=json.loads((OUT/ds/'INPUTS.json').read_text())
    assert len(rows)==60
    assert sum(r['historical_stage1_candidates_verified'] for r in rows)==2
    write_csv(OUT/'RECALL_RESULTS.csv',rows)
    passing=[r for r in rows if r['passing']];write_csv(OUT/'PASSING_CONFIGS.csv',passing,fields=list(rows[0]))
    effects=[]
    for off in rows:
        if off['beta_head_enabled']:continue
        on=next(r for r in rows if r['dataset']==off['dataset'] and r['config_id']==off['config_id'] and r['R']==off['R'] and r['local_k']==off['local_k'] and r['beta_head_enabled'])
        assert off['resident_bytes']==on['resident_bytes'] and off['neighbor_rmse']==on['neighbor_rmse']
        effects.append(dict(dataset=off['dataset'],config_id=off['config_id'],R=off['R'],local_k=off['local_k'],
            off_stage1_coverage=off['stage1_recall10_in_R'],on_stage1_coverage=on['stage1_recall10_in_R'],
            stage1_gain_pp=(on['stage1_gt_hits']-off['stage1_gt_hits'])*100/off['gt_denominator'],
            final_gain_pp=(on['final_gt_hits']-off['final_gt_hits'])*100/off['gt_denominator'],
            off_loss_pp=off['delta_recall_pp'],on_loss_pp=on['delta_recall_pp']))
    write_csv(OUT/'BETA_HEAD_EFFECTS.csv',effects)
    recommendations=[];best={}
    for ds in DATASETS:
        rr=[r for r in rows if r['dataset']==ds];passed=[r for r in rr if r['passing']]
        if passed:
            chosen=min(passed,key=lambda r:(r['R'],r['local_k'],r['delta_recall_pp'],r['resident_bytes'],r['config_id'],r['beta_head_enabled']))
            recommendations.append(chosen)
        else:chosen=min(rr,key=lambda r:(r['delta_recall_pp'],r['R'],r['local_k'],r['config_id']))
        best[ds]=chosen
    write_csv(OUT/'P1_CANDIDATES.csv',recommendations,fields=list(rows[0]))
    lines=['# P0.6b：离线 Stage 1 粗排召回核查','',
        '完成 8 个已通过量化配置 × 已确认预算/β 开关的 60 个召回点。未重跑 P0.6 的 159 点主网格；未修改生产、cuVS、CUDA 或任何既有实验产物。没有 QPS 或耗时测量。',
        '', '## 三集验收与 P1 数值候选','',
        '| 数据集 | 通过/总点 | 推荐配置（无通过则最低损失） | β_head | top_c/R/local_k | 常驻 MiB | Neighbor/native | Stage 1覆盖 | 最终 Recall@10 | Full FP16 | 损失 pp | Stage 2净损失 pp |',
        '|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for ds in DATASETS:
        r=best[ds];rr=[v for v in rows if v['dataset']==ds]
        lines.append(f'| {ds} | {sum(v["passing"] for v in rr)}/{len(rr)} | {label(r)} | {"on" if r["beta_head_enabled"] else "off"} | {r["top_c"]}/{r["R"]}/{r["local_k"]} | {r["resident_mib"]:.2f} | {r["neighbor_rmse_ratio_vs_rabitq"]:.5f} | {r["stage1_recall10_in_R"]:.6f} | {r["final_recall10"]:.6f} | {r["fp16_baseline_recall10"]:.6f} | {r["delta_recall_pp"]:.3f} | {r["stage2_net_loss_pp"]:.3f} |')
    names=[r['dataset'] for r in recommendations]
    lines += ['', '达到三项离线数值门槛的数据集：'+(', '.join(names) if names else '无')+'。',
        'P1_CANDIDATES.csv 的推荐顺序为：通过点中先最小 R，再最小 local_k，再最小召回损失；这不是最快 QPS 的排序。未核验 CUDA 实现、在线解码开销或速度，不自动启动 P1。',
        '', '## 冻结预算下 β_head 的净收益','',
        '| 数据集 | 配置 | R/local_k | 无 β_head 损失 pp | 有 β_head 损失 pp | Stage 1覆盖增益 pp | 最终 Recall增益 pp |',
        '|---|---|---|---:|---:|---:|---:|']
    for e in effects:
        if (e['R'],e['local_k'])!=RETRIEVAL[e['dataset']][1:]:continue
        r=next(r for r in rows if r['dataset']==e['dataset'] and r['config_id']==e['config_id'])
        lines.append(f'| {e["dataset"]} | {label(r)} | {e["R"]}/{e["local_k"]} | {e["off_loss_pp"]:.3f} | {e["on_loss_pp"]:.3f} | {e["stage1_gain_pp"]:.3f} | {e["final_gain_pp"]:.3f} |')
    lines += ['', '完整 30 组匹配对照见 BETA_HEAD_EFFECTS.csv。负收益完整保留；不将增加维度或候选数的收益归因于 β。',
        '', '## 候选预算比较','', '| 数据集 | R/local_k | 通过/该预算点数 | 最低损失 pp |', '|---|---|---:|---:|']
    for ds in DATASETS:
        for r,k in budgets(ds,protocol['adapt_local_k']):
            rr=[v for v in rows if v['dataset']==ds and v['R']==r and v['local_k']==k]
            lines.append(f'| {ds} | {r}/{k} | {sum(v["passing"] for v in rr)}/{len(rr)} | {min(v["delta_recall_pp"] for v in rr):.3f} |')
    lines += ['', '## 复用、评分与显存口径','',
        '- Cohere/GIST 各选最大 head 的两个最低近邻 RMSE 点，加旧全局最优点；LAION 两个 B 点。候选清单及 60 点网格在 CONFIRMED_PROTOCOL.json / GRID.csv。',
        '- 完整独立 query：LAION 10K、Cohere 10K、GIST 1K。同一 cuVS 原生分区、L2 路由、精确 Top10 GT、原随机 100k 与全 query Top100 近邻对；base/query/GT/centers/labels/pairs/PCA 全部 SHA-256。',
        '- 只恢复选中 8 个配置的码字/scale；逐段与 P0.6 的编码、变换、配对贡献哈希一致。FP16 β_total 的完整近邻 RMSE 重新核验，不能直接把 FP32 β 的误差冒充 FP16 β 误差。',
        '- β_head=<c,r−r̂_head> 根据真实在线模拟解码后的 FP16 head 构造，包含前段解码舍入误差。先 FP64 计算，再存 FP16，在簇内 local_k 筛选之前加入。A 只用其 FP16 head；LAION 两种布局均粗排前 256D。',
        '- Stage 1 为 FP16 查询/头部操作数、FP32 累加；离线 PyTorch 模拟不代表已实现 Tensor Core kernel。Stage 2 在 Top-R 重算完整 FP32 量化内积，加 FP16 β_total；不会携带 β_head 或重复加中心修正。',
        '- 两个 FP16 β 合计 4B/非零向量，逐项字节与 P0.6 FP32 β 常驻总量完全相同。off 对照保留同一索引的两个 β 缓冲区，仅禁用粗排读取；不扣去 2B 人为改变比较预算。',
        '- 常驻计完整 packed codes、段 scale、两 β、变换矩阵、中心及历史索引元数据。离线全库解码 head 与候选扫描缓存是模拟工作区，未冒充未来 GPU 索引的新增常驻张量。',
        '- Full FP16 参考复用 P0.6 结果，逐字核验输入并逐位核验路由 hash 后引用，不重新计时；Cohere/GIST 原最优配置的无 β_head、冻结预算候选 hash 精确复现。',
        '- 相同 head/β 模式只扫描一次最大 local_k，再用严格前缀和 Top-R 合并得到各预算；并列按原始 ID 升序，直接小 local_k 对照测试通过。GIST 零向量按历史规则处理。',
        '- Recall 与损失由整数 GT 命中数计算。总损失=Stage 1损失+Stage 2净损失；β_head on/off 采用相同量化表示与最终估计器。',
        '- Full FP16 是使用 FP16 查询/底库操作数的近似评分参考，不是固定路由下精确 FP32 检索的召回上界。个别点损失为负，表示高于该 FP16 参考，原值保留，不裁剪成 0。',
        '- 候选集合变化后 Stage 2净损失也会变化，不能套用 P0.6 的 0.066–0.078 pp。本轮推荐点分别为 0.150/0.097/0.080 pp；验收始终使用实际端到端损失。',
        '- 使用 TCR，关闭 TF32 与 FP16 降精度归约；空闲 V100 独立进程后台串行，无共享 GPU 召回测量。完整源码与既有产物保护哈希见 AUDIT.json。',
        '- P0.6 的 Stage 1损失占比约 99.0%/95.1%/86.5%；GIST 并非超过 95%。FP16 β 精度差虽小，不称逐位无损。',
        '- 配置来自同一查询集上的探索性筛选，尚无独立泛化测试结论。',
        '', '## 交付','',
        '- RECALL_RESULTS.csv：60 个原始召回点；PASSING_CONFIGS.csv：所有三项门槛通过点。',
        '- P1_CANDIDATES.csv：各数据集推荐的一个离线通过点（若有）。',
        '- BETA_HEAD_EFFECTS.csv：30 组 β 净收益配对。',
        '- AUDIT.json、各集 INPUTS/FP16_REFERENCE/COMPLETE、逐配置库存与原始 SSE、逐点 GT 命中数/候选/结果哈希。',
        '- 本轮按极简核查范围未新增 PNG。P0.6 的历史图与原始数据保持不变。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return dict(status='pass',selected_configurations=8,recall_points=len(rows),passing_points=len(passing),
        passing_datasets=names,recommendations=best,beta_pairs=len(effects),historical_stage1_replays=2,inputs=inputs)

if __name__=='__main__':print(main())
