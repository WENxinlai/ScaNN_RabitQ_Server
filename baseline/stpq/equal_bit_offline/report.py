"""Aggregate complete raw results and draw only measured offline points."""
import json
import math
import numpy as np
from .common import *

def main():
    rows=[];reproductions={};inputs={};complete={}
    for ds in DATASETS:
        folder=OUT/ds
        complete[ds]=json.loads((folder/'COMPLETE.json').read_text())
        files=sorted((folder/'configs').glob('*/RESULT.json'))
        assert len(files)==complete[ds]['configurations']
        for path in files:
            result=json.loads(path.read_text());common=result['common']
            assert common['orthogonality_max_error']<1e-5
            inventory=list(csv.DictReader((path.parent/'INVENTORY.csv').open()))
            assert sum(int(r['bytes']) for r in inventory)==common['resident_bytes']
            blocks=list(csv.DictReader((path.parent/'ERROR_BLOCKS.csv').open()))
            for kind in ('random','neighbor'):
                part=[b for b in blocks if b['pair_kind']==kind]
                rmse=math.sqrt(sum(float(b['squared_error_sum']) for b in part)/sum(int(b['count']) for b in part))
                assert math.isclose(rmse,common[kind+'_rmse'],rel_tol=1e-12)
            for row in result['rows']:
                passing=(row['top_c']==MAIN[ds] and common['mem_ratio_vs_rabitq']<=1 and
                         common['neighbor_rmse_ratio_vs_rabitq']<1 and row['delta_recall_pp']<=.20)
                assert row['passing']==passing
                rows.append(dict(**common,**row))
        reproductions[ds]=json.loads((folder/'BASELINE_REPRODUCTION.json').read_text())
        inputs[ds]=json.loads((folder/'INPUTS.json').read_text())
    quant_rows=rows.copy()
    passing=[r for r in rows if r['passing']]
    for ds in DATASETS:
        baseline=json.loads((OUT/ds/'FP16_BASELINE.json').read_text())['recall']
        for tc,rec in baseline.items():
            rows.append(dict(dataset=ds,config_id='Full FP16',scheme='Full FP16',top_c=int(tc),
                fp16_baseline_recall10=rec,final_recall10=rec,delta_recall_pp=0,main_budget=int(tc)==MAIN[ds]))
    write_csv(OUT/'ALL_RESULTS.csv',rows)
    write_csv(OUT/'PASSING_CONFIGS.csv',passing,fields=list(quant_rows[0]))
    text=['# P0：固定 cuVS 分区下的等存储离线验证','',
          f'完成 {sum(x["configurations"] for x in complete.values())} 个编码配置、{len(quant_rows)} 个配置×搜索预算记录；另列 9 个 Full FP16 基准点。',
          '只评测离线误差、两阶段检索精度与常驻索引存储，不包含 QPS、延迟或构建时间。',
          '', '## 验收结论','',
          '| 数据集 | 通过配置×R 数 | 推荐配置 | MiB / native | 有效 bits/dim | 近邻 RMSE / native | Recall@10 | 相对 FP16 损失 pp |',
          '|---|---:|---|---:|---:|---:|---:|---:|']
    recommendations={}
    for ds in DATASETS:
        good=[r for r in passing if r['dataset']==ds]
        # Prefer lower storage among accepted candidates, then accuracy, then R.
        best=min(good,key=lambda r:(r['resident_bytes'],r['neighbor_rmse'],r['R'])) if good else None
        recommendations[ds]=best
        if best:
            text.append(f'| {ds} | {len(good)} | `{best["config_id"]}`, R={best["R"]} | {best["resident_mib"]:.2f} / {best["mem_ratio_vs_rabitq"]:.3f} | {best["effective_bits_per_dim"]:.3f} | {best["neighbor_rmse"]:.6g} / {best["neighbor_rmse_ratio_vs_rabitq"]:.3f} | {best["final_recall10"]:.6f} | {best["delta_recall_pp"]:.3f} |')
        else:text.append(f'| {ds} | 0 | 暂无可进入 P1 的配置 | — | — | — | — | — |')
    text += ['', '推荐仅表示通过本次 P0 三项门槛，不代表 CUDA 可实现速度或独立测试集泛化。推荐排序先常驻字节最小，再近邻误差、R。',
        '', '## 各方案与基准','',
        '| 数据集 | 方案 | 主预算记录数 | 显存通过 | 误差通过 | 召回通过 | 三项通过 | 最小 MiB | 最小近邻 RMSE |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for ds in DATASETS:
        for scheme in ('Frozen','A','B','C'):
            rr=[r for r in quant_rows if r['dataset']==ds and r['scheme']==scheme and r['main_budget']]
            text.append(f'| {ds} | {scheme} | {len(rr)} | {sum(r["pass_memory"] for r in rr)} | {sum(r["pass_error"] for r in rr)} | {sum(r["pass_recall"] for r in rr)} | {sum(r["passing"] for r in rr)} | {min(r["resident_mib"] for r in rr):.2f} | {min(r["neighbor_rmse"] for r in rr):.6g} |')
        native=archived(ds,'rabitq_individual')
        text.append(f'| {ds} | cuVS RaBitQ (individual), archived | — | — | — | — | — | {native["resident_mib"]:.2f} | {native["neighbor_rmse"]:.6g} |')
    text += ['', '各列最小值可能来自不同配置，不能拼接为一个结果。全部行与通过配置见 CSV。',
        '', '## 码率与数值口径','',
        '- A：FP16 前段 + 真实打包 4-bit 尾段；B：再加尾段块内正交旋转与可选 FP16 α；C：双块旋转、INT8 前段与 4/8-bit 尾段。Frozen 是冻结的 FP16 前段 + int8/g32 尾段。',
        '- α 是最小二乘幅值系数，不能将其解释为改变向量方向。双块旋转保持前后子空间，随机旋转只能期待均衡方差，并不保证每一维方差完全相等。',
        '- Code bits/dim 只含坐标码；effective_bits_per_dim 包含 scales/offsets/α、ID/零向量映射、簇信息和 P*。显存门槛按历史 native 实际常驻字节；它不等价于总 effective bits/dim ≤8。超过预算的对照全部保留。',
        '- 常驻存储是查询必需张量布局的精确字节模型（含 center_norms 与 int64 原始 ID 映射），不含原始 FP32 库、离线反查表、解码临时量；不是 NVML 峰值。逐项字节见各配置 INVENTORY.csv。',
        '- 纯误差完全复用历史随机 100,000 对和真实 query 的精确 Top-100 对；FP32 查询投影/点积，FP16 存储及解码，误差平方 FP64 累加。原始分块 SSE 可重算 RMSE。',
        '- 检索使用完整 query 集、相同 FP32 L2 路由。查询投影转 FP16，离线 FP32 矩阵运算模拟 local-K→global-R→尾段精排；不承诺与 CUDA WMMA 累加顺序逐位一致。Full FP16 对照使用原坐标 FP16 向量与查询。',
        '- GIST 10 个零底库向量不参与编码，估计值恒为 0，末级统一并入；零查询采用 IDs 0..9。',
        '- A→B 每个 H 选择两种尾码，B→C 在冻结 H 选一种：先满足显存，再按近邻误差、字节、ID 排序。选择和验收使用同一 query 集，属于探索性筛选；P1 前应考虑独立验证，不把它写成 held-out 结论。',
        '- Native 比较是历史 individual 数值，没有重新运行 native 或使用异常 fast 结果。无性能结论。',
        '', '## 冻结版复现与完整性','',
        '| 数据集 | resident MiB | 近邻 RMSE | 相对历史 RMSE 偏差 |',
        '|---|---:|---:|---:|']
    for ds,r in reproductions.items():
        text.append(f'| {ds} | {r["storage"]["resident_mib"]:.6f} | {r["metrics"]["neighbor_rmse"]:.10g} | {r["comparison"]["neighbor_rmse"]["relative_error"]:.3g} |')
    text += ['', 'CPU/GPU 单元测试、三集冻结版显存/误差、所有 P* 正交性、数据/分区/pair SHA-256、原始 SSE 与汇总一致性均由 AUDIT.json 记录。保护文件在队列开始和结束核验。',
             '', '## 文件','', '- `ALL_RESULTS.csv`：全部记录，浮点原始精度。', '- `PASSING_CONFIGS.csv`：主预算三门槛全部通过的配置×R。',
             '- `P0_TRADEOFFS.png`：各方案原始存储—近邻误差点；同配置不同 R 重复点去重，无插值。',
             '- 每数据集目录：INPUTS、BASELINE_REPRODUCTION、FP16_BASELINE、SELECTIONS、配置 RESULT/INVENTORY/ERROR_BLOCKS。',
             '- 协议：`baseline/stpq/equal_bit_offline/PROTOCOL.md`。执行日志与失败记录：`QUEUE.log`、`logs/`、`AUDIT.json`。']
    (OUT/'REPORT.md').write_text('\n'.join(text)+'\n')
    dump(OUT/'RECOMMENDATIONS.json',recommendations)
    plot(quant_rows)
    return dict(raw_records=len(quant_rows),baseline_records=9,passing_records=len(passing),
                reproductions=reproductions,inputs=inputs,completed=complete,aggregation_checks='pass')

def plot(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'Frozen':'#777777','A':'#0072B2','B':'#D55E00','C':'#009E73'}
    labels={'Frozen':'Frozen STPQ (FP16 + INT8)','A':'FP16 head + 4-bit tail',
            'B':'Tail rotation + optional alpha','C':'INT8 head + 4/8-bit tail'}
    fig,axes=plt.subplots(1,3,figsize=(17,5))
    for ds,ax in zip(DATASETS,axes):
        seen=set()
        for scheme in colors:
            rr=[]
            for r in rows:
                if r['dataset']==ds and r['scheme']==scheme and r['config_id'] not in seen:
                    rr.append(r);seen.add(r['config_id'])
            ax.scatter([r['resident_mib'] for r in rr],[r['neighbor_rmse'] for r in rr],
                color=colors[scheme],label=labels[scheme],s=35,marker='s' if scheme=='Frozen' else 'o',alpha=.8)
        native=archived(ds,'rabitq_individual')
        ax.axvline(native['resident_mib'],color='#222222',linestyle='--',lw=1)
        ax.axhline(native['neighbor_rmse'],color='#222222',linestyle=':',lw=1)
        ax.scatter([native['resident_mib']],[native['neighbor_rmse']],marker='*',s=150,color='#222222',label='cuVS RaBitQ (individual)')
        ax.set(title=ds,xlabel='Resident index storage (MiB)',ylabel='Neighbor IP RMSE',yscale='log');ax.grid(alpha=.2)
    handles,labels_=axes[0].get_legend_handles_labels();fig.legend(handles,labels_,loc='lower center',ncol=3)
    fig.suptitle('Fixed identical cuVS partition: offline storage and quantization error')
    fig.tight_layout(rect=(0,.14,1,.94));fig.savefig(OUT/'P0_TRADEOFFS.png',dpi=180);plt.close(fig)

if __name__=='__main__':print(main())
