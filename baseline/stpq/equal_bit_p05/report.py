import csv
import json
import math
import numpy as np
from .common import *

def main():
    rows=[];inputs={};counts={}
    for ds in DATASETS:
        dest=OUT/ds;accepted,_=grid(ds)
        complete=json.loads((dest/'COMPLETE.json').read_text());assert complete['status']=='pass'
        assert complete['configurations']==len(accepted);counts[ds]=len(accepted)
        for cfg in accepted:
            folder=dest/'configs'/cfg['config_id'];r=json.loads((folder/'RESULT.json').read_text())
            assert r['orthogonality_max_error']<1e-5
            assert all(r[k]==cfg[k] for k in cfg)
            inv=list(csv.DictReader((folder/'INVENTORY.csv').open()))
            assert sum(int(x['bytes']) for x in inv)==r['resident_bytes']
            blocks=list(csv.DictReader((folder/'ERROR_BLOCKS.csv').open()))
            for kind in ('random','neighbor'):
                b=[b for b in blocks if b['pair_kind']==kind];n=sum(int(x['count']) for x in b)
                assert n==(100000 if kind=='random' else (100000 if ds=='GIST' else 1000000))
                rmse=math.sqrt(sum(float(x['squared_error_sum']) for x in b)/n)
                assert math.isclose(rmse,r[kind+'_rmse'],rel_tol=1e-12)
                bias=sum(float(x['signed_error_sum']) for x in b)/n
                assert math.isclose(bias,r[kind+'_mean_error'],rel_tol=1e-12,abs_tol=1e-20)
            expected=r['mem_ratio_vs_rabitq']<=1 and r['neighbor_rmse_ratio_vs_rabitq']<1
            assert r['passing']==expected;rows.append(r)
        inputs[ds]=json.loads((dest/'INPUTS.json').read_text())
    write_csv(OUT/'RESULTS.csv',rows)
    passing=[r for r in rows if r['passing']];write_csv(OUT/'PASSING_CONFIGS.csv',passing,fields=list(rows[0]))
    ablation=[]
    for ds in DATASETS:
        a=next(r for r in rows if r['dataset']==ds and r['experiment']=='E1' and r['tail_bits']==8 and r['caq_rounds']==0)
        b=next(r for r in rows if r['dataset']==ds and r['experiment']=='E1' and r['tail_bits']==8 and r['caq_rounds']==4)
        assert a['resident_bytes']==b['resident_bytes']
        ablation.append(dict(dataset=ds,resident_mib=a['resident_mib'],clipping_neighbor_rmse=a['neighbor_rmse'],
            caq_neighbor_rmse=b['neighbor_rmse'],caq_over_clipping=b['neighbor_rmse']/a['neighbor_rmse'],
            improvement_percent=(1-b['neighbor_rmse']/a['neighbor_rmse'])*100))
    write_csv(OUT/'CAQ_ABLATION.csv',ablation)
    lines=['# P0.5：等常驻存储预算下的 STPQ 量化算法升级','',
           f'完成 {len(rows)} 个预算内配置；仅评测纯量化误差与常驻索引存储，没有检索、Recall、QPS 或耗时测试。',
           '', '## 核心验收结果','',
           '| 数据集 | 通过/总配置 | 最低近邻 RMSE 配置 | 常驻 MiB | 显存/native | 近邻 RMSE | RMSE/native | 有效 bits/dim |',
           '|---|---:|---|---:|---:|---:|---:|---:|']
    best={}
    for ds in DATASETS:
        rr=[r for r in rows if r['dataset']==ds];r=min(rr,key=lambda r:(r['neighbor_rmse'],r['resident_bytes']))
        best[ds]=r;good=sum(x['passing'] for x in rr)
        lines.append(f'| {ds} | {good}/{len(rr)} | `{r["config_id"]}` | {r["resident_mib"]:.2f} | {r["mem_ratio_vs_rabitq"]:.4f} | {r["neighbor_rmse"]:.7g} | {r["neighbor_rmse_ratio_vs_rabitq"]:.4f} | {r["effective_bits_per_dim"]:.4f} |')
    all_pass=all(any(r['passing'] for r in rows if r['dataset']==ds) for ds in DATASETS)
    lines += ['', '**三数据集均找到通过配置。**' if all_pass else '**未在所有三个数据集上找到通过配置；不把部分成功视为整体目标达成。**',
              '通过仅指常驻存储与近邻内积 RMSE 两项，不代表检索 Recall 或 QPS 达标，也不覆盖 P0 已发现的候选覆盖限制。',
              '', '## 实验 1：最优截断与 CAQ','',
              '| 数据集 | 表示 | CAQ 轮数 | MiB | Random RMSE | Neighbor RMSE | 邻居平均有符号误差 | 通过 |',
              '|---|---|---:|---:|---:|---:|---:|---|']
    for r in rows:
        if r['experiment']=='E1':
            lines.append(f'| {r["dataset"]} | INT8 Head + {r["tail_bits"]}-bit Tail | {r["caq_rounds"]} | {r["resident_mib"]:.2f} | {r["random_rmse"]:.7g} | {r["neighbor_rmse"]:.7g} | {r["neighbor_mean_error"]:.7g} | {"是" if r["passing"] else "否"} |')
    lines += ['', '| 数据集 | 截断 Neighbor RMSE | +4轮 CAQ Neighbor RMSE | RMSE 改善 %（负数为退化） |',
              '|---|---:|---:|---:|']
    for r in ablation:lines.append(f'| {r["dataset"]} | {r["clipping_neighbor_rmse"]:.7g} | {r["caq_neighbor_rmse"]:.7g} | {r["improvement_percent"]:.3f} |')
    lines += ['', 'CAQ 严格按用户确认的 ±1 整数码邻域顺序坐标更新，四轮都完整执行；不把方向余弦改善等同于任意 query 分布下 RMSE 必然改善。',
              '', '## 实验 2：三段谱分层','',
              '| 数据集 | H | Far bits | 预算内切分数 | 通过数 | 最佳 Mid/Far 维数 | 最低 Neighbor RMSE | RMSE/native |',
              '|---|---:|---:|---:|---:|---|---:|---:|']
    for ds in DATASETS:
        for h in HEADS[ds]:
            for bits in (4,2,0):
                rr=[r for r in rows if r['dataset']==ds and r['experiment']=='E2' and r['dh']==h and r['far_bits']==bits]
                if not rr:continue
                r=min(rr,key=lambda x:x['neighbor_rmse'])
                lines.append(f'| {ds} | {h} | {bits} | {len(rr)} | {sum(x["passing"] for x in rr)} | {r["d_mid"]}/{r["d_far"]} | {r["neighbor_rmse"]:.7g} | {r["neighbor_rmse_ratio_vs_rabitq"]:.4f} |')
    lines += ['', '## 基线与严格口径','',
              '| 数据集 | cuVS individual MiB | cuVS random RMSE | cuVS neighbor RMSE |',
              '|---|---:|---:|---:|']
    for ds in DATASETS:
        n=archived(ds,'rabitq_individual');lines.append(f'| {ds} | {n["resident_mib"]:.9f} | {n["random_rmse"]:.10g} | {n["neighbor_rmse"]:.10g} |')
    lines += ['', '- 上述 native 值来自归档 SUMMARY.csv，未重新运行 native；验收使用完整精度，不使用表格舍入值。',
        '- 复用原分区、P0 的 base-only FP64 PCA、同一随机 10 万对和精确 Top-100 近邻对。数据、分区、pair 和 PCA 的 SHA-256 全部核验；GIST 十条零向量不编码、估计恒为零。',
        '- 21 档 rho 从 0.50 至 1.00，按方向余弦选最优码。合并因子 s=||o||²/<w,o> 等价于要求的 Δ||o||²/<Δw,o>，每段只存一个 FP32 因子。实际打包 8/4/2-bit 码，0-bit 段不存码或因子。',
        '- E1 双块随机旋转；E2 前段保持原 PCA/FP16，Mid/Far 分别随机正交旋转。所有 P* 的正交误差 <1e-5。逐段 FP32 查询投影与整数点积乘 FP32 因子；不套用 P0 的 FP16 尾段反量化。',
        '- 中升量化边界用 floor(o/Δ)+2^(B−1)，在零边界选 +0.5；方向余弦用 FP64 充分统计量判断，截断并列保留较小 rho，CAQ 并列保留当前码。',
        '- 因子满足自内积对齐恒等式，但本轮没有证明任意 query 的统计无偏性。固定一次旋转和均值接近零都不构成无偏性证明；有符号平均误差与 RMSE 一并保留。',
        '- 常驻字节含真实码、FP32 段因子、完整 FP32 P*、簇中心/范数、int32 IDs/offsets 与 int64 映射/零向量表。排除原始库、工作区、误差反查表与配对贡献缓存；这是索引存储，不是进程显存峰值。',
        '- 相同段的全库编码与固定配对贡献可共享；每个唯一段都实际编码了全部非零底库，不用浮点码近似或子样本存储冒充实际索引。段的码/因子哈希、实测 tensor 字节和逐配置清单保留。',
        '- FP32 真值和估计，平方误差/有符号误差用 FP64 累加；原始分块统计可重算全部 RMSE。参数选择不使用 query 训练，但按本轮 query 的结果挑最优点仍属于探索性报告。',
        '', '## 交付与图','', '- `RESULTS.csv`、`PASSING_CONFIGS.csv`、`CAQ_ABLATION.csv`；全部预算切分见 `GRID.csv` / `GRID_EXCLUDED.csv`。',
        '- `P05_TRADEOFFS.png`：预算内各配置的常驻存储—近邻误差原始点；无插值。',
        '- `CAQ_ABLATION.png`：相同存储下截断与四轮 CAQ 的近邻误差比，低于 1 表示误差降低。',
        '- `AUDIT.json`：单测、输入/源码/保护文件哈希、汇总审计与后台资源记录。数据集目录含逐配置 SSE/库存、分段编码哈希与 CAQ 统计。',
        '- 运行协议：`baseline/stpq/equal_bit_p05/PROTOCOL.md`。未修改已有结果或生产实现；本目录是本轮独立记录。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');dump(OUT/'BEST_CONFIGS.json',best)
    plots(rows,ablation)
    return dict(status='pass',counts=counts,passing=len(passing),all_datasets_pass=all_pass,inputs=inputs,
                max_orthogonality_error=max(r['orthogonality_max_error'] for r in rows))

def plots(rows,ablation):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(16,5))
    categories=[('E1_8','INT8 + INT8, clipping','#0072B2','o'),('E1_4','INT8 + 4-bit, clipping','#56B4E9','s'),
                ('CAQ','INT8 + INT8, clipping + CAQ','#CC79A7','D'),('E2','FP16 + INT8 + far tail','#009E73','^')]
    for ds,ax in zip(DATASETS,axes):
        for tag,label,color,marker in categories:
            def group(r):return 'E2' if r['experiment']=='E2' else ('CAQ' if r['caq_rounds'] else 'E1_'+str(r['tail_bits']))
            rr=[r for r in rows if r['dataset']==ds and group(r)==tag]
            ax.scatter([r['resident_mib'] for r in rr],[r['neighbor_rmse'] for r in rr],label=label,c=color,marker=marker,s=30)
        n=archived(ds,'rabitq_individual');ax.axhline(n['neighbor_rmse'],c='#333333',ls=':',lw=1)
        ax.axvline(n['resident_mib'],c='#333333',ls='--',lw=1)
        ax.scatter([n['resident_mib']],[n['neighbor_rmse']],c='#333333',marker='*',s=130,label='cuVS RaBitQ (individual)')
        ax.set(title=ds,xlabel='Resident index storage (MiB)',ylabel='Neighbor IP RMSE',yscale='log');ax.grid(alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='lower center')
    fig.suptitle('Fixed identical cuVS partition: P0.5 offline quantization')
    fig.tight_layout(rect=(0,.17,1,.93));fig.savefig(OUT/'P05_TRADEOFFS.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));x=np.arange(3);values=[r['caq_over_clipping'] for r in ablation]
    bars=ax.bar(x,values,color=['#0072B2','#D55E00','#009E73']);ax.axhline(1,c='#333333',ls='--',lw=1)
    ax.set(xticks=x,xticklabels=DATASETS,ylabel='Neighbor RMSE: CAQ / clipping',title='Four-round CAQ at identical resident storage')
    ax.bar_label(bars,labels=[f'{v:.3f}' for v in values],padding=3);ax.set_ylim(0,max(1,max(values))*1.18)
    fig.tight_layout();fig.savefig(OUT/'CAQ_ABLATION.png',dpi=180);plt.close(fig)

if __name__=='__main__':print(main())
