"""CPU-only post-run diagnosis; does not rerun or alter measured records."""
import csv
import json
import math
import numpy as np
from .common import *

def main():
    audit=json.loads((OUT/'AUDIT.json').read_text());assert audit['status']=='pass'
    # The measured source files must remain identical; this new analysis is recorded separately.
    for name,sha in audit['source_hashes'].items():assert file_sha(ROOT/name)==sha,name
    rows=list(csv.DictReader((OUT/'ALL_RESULTS.csv').open()))
    diagnostics=[];coverage=[];gt_checks={}
    for ds in DATASETS:
        rr=[r for r in rows if r['dataset']==ds and r['top_c']==str(MAIN[ds]) and r['scheme']!='Full FP16']
        fair=[r for r in rr if r['pass_memory']=='True']
        best=min(fair,key=lambda r:(float(r['neighbor_rmse']),float(r['delta_recall_pp']),int(r['R'])))
        diagnostics.append({k:best[k] for k in ('dataset','config_id','R','resident_mib','effective_bits_per_dim',
            'mem_ratio_vs_rabitq','neighbor_rmse','neighbor_rmse_ratio_vs_rabitq',
            'fp16_baseline_recall10','stage1_recall10_in_R','final_recall10','delta_recall_pp')})
        base=float(best['fp16_baseline_recall10']);upper=max(float(r['stage1_recall10_in_R']) for r in rr)
        coverage.append(dict(dataset=ds,fp16_recall=base,required_recall=base-.002,
            max_stage1_coverage=upper,best_measured_final_recall=max(float(r['final_recall10']) for r in rr),
            stage1_alone_blocks_gate=upper<base-.002))
        old=np.load(prior.input_dir(ds)/'gt.npy',mmap_mode='r')[:,:10]
        pairs=np.load(prior.CACHE/ds/'pairs.npz')['gt'][:,:10]
        assert np.array_equal(np.sort(old,axis=1),np.sort(pairs,axis=1)),ds
        zero_ids=audit['results']['inputs'][ds]['zero_ids']
        assert not np.isin(old,zero_ids).any()
        gt_checks[ds]=dict(legacy_gt_matches_exact_pair_top10_as_sets=True,gt_contains_zero_ids=False,
                          exact_top10_sha256=array_sha(pairs),legacy_top10_sha256=array_sha(old))
        assert all(float(r['final_recall10'])<=float(r['stage1_recall10_in_R'])+1e-12 for r in rr)
    write_csv(OUT/'BEST_MEMORY_FAIR_DIAGNOSTICS.csv',diagnostics)
    write_csv(OUT/'CANDIDATE_COVERAGE_DIAGNOSTICS.csv',coverage)
    parts=['## 失败原因与 P1 决策','',
           '**本次规定网格的结论是 NO-GO：A/B/C 没有配置通过三项门槛，不启动 P1 CUDA 开发。**',
           '所有 A/B/C 配置的近邻 RMSE 均高于 archived native individual；即使允许超出显存预算，当前网格也没有反例。冻结版误差较低，但存储超标，且本轮主预算的召回损失也超过 0.20 pp。',
           '', '下表在每个数据集满足显存预算的配置中选近邻 RMSE 最小者；同误差时选召回损失更小的 R。它们是失败诊断点，不是通过配置。',
           '', '| 数据集 | 配置描述 | R | MiB | native 显存比 | 近邻 RMSE 比 | Recall@10 | 损失 pp |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    descriptions={
        'LAION':'C：H256，midrise256/g64 前段 + sym255/g64 尾段，双块旋转',
        'COHERE':'C：H192，midrise256/每向量 scale 前段 + sym255/g64 尾段，双块旋转',
        'GIST':'B：H160 FP16 前段 + asym16/g32 尾段，尾段旋转，α off'}
    for r in diagnostics:
        parts.append(f'| {r["dataset"]} | {descriptions[r["dataset"]]} | {r["R"]} | {float(r["resident_mib"]):.2f} | {float(r["mem_ratio_vs_rabitq"]):.4f} | {float(r["neighbor_rmse_ratio_vs_rabitq"]):.3f} | {float(r["final_recall10"]):.5f} | {float(r["delta_recall_pp"]):.3f} |')
    parts += ['', '候选覆盖单独揭示另一个限制：', '',
        '| 数据集 | Full FP16 Recall | 验收至少需要 | 全网格最大 Stage 1 GT 覆盖 | 全网格最高最终 Recall |',
        '|---|---:|---:|---:|---:|']
    for r in coverage:
        parts.append(f'| {r["dataset"]} | {r["fp16_recall"]:.5f} | {r["required_recall"]:.5f} | {r["max_stage1_coverage"]:.5f} | {r["best_measured_final_recall"]:.5f} |')
    parts += ['', 'LAION/Cohere 的最大 Stage 1 覆盖率仍低于验收所需 Recall：在这些已测配置中，即便候选内精排无误，也无法通过召回门槛。GIST 的候选覆盖上限够用，但实测精排后仍未通过。此上界分析已确认 GT Top-10 不包含被末级补入的零向量。',
        '', '因此后续若要继续，应先分别解决前段候选保留损失和等存储下的表示误差，再讨论 CUDA 实现；本轮未扩展 local_k/R/H 网格，未运行新性能实验。尾段旋转在部分数据集改善误差，但不足以超过 native；α 也没有保证近邻 IP RMSE 改善，因为它最小化的是每条尾向量的欧氏重建误差。',
        '', '图 `P0_TRADEOFFS.png` 中黑色星号为 native，竖虚线/横点线分别为显存/误差门槛；左下区域才同时满足前两项。冻结 STPQ 在右下方，A/B/C 均未进入左下区域。该图不展示 QPS，也不能据此判断速度。',
        '', '附加复核：历史输入 GT Top-10 与缓存精确 Top-100 的前十名集合三集完全一致；最终 Recall 未超过 Stage 1 候选覆盖。CPU 诊断可用 `python -m baseline.stpq.equal_bit_offline.conclusions` 重建。', '']
    path=OUT/'REPORT.md';report=path.read_text()
    start='## 失败原因与 P1 决策\n'
    if start in report:report=report[:report.index(start)]+report[report.index('## 各方案与基准'):]
    report=report.replace('## 各方案与基准','\n'.join(parts)+'\n## 各方案与基准')
    path.write_text(report)
    audit['post_analysis']=dict(status='pass',source_sha256=file_sha(HERE/'conclusions.py'),
        exact_gt_checks=gt_checks,recall_within_candidate_coverage=True,all_ABC_fail_error_gate=all(
        float(r['neighbor_rmse_ratio_vs_rabitq'])>=1 for r in rows if r['scheme'] in ('A','B','C')))
    assert audit['post_analysis']['all_ABC_fail_error_gate']
    assert protected_hashes()==audit['protected_before']
    audit['delivery_hashes']={str(p.relative_to(OUT)):file_sha(p) for p in OUT.rglob('*')
        if p.is_file() and p.name!='AUDIT.json' and 'attempts' not in p.parts}
    dump(OUT/'AUDIT.json',audit)
    print(json.dumps(dict(status='pass',diagnostics=diagnostics,coverage=coverage),indent=2))

if __name__=='__main__':main()
