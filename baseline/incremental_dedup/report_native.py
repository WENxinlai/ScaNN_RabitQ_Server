"""Summarize repaired native workflow calibration, never claim formal speedup."""
import argparse
import csv
import json
from pathlib import Path
from baseline.incremental_dedup.common import write_json, source_manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    root = p.parse_args().run
    validation = json.loads((root / 'native_smoke_v4/VALIDATION.json').read_text())
    assert validation['status'] == 'passed'
    repair = json.loads((root / 'ENVIRONMENT_REPAIR.json').read_text())
    assert repair['existing_packages_unchanged'] and len(repair['added']) == 18
    lines = ['# 官方 NeMo 流程与计算批大小校准续报', '',
        '本续报更新 REPORT.md 中早期的环境阻塞状态；之前三次失败记录不覆盖。',
        '用户明确批准补齐18个缺失依赖后，已有包版本及官方semantic源码哈希均未改变，CUDA仍由原TCR提供。', '',
        '## 正确性', '',
        '官方workflow已通过单簇/多簇、历史优先、历史删除不执行、阈值等号与负例检查。',
        '两组261行逐簇FP64审计最大误差约9.8e-8；官方再次归一化的最大元素变化约2.98e-8。',
        '采用官方RayClient管理独立的1 GPU/8 CPU head；各阶段原executor、RAFT、排序、pairwise和阈值识别保持原样。', '',
        '## 独立校准（不是正式测试集性能）', '',
        '完整1M S，K2000，原始归一化FP32。tau及Q仅为校准输入；下面单次workflow的质量不是最终搜索参数扫描结论。', '',
        '|数据|校准tau|实际Q|TP|FP|FN|TN|重复召回率|删除精确率|建议计算batch|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    rows = []
    for name in ['LAION', 'T2I', 'SIFT']:
        record = json.loads((root / f'native_{name}_v1/NATIVE_CALIBRATION.json').read_text())
        assert record['status'] == 'complete'
        audit = json.loads((root / f'native_{name}_v1/QUERY_AUDIT.json').read_text())
        assert audit['status'] == 'passed' and audit['all_query_ids_present_once']
        assert audit['query_count'] == record['actual_calibration_q']
        assert audit['quality'] == record['quality']
        q = record['quality']
        fmt = lambda x: 'N/A' if x is None else f'{x:.6f}'
        lines.append(f"|{name}|{record['calibration_tau']}|{record['actual_calibration_q']}|{q['tp']}|{q['fp']}|{q['fn']}|{q['tn']}|{fmt(q['recall'])}|{fmt(q['precision'])}|{record['proposed_pairwise_batch_size']}|")
        for item in record['raw_pairwise']:
            rows.append({'dataset': name, 'pairwise_batch_size': item['pairwise_batch_size'],
                'median_s': item['median_s'], 'q1_s': item['q1_s'], 'q3_s': item['q3_s'],
                'max_score_error': item['max_score_error'], 'samples_s': json.dumps(item['seconds'])})
    lines += ['',
        '三数据集所有校准Q均在官方分数输出中恰好出现一次；原ID、输出ID、删除标记和原始FP32向量的FP64 witness复算审计通过。',
        '审计原始证据为各native目录下 QUERY_AUDIT.json 与 QUERY_SCORE_AUDIT.csv。',
        'LAION该配置的0召回不是遗漏Q输出；其最大官方簇内得分为0.34991854，低于0.35。不能由单个K2000配置推断整个NeMo参数网格。',
        '上表完整workflow统一使用计算batch1024；建议计算batch来自随后独立的阶段校准，不能将两者混写。', '',
        '## 计算批大小校准范围', '',
        '每个数据集使用官方聚类的最多16个大小等分位簇（含最小/最大），逐簇官方stage.process重新读、排序、比较、写出。',
        '每档512/1024/2048/4096为2次预热+5次测量，保存中位数、Q1/Q3和全部样本。ID与分数跨档审计通过；不缓存最终答案。',
        '这项阶段校准不包括Ray/重新聚类/最终Q结果交付，不得用作主速度图、QPS或与Ours的加速比。',
        '建议计算batch是该校准工作负载中的最低中位数，并不保证对所有n_clusters和正式batch最优。', '',
        'T2I的4096与1024中位数仅差约0.025%，四分位范围重叠，不能声称4096有确定性能优势；建议值只是按预定最小中位数规则选出。', '',
        '|数据|计算batch|中位数s|Q1s|Q3s|', '|---|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"|{row['dataset']}|{row['pairwise_batch_size']}|{row['median_s']:.6f}|{row['q1_s']:.6f}|{row['q3_s']:.6f}|")
    lines += ['', '## 下一步确认', '',
        '正式每数据集tau和pairwise_batch_size待用户锁定。独立阈值校准建议讨论LAION .35（.40作较高阈值备选）、T2I .55、SIFT .95。',
        'LAION在低跨模态阈值下文本批内去重极强，未保证能够从测试池凑齐1000/10000；不能提高tau至零正例、复制样本或放松规则来凑batch。',
        '正式只尝试100/1000/10000（SIFT100/1000），不足的实际batch如实记录，任何规则修改先确认。',
        '仍须运行Ours top_c与NeMo n_clusters正式网格，完整请求2预热+5次测量后才交付时间—重复召回率曲线与90%/95%/99%目标速度对照。', '']
    (root / 'NATIVE_REPORT.md').write_text('\n'.join(lines))
    with (root / 'PAIRWISE_CALIBRATION.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
    write_json(root / 'SOURCE_MANIFEST_NATIVE.json', source_manifest())


if __name__ == '__main__':
    main()
