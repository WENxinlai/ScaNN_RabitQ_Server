"""Export reference labels and a calibration-only report; no performance curves."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from baseline.incremental_dedup.common import write_json, source_manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    run = p.parse_args().run
    audit = json.loads((run / 'CALIBRATION_AUDIT.json').read_text())
    assert audit['status'] == 'passed'
    summary = []
    lines = ['# 独立校准与规则验证报告（2026-10-22）', '',
        '本阶段没有正式测试集速度扫描；没有Ours/NeMo加速比或时间—召回率曲线。', '',
        '基础规则9项通过；Ours batch100三维度×7档top_c共21项与reference的ID、量化分数、删除标记一致；非法候选先掩码。',
        '上述Ours小规模结果是正确性证据，不是1M历史库性能结论或统计显著性证明。', '',
        '## 校准结果', '',
        '校准query按PCG64(100)与测试候选池隔离。参考穷举完整1M历史库；FP32/TF32关闭，阈值带内完整S FP64复核，另32条完整S FP64抽查。',
        '批内精确去重按原query ID升序。下面的正例仅在保留的校准Q中计数，未据测试质量或速度选阈值。', '',
        '|数据|tau|校准输入|去重后Q|正例|正例比例|', '|---|---:|---:|---:|---:|---:|']
    for name in ['LAION', 'T2I', 'SIFT']:
        folder = run / name
        r = json.loads((folder / 'CALIBRATION.json').read_text())
        cache = Path(r['cache'])
        ids = np.load(cache / 'calibration_ids.npy')
        gt = np.load(cache / 'calibration_reference.npz')
        with (folder / 'CALIBRATION_LABELS.csv').open('w') as f:
            w = csv.writer(f)
            w.writerow(['query_row_id', *[f'delete_tau_{t:g}' for t in r['candidate_thresholds']]])
            for i, qid in enumerate(ids):
                w.writerow([int(qid), *[int(gt['score'][i] >= t) for t in r['candidate_thresholds']]])
        for row in r['thresholds']:
            summary.append({'dataset': name, **row})
            lines.append(f"|{name}|{row['tau']:.2f}|{row['input_count']}|{row['kept_count']}|{row['positives']}|{row['positive_fraction']:.3%}|")
    lines += ['', '独立CPU FP64审计已验证全部保留样本两两严格低于tau，全部批内删除witness合法、优先且达到tau；ID分区互斥、输入覆盖完整、保存标签与参考分数一致。', '',
        '## 需要在正式扫描前解决的事项', '',
        '- LAION tau=.35时校准保留251条/125正例；tau=.40时442条/23正例。tau=.50已无正例。跨模态阈值用于文本批内去重会大量剔除query。尚未读取测试向量，不知道整个测试池能否凑满1000/10000，不能由10K校准样本保留数断言全池绝不可能。',
        '- T2I tau=.55保留3522条/993正例；tau=.60保留4888条/132正例。建议讨论.55作为首轮候选，正式值仍待确认。',
        '- SIFT tau=.95保留1968条/514正例，建议保留.95作为首轮候选；测试batch100/1000。',
        '- 不通过提高tau到零正例来凑batch，不复制query、不放松批内规则。正式batch不足时记录insufficient_unique_queries；任何规则修改须先确认。', '',
        '## 官方NeMo状态', '',
        'native_smoke_v1因Ray Unix socket路径长度限制失败；缩短路径后native_smoke_v2进入官方Ray/RAFT，但缺少dask，尚未跑通完整workflow。两个失败原样保留。',
        '安装计划仅涉及18个缺失Dask/UCX及辅助包（MISSING_REQUIREMENTS.txt），排除了重复CUDA工具包；既有NeMo/torch/RAPIDS版本全部锁定。',
        '自动审批拒绝向现有venv持久安装，认为原校准授权不覆盖该环境变更；已向用户请求明确批准，未实际安装。ENVIRONMENT_AUDIT.json确认现有环境未变。',
        '官方完整流程验证与pairwise_batch_size校准尚待完成，不能用旧cross-only GEMM替代或发布NeMo速度。', '',
        '## 复现和存储', '',
        '协议/入口见 baseline/incremental_dedup/PROTOCOL.md。原始校准参考CSV、明确阈值标签CSV、校准ID、批内删除witness、JSON参数/哈希、GPU采样和失败日志均保留。',
        '向量、规范化数组、测试候选池ID、索引/官方中间parquet只在忽略缓存。Git中不上传数据集或索引。',
        '复用的部分索引构建依赖为任务前已有未提交代码，按源码SHA记录，不随本任务隐式提交；仅checkout旧HEAD不足以复现工作区。',
        '本阶段只跑到规则验证和独立校准。待环境修复及官方校准完成，再确认具体tau和pairwise_batch_size，之后才运行正式每配置2预热+5次完整请求。', '']
    (run / 'REPORT.md').write_text('\n'.join(lines))
    with (run / 'CALIBRATION_SUMMARY.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    write_json(run / 'SOURCE_MANIFEST.json', source_manifest())


if __name__ == '__main__':
    main()
