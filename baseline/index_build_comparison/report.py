"""Aggregate only complete, uncontaminated formal builds; never fill missing cells."""
import csv
import json
import statistics
from .common import RUN, METHODS, DATASETS, dump


def main():
    rows = []
    for ds in DATASETS:
        for method in METHODS:
            trials = []
            for rep in range(3):
                path = RUN/'jobs'/f'{ds}_{method}_rep{rep}.json'
                monitor = RUN/'jobs'/f'{ds}_{method}_rep{rep}_MONITOR.json'
                if path.exists() and monitor.exists():
                    trial, audit = json.loads(path.read_text()), json.loads(monitor.read_text())
                    if trial['status'] == 'complete' and audit['exclusive']:
                        trials.append(trial)
            row = dict(dataset=ds, method=method, completed=len(trials),
                scope='dedup preparation' if method == 'nemo' else 'ANN index build')
            for key in ['native_build_s','host_to_ready_s']:
                values = [t[key] for t in trials]
                row[key+'_mean'] = statistics.mean(values) if len(values)==3 else None
                row[key+'_std'] = statistics.stdev(values) if len(values)==3 else None
                row[key+'_median'] = statistics.median(values) if len(values)==3 else None
                row[key+'_trials'] = values
            rows.append(row)
    dump(RUN/'SUMMARY.json', rows)
    with (RUN/'SUMMARY.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    lines = ['# 索引构建时间比较', '', '单位秒；均值 ± 样本标准差。只有三次完整且无同卡外部进程记录才汇总。', '',
        '| 数据集 | 方法 | 有效次数 | 原生构建调用 | CPU 输入到准备完成 |',
        '|---|---|---:|---:|---:|']
    for row in rows:
        def value(key):
            return '待完成' if row[key+'_mean'] is None else f"{row[key+'_mean']:.3f} ± {row[key+'_std']:.3f}"
        lines.append(f"| {row['dataset']} | {row['method']} | {row['completed']}/3 | {value('native_build_s')} | {value('host_to_ready_s')} |")
    lines += ['', 'NeMo 为聚类与分区准备，原生调用包含官方工作流内部读写，单列解释；不含 pairwise 去重。',
        'SemHash CPU、ScaNN CPU；其他方法单张 V100。CPU方法8逻辑核。NeMo Ray集群启动独立记录；官方流水线内部actor创建/清理包含在原生调用中，外部client.stop不计入。',
        'IVF-Flat300轮/全量训练，IVF-PQ20轮/半量训练；其余配置见协议与每次 JSON。本轮未匹配 Recall，禁止用构建时间判断等质量优劣。',
        'Ours/CAGRA/GGNN/Jasper 历史数据不混入本轮重复统计。原始JSON与MONITOR文件保留。']
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
