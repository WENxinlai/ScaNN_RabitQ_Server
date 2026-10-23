"""Plot all available Ours datasets with explicit per-panel GPU/run provenance."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from baseline.incremental_dedup.common import metrics, sha_file, write_json


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--primary', type=Path, required=True)
    p.add_argument('--parallel', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    rows = []; sources = []; checked = 0
    for i, dataset in enumerate(['LAION', 'T2I', 'SIFT']):
        root = a.primary if dataset in ['LAION', 'T2I'] else a.parallel
        record_path = root / dataset / 'ours/RESULTS.json'
        record = json.loads(record_path.read_text()); assert record['status'] == 'complete'
        gpu = record['lock']['gpu']
        reference = list(csv.DictReader((root / dataset / 'data/REFERENCE.csv').open()))
        truth = np.array([r['delete']=='True' for r in reference])
        ids = np.array([int(r['query_row_id']) for r in reference])
        sources.append(dict(dataset=dataset, gpu=gpu, path=str(record_path), sha256=sha_file(record_path)))
        for c in record['configs']:
            assert c['status']=='complete' and 'reference_compatibility' in c
            for t in c['trials']:
                flags = list(csv.DictReader((root / dataset / 'ours' / f'b{c["batch"]}_k{c["knob"]}_r{t["rep"]}.csv').open()))
                assert np.array_equal([int(f['query_row_id']) for f in flags], ids[:c['batch']])
                q = metrics(np.array([f['delete']=='1' for f in flags]), truth[:c['batch']])
                assert all(t[k]==v for k,v in q.items())
                checked += 1
            rows.append(dict(dataset=dataset, gpu=gpu, batch=c['batch'], top_c=c['knob'],
                recall=c['recall_median'], precision=c['precision_min'], median_s=c['median_s'],
                q1_s=c['q1_s'], q3_s=c['q3_s'], qps=c['median_qps']))
        for j,batch in enumerate([100,1000,10000]):
            ax=axes[i,j]; ax.set_title(f'{dataset}, Q={batch:,} | GPU {gpu}')
            values=[r for r in rows if r['dataset']==dataset and r['batch']==batch]
            if not values:
                ax.text(.5,.5,'Insufficient samples after deduplication' if dataset=='LAION' else 'Outside approved workload',
                    ha='center',va='center',transform=ax.transAxes,fontsize=10)
                ax.set_axis_off(); continue
            assert all(r['precision'] is not None and r['precision']>=.999 for r in values)
            y=np.array([r['qps'] for r in values])
            low=np.array([batch/r['q3_s'] for r in values]); high=np.array([batch/r['q1_s'] for r in values])
            ax.errorbar([r['recall'] for r in values],y,yerr=[y-low,high-y],marker='o',capsize=3,label='Ours')
            ax.set_xlabel('Duplicate recall');ax.set_ylabel('QPS');ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Ours overview | LAION/T2I: formal GPU 0; SIFT: auxiliary GPU 1 | precision >= 99.9%')
    fig.tight_layout(rect=[0,0,1,.97]);fig.savefig(a.output/'OURS_QPS_RECALL_ALL.png',dpi=180);plt.close(fig)
    with (a.output/'CONFIGURATIONS.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    write_json(a.output/'SOURCES_AND_AUDIT.json',dict(status='passed',configurations=len(rows),trials=checked,sources=sources))
    (a.output/'README.md').write_text('# Ours 三数据集阶段汇总\n\n'
        'LAION、T2I使用GPU0已完成正式记录，SIFT使用GPU1辅助验证；各面板标注卡号。'
        '不同GPU结果仅作各数据集预览，不与NeMo合成同卡加速比。旧并行图只含GPU1补跑的T2I/SIFT，保留原图。\n\n'
        '横轴为删除决策的重复召回率；纵轴为实际Q/完整请求中位数，误差棒为时间IQR转换后的QPS区间。'
        '全部49配置、343次含预热记录的删除指标已从标记复算。LAION10000因批内去重后仅1739条而缺失；SIFT10000不在确认范围。\n')


if __name__ == '__main__':
    main()
