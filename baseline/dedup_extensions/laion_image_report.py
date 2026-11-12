"""Audit all durable trials and plot measured LAION curves separately per tau."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np
from baseline.incremental_dedup.common import metrics, sha_file, write_json


def table(path, rows):
    if not rows:
        path.write_text(''); return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


def main(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, LogFormatterMathtext
    from baseline.dedup_extensions.laion_image_run import check_lock, read
    lock = check_lock(run); data = read(run / 'DATA.json')
    gt = np.load(data['reference_path']); qids = np.load(data['query_ids_path'])
    assert sha_file(data['reference_path']) == data['reference_sha256']
    rows, costs, skipped, audit_rows = [], [], [], []
    for job in lock['jobs']:
        folder = run / job['name']; result = read(folder / 'RESULTS.json')
        assert result['status'] == 'complete'
        preparation = result['preparation']; initial = preparation['fresh_preparation_s']
        expected = {(tau, batch, knob) for tau in lock['taus'] for batch in lock['batches']
                    for knob in (lock['top_c'] if job['method']=='ours' else lock['expansion_search'] if job['method']=='semhash' else [job['parameter']])}
        actual = {(c['tau'], c['batch'], c['knob']) for c in result['configs']}
        assert expected == actual and len(actual) == len(result['configs'])
        rss = [json.loads(line) for line in (folder / 'RSS.jsonl').read_text().splitlines()]
        owners = {int(pid) for s in rss for pid in s['processes']}
        gpu_peak = 0; foreign = set()
        for line in (folder / 'GPU.jsonl').read_text().splitlines():
            total = 0
            for process in json.loads(line)['processes'].splitlines():
                fields = [x.strip() for x in process.split(',')]
                if len(fields)!=3 or fields[0]!=lock['gpu_uuid']: continue
                pid = int(fields[1])
                if pid not in owners: foreign.add(pid)
                else: total += int(fields[2].split()[0]) * 1024**2
            gpu_peak = max(gpu_peak, total)
        costs.append(dict(job=job['name'], method=job['method'], index_parameter=job['parameter'],
            fresh_preparation_s=initial, host_load_s=preparation['host_data_load_s'],
            constructor_s=preparation['constructor_wall_s'],
            index_write_s=preparation.get('index_write_s', preparation.get('index_save_s')),
            index_reload_s=preparation.get('index_load_and_upload_s'),
            cpu_sample_peak_bytes=max(s['rss_bytes'] for s in rss), gpu_sample_peak_bytes=gpu_peak,
            foreign_gpu_pids=','.join(map(str, sorted(foreign)))))
        for c in result['configs']:
            if c['status']=='insufficient_memory':
                assert not c['trials'] and not c['memory_preflight']['fits']
                skipped.append(dict(job=job['name'], tau=c['tau'], batch=c['batch'], K=c['knob'],
                    max_combined_cluster=c['memory_preflight']['max_combined_cluster'],
                    required_bytes=c['memory_preflight']['required_bytes'], free_bytes=c['memory_preflight']['free_bytes']))
                continue
            assert c['status']=='complete' and len(c['trials']) == lock['warmups'] + lock['repeats']
            assert [t['rep'] for t in c['trials']] == list(range(-lock['warmups'], lock['repeats']))
            ti = lock['taus'].index(c['tau']); truth = gt['truth'][:c['batch'], ti]
            for t in c['trials']:
                p = folder / t['flags_file']; assert sha_file(p) == t['flags_sha256']
                with gzip.open(p, 'rt') as f: flags_rows = list(csv.DictReader(f))
                assert len(flags_rows) == c['batch']
                assert np.array_equal([int(r['query_original_id']) for r in flags_rows], qids[:c['batch']])
                assert np.array_equal([int(r['reference']) for r in flags_rows], truth)
                pred = np.array([bool(int(r['delete'])) for r in flags_rows])
                m = metrics(pred, truth)
                for key in m: assert m[key] == t[key], (job['name'], key)
                assert t['seconds'] > 0 and np.isclose(t['qps'], c['batch']/t['seconds'])
                assert t['warmup'] == (t['rep'] < 0)
                if job['method']=='semhash': assert t['audit']['same_graph_original_flags_equal']
                audit_rows.append(dict(job=job['name'], tau=c['tau'], batch=c['batch'], knob=c['knob'], rep=t['rep'], passed=True))
            measured = [t for t in c['trials'] if not t['warmup']]
            times = [t['seconds'] for t in measured]
            assert np.isclose(c['median_s'], np.median(times))
            assert np.isclose(c['q1_s'], np.quantile(times,.25)) and np.isclose(c['q3_s'], np.quantile(times,.75))
            r = dict(job=job['name'], method=job['method'], index_parameter=job['parameter'],
                tau=c['tau'], batch=c['batch'], knob=c['knob'], median_s=c['median_s'], q1_s=c['q1_s'], q3_s=c['q3_s'],
                qps=c['qps'], recall=c['recall'], recall_min=c['recall_min'], recall_max=c['recall_max'],
                precision_min=c['precision_min'], precision_gate_pass=c['precision_gate_pass'],
                positive_count=int(truth.sum()), positive_fraction=float(truth.mean()),
                touched_clusters=c.get('workload', {}).get('touched_clusters'),
                fresh_preparation_s=initial, foreign_gpu_process_observed=bool(foreign))
            for n in [1, 10, 100, 1000]: r[f'initial_plus_{n}_batches_s'] = initial + n*c['median_s']
            rows.append(r)
    assert len(rows) + len(skipped) == lock['configs_upper_bound']
    table(run / 'CONFIGURATIONS.csv', rows); table(run / 'MEMORY_COST.csv', costs)
    table(run / 'SKIPPED.csv', skipped); table(run / 'TRIAL_AUDIT.csv', audit_rows)
    table(run / 'BELOW_PRECISION_GATE.csv', [r for r in rows if not r['precision_gate_pass']])
    targets = []
    for tau in lock['taus']:
        for batch in lock['batches']:
            for method in ['ours','semhash','semdedup']:
                for target in [.9,.95,.99]:
                    options = [r for r in rows if r['tau']==tau and r['batch']==batch and r['method']==method
                               and r['precision_gate_pass'] and r['recall_min'] is not None and r['recall_min']>=target
                               and not r['foreign_gpu_process_observed']]
                    best = min(options, key=lambda r:r['median_s']) if options else None
                    targets.append(dict(tau=tau,batch=batch,method=method,target=target,status='measured' if best else 'not_reached',
                        job=best['job'] if best else None, knob=best['knob'] if best else None,
                        qps=best['qps'] if best else None, recall=best['recall_min'] if best else None,
                        precision=best['precision_min'] if best else None))
        fig, axes = plt.subplots(1, 3, figsize=(17, 5))
        series = [('ours',None,'Ours','#0072B2'), ('semdedup',None,'SemDeDup (cached S)','#CC79A7'),
                  ('semhash',4,'SemHash skip exact (M=4, CPU)','#009E73'),
                  ('semhash',8,'SemHash skip exact (M=8, CPU)','#E69F00'),
                  ('semhash',16,'SemHash skip exact (M=16, CPU)','#56B4E9')]
        for ax, batch in zip(axes, lock['batches']):
            for method, parameter, label, color in series:
                rr = [r for r in rows if r['tau']==tau and r['batch']==batch and r['method']==method
                      and (parameter is None or r['index_parameter']==parameter) and r['precision_gate_pass'] and r['recall'] is not None]
                rr.sort(key=lambda r:r['knob'], reverse=method=='semdedup')
                if not rr: continue
                y = np.array([r['qps'] for r in rr])
                low = y - np.array([batch/r['q3_s'] for r in rr]); high = np.array([batch/r['q1_s'] for r in rr])-y
                ax.errorbar([r['recall'] for r in rr], y, yerr=[low,high], color=color, marker='o', markersize=4, capsize=2, label=label)
            ax.set_title(f'LAION image | S=900K | Q={batch:,} | tau={tau:.2f}')
            ax.set_yscale('log'); ax.yaxis.set_major_locator(LogLocator(base=10)); ax.yaxis.set_major_formatter(LogFormatterMathtext())
            ax.set_xlabel('Query-level duplicate recall'); ax.set_ylabel('QPS'); ax.set_xlim(0,1.02); ax.grid(alpha=.2)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', ncol=3)
        fig.text(.5,.015,'Measured points; time IQR; host Q to host flags; preparation separate; precision >=99.9%. Each tau timed independently.',ha='center',fontsize=9)
        fig.tight_layout(rect=[0,.05,1,.84]); fig.savefig(run/f'QPS_RECALL_tau{int(round(tau*100))}.png',dpi=160); plt.close(fig)
    table(run / 'BEST_TARGETS.csv', targets)
    write_json(run / 'FINAL_AUDIT.json', dict(status='passed', configs=len(rows), skipped=len(skipped),
        trials=len(audit_rows), all_flags_and_metrics_verified=True,
        foreign_gpu_pids={r['job']:r['foreign_gpu_pids'] for r in costs if r['foreign_gpu_pids']},
        note='RSS includes build and correctness checks, including native SemHash; GPU memory sampled every 5s; no interpolation/extrapolation'))
    (run/'RESULTS_SUMMARY.md').write_text('# LAION 双阈值结果\n\n'
        f'完成{len(rows)}个配置，显存不足跳过{len(skipped)}个配置，逐条核验{len(audit_rows)}次调用。\n\n'
        '两档阈值分别见QPS_RECALL_tau85.png、QPS_RECALL_tau90.png。原始实测点按搜索参数顺序连接，未平滑或补点。\n\n'
        'CONFIGURATIONS.csv记录时间/IQR/质量及初始加多批成本；BEST_TARGETS.csv取所有正式重复均达召回目标、精确率达标且未观察到同卡外部进程的最快配置。\n\n'
        'MEMORY_COST.csv内存峰值包含构建与正确性检查，SemHash含同图原版核验；CPU与GPU硬件不同，均单独披露。\n\n'
        'S内重复及Q内重复均保留，Q不插入S。两个阈值共享索引，但完整查询分别测量。成本列按独立部署该阈值统计初始准备，不重复归入每批QPS。\n\n'
        '该随机图片向量划分的编码器具体来源尚未证实，阈值语义未经人工图像标注。重复运行同一批用于计时，不能当作独立数据抽样置信区间。\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run',type=Path,required=True)
    main(p.parse_args().run.resolve())
