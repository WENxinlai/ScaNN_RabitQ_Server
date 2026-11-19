"""Read-only result audit and final tables; does not launch new evaluations."""
import csv
from datetime import datetime
import json
import math
import statistics
from zoneinfo import ZoneInfo

from .common import ROOT, RUN, METHODS, DATASETS, dump, digest


def main():
    lock = json.loads((RUN/'LOCK.json').read_text())
    progress = json.loads((RUN/'PROGRESS.json').read_text())
    data = json.loads((RUN/'DATA.json').read_text())
    summary = json.loads((RUN/'SUMMARY.json').read_text())
    assert progress['status'] == 'complete' and progress['formal_completed'] == 54
    for name, expected in lock['source_sha256'].items():
        assert digest(ROOT/name) == expected, name
    checked = []
    for ds in DATASETS:
        for method in METHODS:
            trials = []
            for rep in range(3):
                path = RUN/'jobs'/f'{ds}_{method}_rep{rep}.json'
                monitor = path.with_name(path.stem+'_MONITOR.json')
                t, m = json.loads(path.read_text()), json.loads(monitor.read_text())
                assert t['status'] == 'complete' and t['validity_passed'] and not t['smoke']
                assert t['method'] == method and t['dataset'] == ds and t['repeat'] == rep
                assert t['index_rows'] == 1000000 and t['data'] == data[ds]
                assert t['cpus'] == lock['cpus']
                assert m['exit_code'] == 0 and m['exclusive'] and not m['external_gpu_pids']
                if method not in ['scann', 'semhash']:
                    assert m['gpu_uuid'] == lock['gpu_uuid'] == t['cuda_visible_devices']
                    assert m['samples'] and all(not s['external_gpu_pids'] for s in m['samples'])
                assert 0 < t['native_build_s'] <= t['host_to_ready_s']
                params = t['params']
                if method.startswith('ivf_'):
                    assert params['n_lists'] == 2000
                    assert params['kmeans_n_iters'] == (300 if method=='ivf_flat' else 20)
                if method == 'ivf_pq':
                    assert params['pq_bits']==8 and params['pq_dim']=={'SIFT':128,'T2I':256,'LAION':512}[ds]
                if method == 'ivf_rabitq':
                    assert params['bits_per_dim']==8 and params['max_train_points_per_cluster']==256
                if method == 'semhash':
                    assert params['connectivity']==16 and params['expansion_add']==128
                if method == 'scann':
                    assert params['num_leaves']==2000 and params['training_sample_size']==1000000
                if method == 'nemo':
                    assert params['n_clusters']==2000 and params['max_iter']==300
                trials.append(t)
                checked.append(dict(file=str(path.relative_to(RUN)), sha256=digest(path),
                                    monitor_sha256=digest(monitor)))
            row = next(r for r in summary if r['dataset']==ds and r['method']==method)
            assert row['completed'] == 3
            for key in ['native_build_s','host_to_ready_s']:
                values = [t[key] for t in trials]
                assert row[key+'_trials'] == values
                for label, fn in [('mean',statistics.mean),('std',statistics.stdev),('median',statistics.median)]:
                    assert math.isclose(row[key+'_'+label], fn(values), rel_tol=1e-12)

    names = dict(ivf_flat='cuVS IVF-Flat',ivf_pq='cuVS IVF-PQ',ivf_rabitq='cuVS IVF-RaBitQ',
                 scann='ScaNN CPU',semhash='SemHash CPU')
    table = ['# 三数据集索引构建时间汇总', '',
        '54/54 次正式构建完成并通过结果审计。每项三次独立 fresh build，单位秒。GPU方法使用单张V100；CPU方法限定8逻辑核。', '',
        '## ANN 索引原生构建时间', '',
        '新测量为原生构建调用的均值 ± 样本标准差；不含原始文件读取、共同归一化、初始H2D和结果审计。GPU输入已经就绪，CPU方法使用主存输入。', '',
        '| 方法 | SIFT 1M | T2I 1M | LAION 1M |', '|---|---:|---:|---:|']
    historical = {
        'Ours（历史）':[9.554,10.663,24.180],
        'CAGRA（历史）':[25.462,26.302,24.936],
        'GGNN（历史）':[13.913,39.402,98.838],
        'Jasper（历史）':[2.523,7.494,21.194],
    }
    history_sources = [ROOT/'V100/anns_bang/REPORT.md',ROOT/'V100/similarity_join_analysis/20261030_jasper/REPORT.md']
    history_text = '\n'.join(p.read_text() for p in history_sources)
    for name, values in historical.items():
        assert all(f'{v:.3f}' in history_text for v in values)
        table.append('| '+name+' | '+' | '.join(f'{v:.3f}' for v in values)+' |')
    for method, name in names.items():
        values=[]
        for ds in DATASETS:
            row=next(r for r in summary if r['dataset']==ds and r['method']==method)
            values.append(f"{row['native_build_s_mean']:.3f} ± {row['native_build_s_std']:.3f}")
        table.append('| '+name+' | '+' | '.join(values)+' |')
    table += ['', '历史四方法为已归档均值，本轮未重测。来源：`V100/anns_bang/REPORT.md`、`V100/similarity_join_analysis/20261030_jasper/REPORT.md`。', '',
        '## NeMo 去重准备时间（单列）', '',
        '| 阶段 | SIFT 1M | T2I 1M | LAION 1M |', '|---|---:|---:|---:|']
    for key, label in [('native_build_s','官方聚类工作流'),('host_to_ready_s','CPU embedding到分区/路由器准备完成')]:
        values=[]
        for ds in DATASETS:
            row=next(r for r in summary if r['dataset']==ds and r['method']=='nemo')
            values.append(f"{row[key+'_mean']:.3f} ± {row[key+'_std']:.3f}")
        table.append('| '+label+' | '+' | '.join(values)+' |')
    table += ['', 'NeMo包含官方工作流内部读写和actor管理；准备总时间另包含输入序列化与静态分区布局。不包含pairwise去重、embedding生成或外部Ray集群启动。冷启动成本保留在各次JSON的cold_host_to_ready_s。', '',
        '## 结论及限制', '',
        '- 固定本轮配置下，cuVS IVF-RaBitQ构建最快，IVF-PQ也快于Ours历史构建。Ours在SIFT/T2I快于本轮IVF-Flat，LAION慢于IVF-Flat；三个数据集均快于本轮ScaNN CPU与SemHash CPU。',
        '- IVF-Flat为全量训练/最多300轮；IVF-PQ为50%训练/20轮；IVF-RaBitQ为每簇最多256训练样本/20轮。训练工作量、编码和硬件不同；本轮没有匹配Recall，不能据此下等质量算法优劣结论。',
        '- ScaNN CPU在LAION上的标准差约29秒，SemHash CPU在T2I/LAION也有较明显波动；保留全部三次及中位数，不删除较慢测量。GPU监测没有记录到同卡外部进程，不代表服务器CPU负载恒定。',
        '- 需要包含初始传输/记录准备的比较，使用REPORT.md及SUMMARY.csv中的host_to_ready_s列；不可将这些值与GPU常驻输入构建时间混合。',
        '- 全部原始值、均值、标准差和中位数见SUMMARY.json/CSV；本次没有新增性能运行。']
    (RUN/'COMPARISON.md').write_text('\n'.join(table)+'\n')
    finish = datetime.fromtimestamp(progress['updated_unix'],ZoneInfo('Asia/Shanghai')).isoformat()
    dump(RUN/'FINAL_AUDIT.json', dict(status='passed',formal_trials=54,groups=18,repeats_per_group=3,
        finish_time_shanghai=finish,all_valid=True,source_lock_matches=True,
        monitor_scope='No external GPU PIDs observed in polling; CPU co-tenancy not excluded',
        original_results=checked,historical_sources={str(p.relative_to(ROOT)):digest(p) for p in history_sources}))
    print('54 trials audited; completed at',finish)


if __name__=='__main__':
    main()
