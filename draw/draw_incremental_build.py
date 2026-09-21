"""Validate and report the confirmed LAION incremental-build paired experiment."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def frontier(rows):
    best = []
    qps = -1
    for r in sorted(rows, key=lambda r:(r['recall_at_10'], r['qps']), reverse=True):
        if r['qps'] > qps:
            best.append(r); qps = r['qps']
    return sorted(best, key=lambda r:r['recall_at_10'])


def plot_qps(series, path, title):
    fig, axes=plt.subplots(1, 2, figsize=(13, 5))
    for ax, batch in zip(axes, [1000, 10000]):
        shown=[]
        for label, item in series.items():
            pts=frontier([x for x in item['measurements'] if x['batch_size']==batch])
            xs=[p['recall_at_10'] for p in pts]; ys=[p['qps'] for p in pts]
            ax.plot(xs, ys, '-o', markersize=3, label=label,
                    color={'Previous':'tab:gray','Ours':'tab:blue','CAGRA':'tab:orange','GGNN':'tab:green'}[label])
            shown += [p['qps'] for p in pts if .85<=p['recall_at_10']<=.99]
            for boundary in [.85, .99]:
                if xs and min(xs)<=boundary<=max(xs):
                    shown.append(float(np.interp(boundary, xs, ys)))
        ax.set(xlabel='recall@10', ylabel='QPS', title=f'LAION 1M, batch={batch}',
               xlim=(.85,.99), ylim=(0,max(shown)*1.08))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value,pos:f'{value/1000:g}k'))
        ax.grid(alpha=.25); ax.legend()
    fig.suptitle(title, fontsize=11); fig.tight_layout()
    fig.savefig(path, dpi=160); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('input',type=Path)
    a=parser.parse_args(); folder=a.input.parent
    r=json.loads(a.input.read_text())
    assert r['status']=='complete' and r['reference_backend']=='cuda_batched'
    assert r['ground_truth']['base_shape']==[1000000,512]
    assert r['ground_truth']['metric']=='cosine_normalized_ip'
    for f, digest in r['source_sha256'].items():
        assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==digest, f
    history=json.loads(Path(r['source_run']).read_text())
    assert hashlib.sha256(Path(r['source_run']).read_bytes()).hexdigest()==r['source_run_sha256']
    methods=r['methods']; old=methods['cuda_batched']; new=methods['cuda_incremental']
    baseline={(p['batch_size'],p['top_c']):p for p in old['measurements']}
    differences=[]
    timing_cv={}
    for name, item in methods.items():
        assert len(item['builds'])==3 and len(item['measurements'])==88
        assert math.isclose(item['build_mean_s'], st.mean(b['seconds'] for b in item['builds']))
        cv=[]
        for b in item['builds']:
            assert b['seconds']>0 and math.isfinite(b['seconds'])
            assert b['seconds'] >= sum(b['details'][k] for k in ['partition_s','quantize_s','layout_s'])
        for batch in [1000,10000]:
            measured=[p['top_c'] for p in item['measurements'] if p['batch_size']==batch]
            expected={p['params']['top_c'] for p in history['measurements'] if p['batch_size']==batch}
            assert len(measured)==len(set(measured)) and set(measured)==expected
        for p in item['measurements']:
            assert p['valid'] and p['invalid_ids']==p['duplicate_ids']==0
            assert 0<=p['recall_at_10']<=1 and math.isfinite(p['qps']) and p['seconds']>0
            assert math.isclose(p['qps'],p['batch_size']/p['seconds'],rel_tol=1e-9)
            pre=p['preprocess_group_seconds']; pipe=p['pipeline_group_seconds']
            assert len(pre)==len(pipe)==3 and min(pre+pipe)>0
            assert math.isclose(st.mean(pre)+st.mean(pipe),p['seconds'],rel_tol=1e-9)
            cv.append(st.stdev(pipe)/st.mean(pipe))
            if name=='cuda_incremental':
                q=baseline[p['batch_size'],p['top_c']]
                differences.append(dict(batch=p['batch_size'],top_c=p['top_c'],
                    old_recall=q['recall_at_10'],recall=p['recall_at_10'],
                    recall_delta=p['recall_at_10']-q['recall_at_10'],old_qps=q['qps'],qps=p['qps'],
                    qps_ratio=p['qps']/q['qps']))
        timing_cv[name]=dict(points_over_20pct=sum(x>.2 for x in cv),max_cv=max(cv))
    graphs={name.upper():json.loads((ROOT/f'V100/anns_confirmed/LAION/run_20260914_recovery/{name}.json').read_text())
            for name in ['cagra','ggnn']}
    for graph in graphs.values():
        assert graph['base_sha256']==r['ground_truth']['base_sha256']
        assert graph['query_sha256']==r['ground_truth']['query_sha256']
    diagnosis=json.loads((folder/'LAION_incremental_diagnosis.json').read_text())
    assert diagnosis['status']=='complete' and len(diagnosis['iterations'])==100
    for f, digest in diagnosis['source_sha256'].items():
        assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==digest, f
    with (folder/'LAION_INCREMENTAL_QUERY_COMPARISON.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(differences[0]),lineterminator='\n')
        writer.writeheader(); writer.writerows(differences)
    plot_qps({'Previous':old,'Ours':new}, folder/'LAION_INCREMENTAL_QPS_RECALL.png',
             'Ours: incremental; Previous: batched. Same-GPU paired runs, Sep 20')
    plot_qps({'Ours':new,**graphs}, folder/'LAION_INCREMENTAL_QPS_RECALL_BASELINES.png',
             'Ours: incremental, Sep 20; CAGRA/GGNN: historical Sep 14')
    series={'Previous':old,'Ours':new,**graphs}
    fig,ax=plt.subplots(figsize=(8,4))
    means=[st.mean(b['seconds'] for b in item['builds']) for item in series.values()]
    sds=[st.stdev(b['seconds'] for b in item['builds']) for item in series.values()]
    ax.bar(list(series),means,yerr=sds,capsize=4,color=['tab:gray','tab:blue','tab:orange','tab:green'])
    for i,(mean,sd) in enumerate(zip(means,sds)):
        ax.text(i,mean+sd+1,f'{mean:.2f}s',ha='center')
    ax.set(ylabel='Build time (s)',ylim=(0,max(means)*1.2),title='LAION 1M; graph build times: historical Sep 14')
    fig.tight_layout();fig.savefig(folder/'LAION_INCREMENTAL_BUILD_TIME.png',dpi=160);plt.close(fig)
    lines=['# LAION 1M 增量建索引验证','',
           f'**结论：新版完整构建 {new["build_mean_s"]:.3f}s，旧版 {old["build_mean_s"]:.3f}s，'
           f'耗时减少 {100*(1-new["build_mean_s"]/old["build_mean_s"]):.1f}%。'
           f'相对历史 CAGRA {means[2]:.3f}s，'
           + (f'仍慢 {new["build_mean_s"]-means[2]:.3f}s，尚未达到构建更快的目标。**'
              if new['build_mean_s']>=means[2] else '构建均值更短；图方法未在本轮复测。**'), '',
           'GPU1 上顺序运行旧 batched 与 incremental，各3次完整构建；第三次索引用于独立query前1000/10000条。cosine GT、全部历史top_c、预热2次和3×3查询计时保持不变。',
           '构建包含缓存分配/初始化、聚类、量化、重排；排除读取、归一化/初始H2D、GT及JIT。共享服务器未锁时钟，顺序计时的接近差异不能直接认定显著。','',
           '|方法|完整构建均值±样本SD(s)|聚类(s)|量化(s)|重排(s)|峰值allocated GiB|',
           '|---|---:|---:|---:|---:|---:|']
    for name,item in [('Previous (batched)',old),('Ours (incremental)',new)]:
        vals=[st.mean(b['details'][k] for b in item['builds']) for k in ['partition_s','quantize_s','layout_s']]
        lines.append(f'|{name}|{item["build_mean_s"]:.3f} ± {st.stdev(b["seconds"] for b in item["builds"]):.3f}|'+
                     '|'.join(f'{v:.3f}' for v in vals)+f'|{max(b["peak_allocated_bytes"] for b in item["builds"])/2**30:.3f}|')
    lines+=['',f'新/旧构建加速比：{old["build_mean_s"]/new["build_mean_s"]:.3f}×。',
            f'CAGRA/GGNN历史均值：{means[2]:.3f}/{means[3]:.3f}s；本轮未重跑图方法。','',
            '## 查询逐预算回归','',
            '|Batch|Recall变化范围（绝对值）|QPS比值中位数|最低QPS比值|旧/新最大Recall|',
            '|---:|---:|---:|---:|---:|']
    for batch in [1000,10000]:
        rows=[x for x in differences if x['batch']==batch]
        lines.append(f'|{batch}|{min(x["recall_delta"] for x in rows):+.6f} … {max(x["recall_delta"] for x in rows):+.6f}|'
                     f'{st.median(x["qps_ratio"] for x in rows):.4f}|{min(x["qps_ratio"] for x in rows):.4f}|'
                     f'{max(x["old_recall"] for x in rows):.6f}/{max(x["recall"] for x in rows):.6f}|')
    lines+=['','以下选取满足Recall阈值的最快**实测**点，同时给出实际Recall；不使用插值，也不视作严格等召回。','',
            '|Batch|Recall阈值|旧QPS (实际Recall)|新QPS (实际Recall)|新/旧QPS|',
            '|---:|---:|---:|---:|---:|']
    for batch in [1000,10000]:
        for target in [.85,.90,.95,.97,.98]:
            chosen=[max((p for p in item['measurements'] if p['batch_size']==batch and p['recall_at_10']>=target),
                        key=lambda p:p['qps'],default=None) for item in [old,new]]
            if all(chosen):
                p,q=chosen
                lines.append(f'|{batch}|{target:.2f}|{p["qps"]:.0f} ({p["recall_at_10"]:.5f})|'
                             f'{q["qps"]:.0f} ({q["recall_at_10"]:.5f})|{q["qps"]/p["qps"]:.4f}|')
    lines+=['','计时波动（pipeline三组的样本CV）：`'+json.dumps(timing_cv)+'`。',
            '逐位搜索状态比较对象为旧batched，记录在原始JSON。增量实现允许舍入差异，最终查询曲线与逐预算数据共同评估。',
            'codes/scales/norms的逐元素差异是在各自重排顺序下比较，包含原始ID顺序变化；不能直接解释为对应原样本的量化误差。',
            '曲线总体接近，但存在小幅Recall下降和阈值吞吐下降，当前不宣称严格无回退，默认后端保持原样。',
            '数据/源码哈希、预算覆盖、6次构建及176个查询点的ID和计时算术检查见 `LAION_INCREMENTAL_VALIDATION.json`；检查通过不等于性能验收通过。',
            '图：`LAION_INCREMENTAL_QPS_RECALL.png`（优化前后）、`LAION_INCREMENTAL_QPS_RECALL_BASELINES.png`（历史图方法）、`LAION_INCREMENTAL_BUILD_TIME.png`。']
    iterations=diagnosis['iterations']
    lines+=['','## 独立百轮数值诊断','',
            f'Cholesky回退次数：{diagnosis["fallbacks"]}；7个检查点中最大中心绝对误差 '
            f'{max(x.get("center_max_error",0) for x in iterations):.3e}，最大抽样FP64相对残差 '
            f'{max(x.get("max_sampled_fp64_relative_residual",0) for x in iterations):.3e}。这些是有限检查范围的观测值。',
            '诊断包含同步和额外验证，不能直接代替正式构建时间。','',
            '|轮次|Assignment均值(s)|Update均值(s)|平均求解簇数|',
            '|---|---:|---:|---:|']
    for start in range(0,100,20):
        part=iterations[start:start+20]
        lines.append(f'|{start+1}–{start+20}|{st.mean(x["assignment_s"] for x in part):.4f}|'
                     f'{st.mean(x["update_s"] for x in part):.4f}|{st.mean(x["solved_clusters"] for x in part):.1f}|')
    (folder/'LAION_INCREMENTAL_REPORT.md').write_text('\n'.join(lines)+'\n')
    (folder/'LAION_INCREMENTAL_VALIDATION.json').write_text(json.dumps(dict(
        status='passed_data_and_arithmetic_checks',builds=6,query_points=176,source_hashes_match=True,
        historical_gt_and_budget_match=True,timing_variability=timing_cv,
        input_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest()),indent=2)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':main()
