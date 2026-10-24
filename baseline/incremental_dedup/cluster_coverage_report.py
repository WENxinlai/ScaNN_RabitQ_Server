"""Audit and report exact candidate coverage; never interpret diagnostic time as QPS."""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np

from baseline.incremental_dedup.cluster_coverage import CLUSTERS, DATA_RUNS, table
from baseline.incremental_dedup.common import ROOT, sha_file, write_json


def progress(run):
    state=json.loads((run/'STATUS.json').read_text())
    lines=['# 单簇候选覆盖率诊断进度','',f"状态：{state['status']}；当前数据集：{state.get('current')}。",'']
    completed=0
    for dataset in DATA_RUNS:
        p=run/dataset/'RESULTS.json'
        record=json.loads(p.read_text()) if p.exists() else {'configs':[]}
        for c in record['configs']:
            if c['status']=='complete':
                completed+=1
                lines.append(f"- {dataset} K={c['n_clusters']}: {c['covered']}/{c['positives']}，单簇覆盖率 {c['coverage']:.2%}；潜在Q-Q误删 {c['negative_QQ_false_delete']}。")
    lines+=['',f'完成 {completed}/15 个配置。诊断耗时不作为QPS；每配置仅一次官方聚类。','']
    (run/'PROGRESS.md').write_text('\n'.join(lines))
    return state


def report(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    state=progress(run);assert state['status']=='complete'
    summaries=[];audits=[]
    for dataset in DATA_RUNS:
        record=json.loads((run/dataset/'RESULTS.json').read_text())
        assert record['status']=='complete'
        assert [c['n_clusters'] for c in record['configs']]==CLUSTERS
        data=json.loads(Path(record['data_manifest']).read_text())
        assert sha_file(record['data_manifest'])==record['data_manifest_sha256']
        cache=Path(data['cache']);base=np.load(data['base_path'],mmap_mode='r');q=np.load(cache/'query.npy');ids=np.load(cache/'query_ids.npy')
        ref=np.load(cache/'reference.npz');truth=ref['truth'];tau=record['tau']
        assert sha_file(cache/'reference.npz')==record['reference_sha256']
        for c in record['configs']:
            k=c['n_clusters'];folder=run/dataset/f'k{k}'
            part=json.loads((folder/'PARTITIONS.json').read_text());labels=np.load(part['cache_labels'])
            assert sha_file(part['cache_labels'])==part['labels_sha256']
            sl,ql=labels['base'],labels['query'];assert np.array_equal(labels['query_ids'],ids)
            rows=list(csv.DictReader((folder/'QUERIES.csv').open()))
            assert len(rows)==10000 and sha_file(folder/'QUERIES.csv')==c['queries_sha256']
            assert np.array_equal([int(x['query_row_id']) for x in rows],ids)
            assert np.array_equal([int(x['cluster']) for x in rows],ql)
            assert np.array_equal([int(x['reference_positive']) for x in rows],truth)
            scores=np.array([float(x['cluster_S_score']) for x in rows])
            witness=np.array([int(x['cluster_S_witness']) for x in rows])
            hit=scores>=tau;assert np.array_equal(hit,[bool(int(x['covered'])) for x in rows])
            assert not (hit & ~truth).any()
            valid=witness>=0
            exact=np.einsum('ij,ij->i',base[witness[valid]].astype('f8'),q[valid].astype('f8'))
            assert np.max(abs(exact-scores[valid]),initial=0)<1e-5
            assert np.array_equal(exact>=tau,hit[valid])
            assert np.array_equal(sl[witness[valid]],ql[valid])
            counts=np.bincount(sl,minlength=k)[ql]
            assert np.array_equal(counts,[int(x['historical_candidates']) for x in rows])
            assert c['covered']==int(hit.sum()) and c['positives']==int(truth.sum())
            assert c['coverage']==hit.sum()/truth.sum()
            assert c['missed']==c['positive_empty_S_cluster']+c['positive_nonempty_cluster_miss']
            qq=np.array([float(x['earlier_Q_score']) for x in rows])>=tau
            assert c['negative_QQ_false_delete']==int((qq & ~truth).sum())
            assert c['positive_only_QQ_hit']==int((qq & truth & ~hit).sum())
            # Verify all nonempty earlier-Q witnesses independently with CPU FP64.
            qw=np.array([int(x['earlier_Q_witness_row']) for x in rows]);validq=qw>=0
            positions=np.searchsorted(ids,qw[validq]);assert np.array_equal(ids[positions],qw[validq])
            assert np.all(qw[validq]<ids[validq]) and np.array_equal(ql[positions],ql[validq])
            qscore=np.einsum('ij,ij->i',q[positions].astype('f8'),q[validq].astype('f8'))
            expected=np.array([float(x['earlier_Q_score']) for x in rows])[validq]
            assert np.max(abs(qscore-expected),initial=0)<1e-5
            assert np.array_equal(qscore>=tau,qq[validq])
            global_same=sl[ref['witness']]==ql
            assert c['rescued_by_other_S_match']==int((hit & ~global_same).sum())
            clusters=list(csv.DictReader((folder/'CLUSTERS.csv').open()))
            assert sum(int(x['history_rows']) for x in clusters)==1000000
            assert sum(int(x['query_rows']) for x in clusters)==10000
            summaries.append(dict(dataset=dataset,**{key:c[key] for key in [
                'n_clusters','queries','positives','covered','coverage','missed','positive_empty_S_cluster',
                'positive_nonempty_cluster_miss','global_top1_same_cluster','rescued_by_other_S_match',
                'negative_QQ_false_delete','positive_only_QQ_hit','mean_history_candidates',
                'exact_cross_comparisons','joint_cluster_square_work']}))
            combined_tp=c['covered']+c['positive_only_QQ_hit']
            combined_fp=c['negative_QQ_false_delete']
            summaries[-1]['potential_joint_rule_recall']=combined_tp/c['positives']
            summaries[-1]['potential_joint_rule_precision']=combined_tp/(combined_tp+combined_fp) if combined_tp+combined_fp else None
            audits.append(dict(dataset=dataset,n_clusters=k,rows=len(rows),status='passed',
                query_sha256=sha_file(folder/'QUERIES.csv'),cpu_fp64_all_S_witnesses=True,cpu_fp64_all_Q_witnesses=True))
    table(run/'SUMMARY.csv',summaries);table(run/'AUDIT.csv',audits)
    fig,axes=plt.subplots(1,2,figsize=(12,4.7))
    for dataset in DATA_RUNS:
        rows=[r for r in summaries if r['dataset']==dataset]
        axes[0].plot(CLUSTERS,[r['coverage'] for r in rows],marker='o',label=dataset)
        axes[1].plot(CLUSTERS,[r['negative_QQ_false_delete']/(r['queries']-r['positives']) for r in rows],marker='o',label=dataset)
    for ax in axes:
        ax.set_xscale('log',base=2);ax.set_xticks(CLUSTERS,labels=[str(k) for k in CLUSTERS])
        ax.set_xlabel('Number of clusters');ax.set_ylim(-.02,1.02);ax.grid(alpha=.25);ax.legend()
    axes[0].set_ylabel('Single-cluster coverage of positive queries')
    axes[1].set_ylabel('Potential Q-Q false deletions / negative queries')
    fig.suptitle('Official NeMo S+Q clustering | S=1M, Q=10K | exact diagnostic, one partition per configuration')
    fig.tight_layout();fig.savefig(run/'CLUSTER_COVERAGE.png',dpi=180);plt.close(fig)
    lines=['# NeMo 单簇候选覆盖率诊断','',
        '使用官方NeMo 1.3.0 KMeans阶段对S∪Q聚类，每个数据集S=1M、原始Q=10000，K=500/1000/2000/4000/8000，每配置一次。',
        'LAION/T2I沿用原始Q评测ID，SIFT使用全部10000条；tau固定.35/.55/.95。历史不删除、Q不插入S。',
        '同簇中存在任意达标历史样本即覆盖。穷举簇内全部S，使用原始归一化FP32向量、关闭TF32；距阈值1e-4以内用FP64重算。分母为完整S参考正例数。',
        '覆盖率是该次固定分簇下Q→S方法的候选范围限制；既不是全局算法上限，也不是S-only静态适配版的测量结果。',
        '另按source/id历史优先顺序，穷举较早Q，诊断潜在Q-Q误删。该结果是规则推演，未运行或计时完整官方pairwise流程。','',
        '|数据|簇数|覆盖/正例|单簇覆盖率|正例落入无S簇|正例在有S簇仍无匹配|全库top1在簇外但其他S达标|潜在Q-Q误删|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        lines.append(f"|{r['dataset']}|{r['n_clusters']}|{r['covered']}/{r['positives']}|{r['coverage']:.2%}|{r['positive_empty_S_cluster']}|{r['positive_nonempty_cluster_miss']}|{r['rescued_by_other_S_match']}|{r['negative_QQ_false_delete']}|")
    lines+=['','## 加入较早Q判定的规则推演','',
        '以下为同一分区上按S和较早Q取最大分的判定推演，使用原始向量和阈值附近FP64；未运行完整官方pairwise，不称为其正式实测指标。',
        '|数据|簇数|推演删除召回率|推演删除精确率|','|---|---:|---:|---:|']
    for r in summaries:
        prec='N/A' if r['potential_joint_rule_precision'] is None else f"{r['potential_joint_rule_precision']:.2%}"
        lines.append(f"|{r['dataset']}|{r['n_clusters']}|{r['potential_joint_rule_recall']:.2%}|{prec}|")
    lines+=['','## 解释边界','',
        '- 低覆盖来自分簇候选范围；簇内已穷举S，未使用ANN候选或top-k截断。',
        '- 固定S-only索引需要重新拟合分区并为Q分簇，本轮结果不能直接作为其召回率。',
        '- 全库top1不在同簇仍可能被其他达标S覆盖；该情况独立统计。',
        '- Q-Q命中可能误删参考负例，也可能让簇内未覆盖的参考正例被删除；这些都不代表找到历史匹配。',
        '- 单次聚类受随机性和分区变化影响，未估计置信区间；K之间覆盖率不要求单调。',
        '- 诊断耗时只用于任务进度，不生成QPS或速度倍率。旧正式结果保持原样。',
        '- 完整S标签复用且校验哈希；簇内32条CPU FP64穷举抽查，以及全部落盘S/Q witness的CPU FP64核验通过。',
        '- 大向量和1M标签数组仅在忽略缓存；每簇统计、逐Q证据、源码和分区文件哈希纳入结果。','']
    (run/'REPORT.md').write_text('\n'.join(lines))
    write_json(run/'FINAL_AUDIT.json',dict(status='passed',configs=len(audits),query_records=sum(r['rows'] for r in audits),
        official_clustering_only=True,all_query_witnesses_fp64_verified=True,diagnostic_not_speed_benchmark=True,
        plot_sha256=sha_file(run/'CLUSTER_COVERAGE.png'),report_source_sha256=sha_file(__file__)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--progress-only',action='store_true');p.add_argument('--watch',action='store_true');a=p.parse_args()
    if a.watch:
        while progress(a.run)['status']=='running':time.sleep(20)
    if a.progress_only:progress(a.run)
    else:report(a.run)
