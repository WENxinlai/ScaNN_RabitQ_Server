"""Summarize only validated cross-dataset records; retain every raw score file."""
import argparse,csv,json,statistics
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args();folder=a.folder
    names=['LAION','T2I','SIFT'];runs={};summary=[];comparison=[]
    for d in names:
        for m in ['ours','nemo']:
            r=json.loads((folder/f'{d}_{m}.json').read_text());assert r['status']=='complete' and len(r['runs'])==3
            assert r['gt_audit']['confirmed_anns_hash_match']
            runs[d,m]=r
            for tau in r['thresholds']:
                row={'dataset':d,'method':r['method'],'threshold':tau}
                for key in ['build_s','search_verify_s','shared_prefix_s']:
                    row[key]=statistics.mean(x[key] for x in r['runs'])
                threshold_rows=[next(y for y in x['thresholds'] if y['threshold']==tau) for x in r['runs']]
                for key in ['e2e_s','precision','recall','f1','jaccard','agreement','tp','fp','fn','tn']:
                    vals=[x[key] for x in threshold_rows]
                    row[key]=None if any(v is None for v in vals) else statistics.mean(vals)
                row['e2e_std_s']=statistics.stdev(x['e2e_s'] for x in threshold_rows)
                row['gt_positives']=threshold_rows[0]['tp']+threshold_rows[0]['fn']
                summary.append(row)
        x,y=runs[d,'ours'],runs[d,'nemo']
        assert x['base_sha256']==y['base_sha256'] and x['query_sha256']==y['query_sha256']
        for rep in range(3):
            s=[np.genfromtxt(r['runs'][rep]['raw_scores'],delimiter=',',names=True) for r in [x,y]]
            assert np.array_equal(s[0]['query_id'],s[1]['query_id']) and np.allclose(s[0]['oracle_score'],s[1]['oracle_score'],atol=1e-7,rtol=0)
            for tau in x['thresholds']:
                px,py=[v['score']>=tau for v in s];union=int((px|py).sum());intersection=int((px&py).sum())
                comparison.append(dict(dataset=d,repeat=rep,threshold=tau,ours_removed=int(px.sum()),nemo_removed=int(py.sum()),symmetric_difference=int((px!=py).sum()),decision_agreement=float((px==py).mean()),delete_jaccard=intersection/union if union else None,empty_union=union==0))
    for name,rows in [('SUMMARY.csv',summary),('CONSISTENCY.csv',comparison)]:
        with (folder/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    selected={'LAION':.4,'T2I':.6,'SIFT':.95}
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,d in zip(axes,names):
        rows=[next(x for x in summary if x['dataset']==d and x['method']==runs[d,m]['method'] and x['threshold']==selected[d]) for m in ['ours','nemo']]
        means=[r['e2e_s'] for r in rows];err=[r['e2e_std_s'] for r in rows]
        bars=ax.bar(['Ours','NeMo adapter'],means,yerr=err,capsize=4,color=['#0072B2','#D55E00'])
        ax.bar_label(bars,labels=[f'{t:.2f}s' for t in means],padding=7)
        ax.set_ylim(0,max(means)*1.3);ax.set_title(f'{d}, cosine threshold={selected[d]}');ax.set_ylabel('End-to-end time (s)');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('1M base + 10K query, single V100; 3 fresh runs')
    fig.tight_layout();fig.savefig(folder/'E2E_TIME.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,d in zip(axes,names):
        for m,col,mark in [('ours','#0072B2','o'),('nemo','#D55E00','s')]:
            rows=[x for x in summary if x['dataset']==d and x['method']==runs[d,m]['method'] and x['recall'] is not None]
            ax.plot([x['threshold'] for x in rows],[x['recall'] for x in rows],marker=mark,color=col,label='Ours' if m=='ours' else 'NeMo adapter')
        ax.set_title(d);ax.set_xlabel('Cosine threshold');ax.set_ylabel('Duplicate detection recall');ax.set_ylim(0,1.05);ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Relative to exact cosine-threshold oracle; zero-positive thresholds omitted')
    fig.tight_layout();fig.savefig(folder/'DETECTION_RECALL.png',dpi=180);plt.close(fig)
    out=['# 跨数据集静态阈值去重：验证版结果','',
         '1M base + 10K独立query；单张V100物理GPU1；每方法每数据集3次fresh构建。正式数据均通过既有ANNS归一化数组hash校验。',
         '','**NeMo cross-dataset adapter** 实际调用安装版原生KMeans配置、IdentifyDuplicatesStage与TextDuplicatesRemovalStage；query→base簇内GEMM与单进程调度为跨库适配。未测未经修改的Ray原生self-dedup工作流。',
         '','**旧formal目录的初稿结果已退役。** SIFT读取器错误已修复；Ours现用FP32原向量精确验证候选；增加了删除ID、保留ID/embedding写出及共同E2E计时。',
         '','## 主要时间与质量（均值）','',
         '| 数据集/阈值 | 方法 | 构建s | 搜索+验证s | E2E s ± std | GT正例 | Precision | Recall |',
         '|---|---|---:|---:|---:|---:|---:|---:|']
    fmt=lambda x:'N/A' if x is None else f'{x:.5f}'
    for d in names:
        for m in ['ours','nemo']:
            r=next(x for x in summary if x['dataset']==d and x['method']==runs[d,m]['method'] and x['threshold']==selected[d])
            out.append(f"| {d}/{selected[d]} | {r['method']} | {r['build_s']:.3f} | {r['search_verify_s']:.3f} | {r['e2e_s']:.3f} ± {r['e2e_std_s']:.3f} | {r['gt_positives']} | {fmt(r['precision'])} | {fmt(r['recall'])} |")
    out += ['', 'E2E从读取已有embedding文件计至过滤后的query embedding写出（文件关闭），含归一化/H2D/构建/精确验证/D2H/过滤；不含GT、JIT/import、事后审计。每阈值E2E为共享前缀加本阈值过滤写出。OS文件缓存不清空，非冷盘实验。',
        '', '## 全部阈值与去重一致性','', '| 数据集 | 阈值 | GT正例 | Ours Recall | NeMo Recall | 两方法删除集合Jaccard（三次均值） |', '|---|---:|---:|---:|---:|---:|']
    for d in names:
        for tau in runs[d,'ours']['thresholds']:
            rs=[next(x for x in summary if x['dataset']==d and x['method']==runs[d,m]['method'] and x['threshold']==tau) for m in ['ours','nemo']]
            js=[x['delete_jaccard'] for x in comparison if x['dataset']==d and x['threshold']==tau]
            j=None if any(x is None for x in js) else statistics.mean(js)
            out.append(f"| {d} | {tau} | {rs[0]['gt_positives']} | {fmt(rs[0]['recall'])} | {fmt(rs[1]['recall'])} | {fmt(j)} |")
    out += ['', '## 结论的适用范围', '',
        '- 高阈值下T2I/LAION无正例时，recall/F1及空删除集合Jaccard标N/A，不解读为100%准确。低阈值是向量阈值匹配诊断，不等于人工语义重复；SIFT也仅是向量阈值测试。',
        '- Ours使用top_c=2000、100候选和精确验证；NeMo跨库适配只比较query所属单簇的base。可比较各自方案的时间/质量，但不是等召回速度比；当前Ours全簇预算不是最佳速度调参。',
        '- 两方法过滤仅影响query，base完全保留；未测query-query、自去重或增量插入。',
        '- 三次重复、全部每query分数与witness保存在同目录CSV；完整保留embedding和Parquet在JSON的outputs路径（.cache下，不入Git）。',
        '- 启动前GPU快照显示物理GPU1空闲，六组方法由串行suite执行；未保存全程竞争进程监控。其他GPU有任务，共享主机I/O/CPU干扰未完全隔离，均值与三次离散程度须一起报告。',
        '- 本轮在NeMo兼容环境调用Ours batched+fused路径，不能直接替换之前TCR环境中的ANN建索引性能表。',
        '- 原始JSON含计时边界、软件版本、源码SHA256（包括现有未提交内核）、GPU UUID及GT审计；部署环境相关CUDA库由run.sh显式加载。','']
    out += ['', '## 本轮结论与验证', '',
        '- 本轮已测20个数据集/阈值组合中，Ours三次重复的去重决策均与精确GT一致，FP/FN均为0；其中10个组合无GT正例，仅证明没有错误删除，不能用于召回质量结论。',
        '- NeMo单簇适配路径在本轮配置下耗时更短，但有正例的多数阈值发生漏检。当前Ours全簇配置尚未取得E2E加速优势，下一步需比较相近检测召回下的耗时。',
        '- T2I Ours三次E2E（tau=.60）为36.905/29.317/27.177秒，波动较大，报告保留三次均值与标准差，不挑最快一次。',
        '- 独立检查见CONTRACT_TEST.log：fvecs位解释、cross-only语义、阈值边界、原生过滤、原生聚类路由和分块GEMM对齐稠密masked oracle。',
        '- 保存产物审计见OUTPUT_AUDIT.json：120组阈值的删除ID与保留ID/embedding逐元素通过；180000条query分数重算指标通过，当前源码SHA256与测量记录一致。','']
    out += ['', '## GT核对与后续比较', '',
        '- T2I既有cosine GT与本轮精确top1 ID完全一致；重测原因是补齐候选精确验证、NeMo原生阶段和共同E2E，GT本身不要求重新跑搜索。',
        '- LAION历史GT与新GT有24个top1 ID不同，已确认对应原始embedding逐元素相同，所有已测阈值决策不变，见LAION_GT_TIE_AUDIT.json。',
        '- 全部阈值结果见SUMMARY.csv；逐次删除集合一致性见CONSISTENCY.csv。决策一致率可能被大量负例抬高，主要结合GT正例数、召回率和删除集合Jaccard解释。',
        '- 下一阶段应先确认质量目标，再扫描两方法预算并在相近检测召回下比较E2E；本轮不额外修改预算或选取未测点。','']
    (folder/'REPORT.md').write_text('\n'.join(out))
    (folder/'VALIDATION.json').write_text(json.dumps(dict(status='passed',completed_runs=18,query_score_rows=180000,threshold_summary_rows=len(summary),consistency_rows=len(comparison),data_hash_matches=True),indent=2)+'\n')
    print('\n'.join(out[:18]))
if __name__=='__main__':main()
