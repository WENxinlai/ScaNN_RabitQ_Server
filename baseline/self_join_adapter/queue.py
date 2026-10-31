"""Detached/resumable serial pilot queue. Each builder runs in a fresh process."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback
import numpy as np
from .runner import ROOT,WORK,write,sha,load_sift

RESULT=ROOT/'V100/similarity_join_analysis/20261031_self_join_sift'


def evaluate(n,method):
    target=WORK/f'sift_{n}/{method}'
    gtroot=WORK/f'sift_{n}/gt'
    meta=json.loads((target/'RESULT.json').read_text())
    gtmeta=json.loads((gtroot/'GT.json').read_text())
    assert meta['input_sha256']==gtmeta['input_sha256']==sha(load_sift(n))
    assert meta['quality']['valid']
    outputs=np.load(target/'NEIGHBORS.npz'); gt=np.load(gtroot/'GT.npz')
    ids=outputs['ids']; scores=outputs['distances']; rows=gt['rows']; exact=gt['ids']
    assert sha(ids)==meta['output_sha256'] and sha(exact)==gtmeta['gt_sha256']
    assert ids.shape==(n,10)
    assert ((ids>=0)&(ids<n)).all() and not (ids==np.arange(n)[:,None]).any()
    assert (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
    # Both deterministic-ID recall and distance-tie tolerant recall are useful
    # for SIFT. The latter credits any neighbor tied at the exact kth distance.
    sampled=ids[rows]
    hit=(sampled[:,:,None]==exact[:,None,:]).any(2)
    threshold=gt['distances'][:,-1]
    relaxed=(hit | (scores[rows]==threshold[:,None])).mean()
    meta.update(recall_at10=float(hit.mean()),tie_tolerant_recall_at10=float(relaxed),
        gt=gtmeta,neighbors_file=str(target/'NEIGHBORS.npz'),
        full_task_samples_per_second=n/meta['total_s'])
    monitor=json.loads((target/'GPU_MONITOR.json').read_text())
    assert monitor and not any(r.get('foreign') or r.get('error') for r in monitor)
    out=RESULT/str(n)/method; out.mkdir(parents=True,exist_ok=True)
    write(out/'RESULT.json',meta)
    shutil.copy2(target/'GPU_MONITOR.json',out/'GPU_MONITOR.json')
    write(RESULT/str(n)/'GT.json',gtmeta)
    return meta


def report():
    points=[]
    for path in RESULT.glob('*/*/RESULT.json'):
        points.append(json.loads(path.read_text()))
    lines=['# SIFT kNN self-join 首轮接入观察','',
        '原始FP32 SIFT，L2，k=10，主存输入到完整主存邻居输出，含准备/转换/传输、构图、原始L2重排、去自身去重及回传。每配置一次 fresh build，属于接入观察值，尚非三次重复正式结论。',
        '', '| N | 方法 | 总时间(s) | 准备(s) | 构图/API导出(s) | 整理/回传(s) | Recall@10 | 并列距离宽容Recall | GT样本 |',
        '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in sorted(points,key=lambda v:(v['n'],v['method'])):
        lines.append(f"| {r['n']} | {r['method']} | {r['total_s']:.3f} | {r['input_prepare_s']:.3f} | {r['graph_and_api_export_s']:.3f} | {r['completion_and_output_s']:.3f} | {r['recall_at10']:.6f} | {r['tie_tolerant_recall_at10']:.6f} | {r['gt']['evaluated']} |")
    lines+=['','100K使用全量GT；1M使用seed100固定抽样10K对完整1M库GT。GT按距离、ID升序确定并列名次，独立FP64穷举核验16行。全部N行输出检查合法、无自身、无行内重复及满10邻居。',
        '', 'Tagore准备包含官方FP16缩放、转换/H2D，无法从原接口独立分离，纳入构图分项；共同最终重排使用原始FP32向量。cuVS Python graph接口的D2H及整理前H2D计入构图/API导出分项。数据文件读取、GT、JIT、持久化写盘、哈希及评测打分不计入主时间。',
        '', '完整输出与GT位置见各RESULT的neighbors_file；归档后保存到本结果目录的NEIGHBORS.npz/GT.npz，临时运行副本在 /tmp/lwx_self_join_20261031/sift_N/。未运行Ours，尚无关于Ours优势的结论。',
        '', '## 接入与V100兼容性',
        '', 'cuVS沿用已安装26.02.000，graph_degree64/intermediate128/max_iterations20/termination0.001/FP32距离。Tagore固定官方commit110d480，两阶段各10轮、K96、官方FP16缩放与计算，最终FP32原始L2候选重排；不执行导航图剪枝。Tagore初始化使用官方clock种子，未强行宣称seed100可复现，seed100用于共同GT抽样。',
        '', 'Tagore官方目标为sm89。V100接入定位并修复两类问题：反向采样二分查找的空数组/末尾越界；手写WMMA fragment坐标在sm70下错位。独立矩阵检查原假设248/256不匹配，适配后0/256；通过官方store_matrix接口将结果转换为下游代码使用的坐标布局，复用已结束读取的shared工作区。补丁、源码固定SHA、小规模Recall与memcheck证据在相邻20261031_self_join_setup目录。结果应标注为Tagore的V100适配版，不作为官方sm89原生速度。',
        '', '2,048条SIFT（额外构造16对同向量不同ID）测试：cuVS Recall .999707、Tagore修复后1.0，输出全部合法；Tagore最终版本memcheck与synccheck均零错误。未经布局适配的低召回尝试仅保留为诊断，不进入性能表。',
        '', '## 本轮结论与下一步',
        '', '两个baseline均已跑通100K和1M，并生成全部样本的kNN邻居。在当前单次配置中，Tagore总时间更短，cuVS的抽样Recall略高；实际Recall不同且各一次，不能当作严格等质量的稳定加速比。后续可加入Ours相同L2 self-join，再确认参数/重复次数以绘制完整任务耗时—Recall曲线。原ANNS独立query QPS不能直接混入。']
    (RESULT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    write(RESULT/'SUMMARY.json',points)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--methods',nargs='+',choices=['cuvs','tagore'],required=True)
    args=p.parse_args(); RESULT.mkdir(parents=True,exist_ok=True)
    status=RESULT/('STATUS_'+ '_'.join(args.methods)+'.json')
    start=time.time()
    for n in [100000,1000000]:
        # Common GT can be safely reused across builders only after fingerprint verification.
        jobs=args.methods+['gt']
        for method in jobs:
            out=WORK/f'sift_{n}/{method}'; out.mkdir(parents=True,exist_ok=True)
            expected=out/('GT.json' if method=='gt' else 'RESULT.json')
            if expected.exists():
                old=json.loads(expected.read_text()); assert old['input_sha256']==sha(load_sift(n))
                continue
            write(status,dict(state='running',n=n,method=method,pid=os.getpid(),started=start,updated=time.time(),output=str(out)))
            log=RESULT/f'{n}_{method}.log'
            with log.open('a') as f:
                subprocess.run(['bash',str(ROOT/'baseline/self_join_adapter/run.sh'),
                    '--method',method,'--n',str(n),'--out',str(out)],stdout=f,stderr=subprocess.STDOUT,check=True,cwd=ROOT)
        for method in args.methods:
            r=evaluate(n,method)
            assert r['recall_at10']>.8, 'Failed pilot quality gate; do not proceed to larger dataset'
        report()
    write(status,dict(state='complete',pid=os.getpid(),started=start,finished=time.time(),elapsed_s=time.time()-start))


if __name__=='__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        RESULT.mkdir(parents=True,exist_ok=True)
        write(RESULT/f'FAILED_{os.getpid()}.json',dict(error=traceback.format_exc(),time=time.time()))
        raise
