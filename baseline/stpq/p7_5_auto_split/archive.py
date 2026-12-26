"""Read-only P7 provenance and retrospective analysis. Never imported by selection."""
from baseline.stpq.p7_auto_split.common import *
from collections import Counter
import ast
DEST=ROOT/'V100/stpq/p7_5_auto_split'/os.getenv('P75_RUN','run_20261226_01')

def trace():
    verify=read(OUT/'AUDIT.json')
    for root,key in [(OUT,'artifacts'),(CODE,'code'),(ROOT,'cache')]:
        for f,h in verify[key].items():
            assert sha(root/f)==h,f
    assert sha(CACHE/'encoder.so')==locked()['binary']
    old=locked('SELECTOR_LOCK')
    result=[];summary=[];evidence=[]
    for ds in DATASETS:
        x=locked(ds+'/BASE')
        for key in ('partition','pca'):
            assert sha(x[key])==x[key+'_sha256']
        n=x['meta']['n']
        valid=np.arange(n)
        if x['meta']['nonzero_n']!=n:
            xx=np.load(x['base'],mmap_mode='r')
            valid=np.concatenate([j+np.where(np.any(xx[j:j+16384]!=0,axis=1))[0] for j in range(0,n,16384)])
        assert len(valid)==x['meta']['nonzero_n']
        ids=lambda k:valid[np.random.default_rng(100).choice(len(valid),k,replace=False)]
        pc=ids(100000);q=ids(512)[:256]
        f=old['choices'][ds]['120']
        records=read(OUT/ds/'BUILD.json')
        fixed=[v for v in table(OUT/'GRID.csv') if v['dataset']==ds and v['s'] and ast.literal_eval(v['s'])]
        for row in records:
            j=row['trial']
            if row['budget']!=120 or not j:continue
            trial=next(v for v in row['paths'] if v['way']=='auto')
            assert trial['ready'] and trial['calibration']>0
            dec=trial['decision']
            assert dec['s']==trial['s']
            change=f['s']!=dec['s']
            checks=read(OUT/ds/f'QA_120_{j}.json')
            assert len(checks)==len(TARGETS[ds])
            for v,point,fp in zip(checks,dec['points'],f['points'],strict=True):
                assert all(v[z]==point[z] for z in ['C','R','target'])
                matches=[r for r in fixed if list(ast.literal_eval(r['s']))==dec['s'] and float(r['recall'])>=v['target']]
                ref=max(matches,key=lambda r:float(r['qps']),default={})
                result.append(dict(dataset=ds,trial=j,**v,passed=v['recall']>=v['target'],frozen_s=f['s'],fresh_s=dec['s'],changed=change,
                    frozen_C=fp['C'],frozen_R=fp['R'],changed_CR=(fp['C'],fp['R'])!=(v['C'],v['R']),
                    frozen_grid_same_shape_C=ref.get('C'),frozen_grid_same_shape_R=ref.get('R'),
                    same_instance_sweep='UNAVAILABLE',recovery='UNKNOWN' if v['recall']<v['target'] else 'NOT_APPLICABLE',
                    predicted=point['F'],seconds=trial['seconds'],calibration_s=trial['calibration'],
                    center_hash=trial['centers'],label_hash=trial['labels'],pca_hash=trial['pca'],
                    inferred_pseudo_sha=ah(q),inferred_pca_rows_sha=ah(pc),intersect=len(np.intersect1d(q,pc)),
                    source=f"{ds}/QA_120_{j}.json"))
            summary.append(dict(dataset=ds,trial=j,changed=change,passed=all(v['recall']>=v['target'] for v in checks),
                                hits=sum(v['recall']>=v['target'] for v in checks),goals=len(checks)))
    assert len(result)==75 and len(summary)==35
    csv_write(DEST/'P7_LONG.csv',result);csv_write(DEST/'P7_REBUILDS.csv',summary)
    md=['# P7 历史证据清单','',
        '|证据等级|内容|','|---|---|',
        '|已存|35 次自动建库逐轮耗时、切分、中心/标签/PCA/索引摘要、胜出点、75 个目标的严格 ID 召回，另有冻结分区曲线与校准轨迹。|',
        '|可恢复|通过非零行升序映射和固定 RNG 复算伪查询、PCA 样本 ID。按冻结分区表查同形状工作点，仅作诊断。|',
        '|需补测|同一新分区重校准与扫参，分区置换和谱子空间对照、候选间距、漂移控制及同分区吞吐。|',
        '|不可追溯|历史逐轮新中心、成员、特征向量和索引只保留哈希，未存逐轮全候选得分。不能在旧实例重放，38 个失败的扫参恢复数均未知。|','',
        'P7 build.fresh 每次执行 select，QA 使用该次返回的 C/R，仅按绝对 Recall 计。对照切分是各自冻结分区的 120% 决策。PCA 抽样与伪查询 ID 的复算基于原代码与同一非零行集合，非逐轮存档。中心摘要不同不代表成员变化。329–1434 ms 为独立校准时段中位数，净增量另见 BUILD_SUMMARY.csv。原 P7 主规则为最小 J，未见单独的 2% 容忍度评测。','',
        '|相对冻结切分|建库数|全目标达标|目标数|召回未达|C/R 变化数|','|---|---:|---:|---:|---:|---:|']
    for change in [True,False]:
        a=[r for r in result if r['changed']==change];b=[r for r in summary if r['changed']==change]
        md.append(f"|{'变化' if change else '相同'}|{len(b)}|{sum(r['passed'] for r in b)}|{len(a)}|{sum(not r['passed'] for r in a)}|{sum(r['changed_CR'] for r in a)}|")
    print(*md[-2:],sep='\n')
    (DEST/'EVIDENCE.md').write_text('\n'.join(md)+'\n')
if __name__=='__main__':trace()
