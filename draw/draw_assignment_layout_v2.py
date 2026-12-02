"""Audit and summarize the confirmed four-path assignment experiment."""
from pathlib import Path
import json,hashlib,statistics,collections
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/home/lwx');RUN=ROOT/'V100/index_build_optimization/20261202_assignment_layout_v2'
CACHE=ROOT/'.cache/center_update_profile/20261202_assignment_layout_v2'
MODES=('current','store2d','warp','hybrid','ordinary')
LABELS=('Current','2D write','Warp fusion','Hybrid','KMeans')
COLORS=('#0072B2','#E69F00','#009E73','#CC79A7','#777777')
def read(name):return json.loads((RUN/name).read_text())
def main():
    progress=read('PROGRESS.json');assert progress['status']=='complete' and len(progress['completed'])==22
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in read('SOURCE_LOCK.json').items())
    inputs=read('current_0.json')['input'];gpu=set();trace={};results={}
    for name in progress['completed']:
        d=read(name+'.json');assert d['status']=='complete' and d['input']==inputs
        if d['variant']!='ordinary':assert d['exact_previous']
        states=[json.loads(s) for s in (RUN/(name+'.gpu.jsonl')).read_text().splitlines()]
        assert states and all(len(s['processes'])<=1 for s in states)
        assert len({p['pid'] for s in states for p in s['processes']})==1
        gpu.update(s['uuid'] for s in states)
    assert len(gpu)==1
    for mode in MODES[1:4]:
        rows=read(mode+'_audit.json')['rows'];assert len(rows)==100 and all(r['exact'] for r in rows)
    for mode in MODES:
        rows=[read(f'{mode}_{i}.json') for i in range(3)];times=[r['partition_s'] for r in rows]
        results[mode]=dict(times=times,mean_s=statistics.mean(times),sd_s=statistics.stdev(times),median_s=statistics.median(times),
            active_peak_gib=max(r['active_peak'] for r in rows)/2**30,reserved_peak_gib=max(r['reserved_peak'] for r in rows)/2**30,
            iterations=[r['implementation']['iterations'] for r in rows])
        if mode!='ordinary':
            trace[mode]=read(mode+'_trace.json')['samples']
            assert len(trace[mode])==4 and all(t['missing_launch_correlation']==0 for t in trace[mode])
    components={}
    for f in sorted(CACHE.glob('*_[0-9]*.json')):
        raw=f.read_bytes();groups=collections.defaultdict(lambda:dict(kernel_ms=0.,launches=0))
        for e in json.loads(raw)['traceEvents']:
            if e.get('cat')!='kernel':continue
            n=e['name'];g='loss_store' if 'store_losses' in n or 'store_2d' in n else 'warp_update_min' if 'warp_update_min' in n else 'cache_min_reduce' if 'Reduce' in n and ('MinOps' in n or 'ArgMinOps' in n) else None
            if g:groups[g]['kernel_ms']+=e['dur']/1000;groups[g]['launches']+=1
        components[f.stem]=dict(trace=str(f),sha256=hashlib.sha256(raw).hexdigest(),components=groups)
    assert len(components)==16
    best=min(MODES[1:4],key=lambda m:results[m]['mean_s']);cur=results['current']['mean_s'];besttime=results[best]['mean_s'];ordinary=results['ordinary']['mean_s']
    summary=dict(formal=results,best_candidate=best,reduction=1-besttime/cur,speedup=cur/besttime,ordinary_gap_s=besttime-ordinary,sampled_kernels=trace)
    for name,data in [('SUMMARY.json',summary),('KERNEL_COMPONENTS.json',components),('FINAL_AUDIT.json',dict(status='passed',source_hashes=True,same_input=True,gpu=list(gpu),three_candidates_100_round_exact=True,anisotropic_outputs_match_b256_0=True,ordinary_atomic_variation_allowed=True))]:
        (RUN/name).write_text(json.dumps(data,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(15,5))
    for i,m in enumerate(MODES):
        r=results[m];axes[0].bar(i,r['mean_s'],yerr=r['sd_s'],capsize=4,color=COLORS[i]);axes[0].scatter([i-.07,i,i+.07],r['times'],s=16,c='black')
        axes[0].text(i,r['mean_s']+r['sd_s']+.12,f"{r['mean_s']:.3f}",ha='center')
    axes[0].set_xticks(range(5),LABELS);axes[0].set_ylim(0,max(r['mean_s']+r['sd_s'] for r in results.values())*1.18);axes[0].set_ylabel('Complete partition time (s)');axes[0].set_title('Three fresh runs; mean and sample SD')
    for i,m in enumerate(MODES[:4]):
        vals=[s['phases']['assignment']['kernel_ms'] for s in trace[m]]
        axes[1].plot([s['iteration'] for s in trace[m]],vals,marker='o',label=LABELS[i],color=COLORS[i])
    axes[1].set_xlabel('Iteration');axes[1].set_ylabel('Assignment kernel time (ms)');axes[1].set_title('Separate CUPTI sampling');axes[1].legend();axes[1].grid(alpha=.2)
    fig.suptitle('T2I 1M, K=2000: cached assignment data layout');fig.tight_layout();fig.savefig(RUN/'ASSIGNMENT_LAYOUT.png',dpi=180);plt.close(fig)
    lines=['# T2I 样本分配组织方式消融（2026-12-02）','','## 目的与执行范围','',
        '降低已定位的样本分配成本，验证二维任务划分、warp归约及按变化状态选择路径是否有效。',
        '同一GPU5、T2I归一化FP32 1M×200、K2000、相同实际初始中心，最多100轮。只测分区，无RaBitQ或查询。',
        '当前版含前期两项中心更新融合与求解256；四种各向异性路径保留相同GEMM形状和完整损失缓存。',
        '正式计时计入预计算、工作区、全部迭代、最终重新分配、倒排整理和同步。排除IO、归一化、初始传输、JIT与审计。','',
        '## 正式结果','','|配置|三次秒|均值±SD秒|中位数秒|活跃/预留峰值GiB|','|---|---|---:|---:|---:|']
    for m,label in zip(MODES,LABELS):
        r=results[m];lines.append(f"|{label}|{' / '.join(f'{t:.6f}' for t in r['times'])}|{r['mean_s']:.6f} ± {r['sd_s']:.6f}|{r['median_s']:.6f}|{r['active_peak_gib']:.3f} / {r['reserved_peak_gib']:.3f}|")
    lines += ['',f"最快候选 {best}，相对当前均值耗时变化 {(besttime/cur-1)*100:+.2f}%；同期普通KMeans差值 {besttime-ordinary:+.6f} 秒。",'',
        '## 独立采样：全部分配kernel','','仅累加实际CUDA kernel，不将采样时间混入正式总时间。','',
        '|轮数|Current ms|2D write ms|Warp ms|Hybrid ms|','|---|---:|---:|---:|---:|']
    for i,it in enumerate((1,21,50,100)):
        lines.append('|'+str(it)+'|'+'|'.join(f"{trace[m][i]['phases']['assignment']['kernel_ms']:.3f}" for m in MODES[:4])+'|')
    lines += ['','## 正确性与证据','','- 三个新候选分别与当前版核对1M×100轮标签、损失、中心和Gram/向量/权重统计，全部一致。',
        '- 四种各向异性正式/采样输出的中心、标签、倒排、计数和中心位移SHA均与b256_0一致。',
        '- 普通KMeans沿用原子累加，可能产生跨次浮点差异；其三次耗时保留，不要求与各向异性输出相同。',
        '- 小规模128/200/512维、稀疏/不变中心及NaN/Inf/并列/负零/非默认stream检查通过。',
        '- 输入/源码/同卡进程检查见FINAL_AUDIT.json；原始逐次JSON、GPU监测全部保留。',
        '- 大trace、完整输出和实际工作树源码快照在.cache/center_update_profile/20261202_assignment_layout_v2/。',
        '- 本轮保留生产默认，候选通过独立入口调用。结论与后续优先级见INTERPRETATION.md。','']
    (RUN/'REPORT.md').write_text('\n'.join(lines));print(json.dumps({k:v for k,v in summary.items() if k!='sampled_kernels'},indent=2))
if __name__=='__main__':main()
