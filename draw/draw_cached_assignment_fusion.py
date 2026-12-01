"""Summarize approved two-path cache assignment ablation."""
from pathlib import Path
import json,hashlib,statistics,collections
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/home/lwx');RUN=ROOT/'V100/index_build_optimization/20261201_cached_assignment_fusion'

def read(p):return json.loads((RUN/p).read_text())

def main():
    progress=read('PROGRESS.json');assert progress['status']=='complete' and len(progress['completed'])==9
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in read('SOURCE_LOCK.json').items())
    modes=('current','fused');results={};gpu=set();inputs=read('current_0.json')['input'];trace={}
    for name in progress['completed']:
        d=read(name+'.json');assert d['status']=='complete' and d['exact_previous'] and d['input']==inputs
        states=[json.loads(s) for s in (RUN/(name+'.gpu.jsonl')).read_text().splitlines()]
        assert states and all(len(s['processes'])<=1 for s in states)
        assert len({p['pid'] for s in states for p in s['processes']})==1
        gpu.update(s['uuid'] for s in states)
    assert len(gpu)==1
    assert len(read('audit.json')['rows'])==100 and all(r['exact'] for r in read('audit.json')['rows'])
    for m in modes:
        rows=[read(f'{m}_{r}.json') for r in range(3)];times=[r['partition_s'] for r in rows]
        results[m]=dict(times=times,mean_s=statistics.mean(times),median_s=statistics.median(times),sd_s=statistics.stdev(times),
            active_peak_gib=max(r['active_peak'] for r in rows)/2**30,reserved_peak_gib=max(r['reserved_peak'] for r in rows)/2**30)
        trace[m]=read(m+'_trace.json')['samples']
        assert len(trace[m])==4 and all(r['missing_launch_correlation']==0 for r in trace[m])
    a=results['current']['mean_s'];b=results['fused']['mean_s'];reduction=1-b/a
    components={}
    for f in sorted((ROOT/'.cache/center_update_profile/20261201_cached_assignment_fusion').glob('*_[0-9]*.json')):
        raw=f.read_bytes();events=json.loads(raw)['traceEvents'];groups=collections.defaultdict(lambda:dict(kernel_ms=0.,launches=0))
        for e in events:
            if e.get('cat')!='kernel':continue
            n=e['name'];g='store_losses' if 'store_losses' in n else 'fused_update_min' if 'update_min' in n else 'cache_min_reduce' if 'Reduce' in n and ('MinOps' in n or 'ArgMinOps' in n) else None
            if g:groups[g]['kernel_ms']+=e['dur']/1000;groups[g]['launches']+=1
        components[f.stem]=dict(trace=str(f),sha256=hashlib.sha256(raw).hexdigest(),components=groups)
    assert len(components)==8
    (RUN/'KERNEL_COMPONENTS.json').write_text(json.dumps(components,indent=2)+'\n')
    summary=dict(formal=results,reduction=reduction,speedup=a/b,sampled_kernels=trace)
    (RUN/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    (RUN/'FINAL_AUDIT.json').write_text(json.dumps(dict(status='passed',same_input=True,source_hashes=True,gpu=list(gpu),
        exact_100_round_assignment_losses_centers_statistics=True,all_outputs_match_b256_0=True),indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    names=['Current','Fused cache + argmin'];colors=['#0072B2','#E69F00']
    for i,m in enumerate(modes):
        r=results[m];axes[0].bar(i,r['mean_s'],yerr=r['sd_s'],capsize=4,color=colors[i]);axes[0].scatter([i-.07,i,i+.07],r['times'],c='black',s=17)
        axes[0].text(i,r['mean_s']+r['sd_s']+.15,f"{r['mean_s']:.3f} s",ha='center')
    axes[0].set_xticks(range(2),names);axes[0].set_ylabel('Complete partition time (s)');axes[0].set_ylim(0,max(a,b)*1.22)
    axes[0].set_title('Three fresh runs; all preparation included')
    for i,m in enumerate(modes):
        rs=trace[m];values=[r['phases']['assignment']['kernel_ms'] for r in rs]
        axes[1].bar([j+(i-.5)*.36 for j in range(4)],values,width=.36,label=names[i],color=colors[i])
        for j,v in enumerate(values):axes[1].text(j+(i-.5)*.36,v+.9,f'{v:.1f}',ha='center',fontsize=9)
    axes[1].set_xticks(range(4),[str(r['iteration']) for r in trace['current']]);axes[1].set_xlabel('Iteration')
    axes[1].set_ylabel('Assignment kernel time (ms)');axes[1].legend();axes[1].set_title('Independent CUPTI sampling')
    fig.suptitle('T2I 1M, K=2000: loss-cache update and argmin fusion');fig.tight_layout();fig.savefig(RUN/'ASSIGNMENT_FUSION.png',dpi=180);plt.close(fig)
    lines=['# T2I 损失缓存更新与argmin融合消融','','## 正式完整分区时间','',
        '同一GPU5、归一化1M×200/K2000、同实际seed100初始中心，100轮；不含量化或查询。',
        '原版=上一轮两项中心更新融合＋求解256；融合版仅替换缓存分配步骤。中间一次反序。','',
        '|配置|三次秒|均值±SD秒|中位数秒|活跃/预留峰值GiB|','|---|---|---:|---:|---:|']
    for m,label in zip(modes,names):
        r=results[m];lines.append(f"|{label}|{' / '.join(f'{t:.3f}' for t in r['times'])}|{r['mean_s']:.3f} ± {r['sd_s']:.3f}|{r['median_s']:.3f}|{r['active_peak_gib']:.3f} / {r['reserved_peak_gib']:.3f}|")
    lines += ['',f"融合完整分区相对当前版耗时{'减少' if reduction>=0 else '增加'}{abs(reduction)*100:.2f}%；加速比{a/b:.3f}×。",'',
        '## 独立采样分配kernel时间','','只累计实际CUDA kernel；包含该分配调用所有准备kernel。采样结果与正式计时分开。','',
        '|轮数|当前ms|融合ms|当前/融合launch次数|','|---|---:|---:|---:|']
    for x,y in zip(trace['current'],trace['fused']):
        xp=x['phases']['assignment'];yp=y['phases']['assignment']
        lines.append(f"|{x['iteration']}|{xp['kernel_ms']:.3f}|{yp['kernel_ms']:.3f}|{xp['launches']} / {yp['launches']}|")
    lines += ['','## 验证和产物','','- 100轮独立1M双路径逐位核对标签、损失、中心、Gram/向量/权重统计；最终重新分配也一致。',
        '- 六次正式和两次trace最终中心、标签、倒排、计数、位移SHA与b256_0一致。',
        '- 小规模三维度、稀疏/不变中心、尾块、NaN/Inf/并列/负零/非默认stream通过。',
        '- 输入、源码、同卡独占检查见FINAL_AUDIT.json；SMOKE.json/audit.json/逐次JSON及GPU监测保留。',
        '- 完整中心/标签及大trace存.cache/center_update_profile/20261201_cached_assignment_fusion/；生产默认未改。',
        '- 完整缓存仍为N×K；不将本次读写融合表述为移除了损失缓存。',
        '- 解释与下一步见INTERPRETATION.md。','']
    (RUN/'REPORT.md').write_text('\n'.join(lines));print(json.dumps(results,indent=2))
if __name__=='__main__':main()
