"""Summarize independent timing/event/CUPTI runs without mixing timing scopes."""
import json,hashlib,statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/home/lwx');RUN=ROOT/'V100/index_build_optimization/20261201_partition_reprofile'
MODES=('ordinary','spherical','anisotropic');LABELS=('KMeans','Spherical','Anisotropic 256')
TOP=('initialization','assignment','center_clone','update','convergence','final_assignment','inverted_lists')


def read(name):return json.loads((RUN/f'{name}.json').read_text())


def main():
    progress=read('PROGRESS');assert progress['status']=='complete' and len(progress['completed'])==15
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in read('SOURCE_LOCK').items())
    uuids=set();monitor={};reference=read('ordinary_0')['input']
    for name in progress['completed']:
        r=read(name);assert r['status']=='complete' and r['input']==reference
        if r['mode']=='anisotropic':assert r['exact_previous']
        states=[json.loads(s) for s in (RUN/f'{name}.gpu.jsonl').read_text().splitlines()]
        assert states and all(len(s['processes'])<=1 for s in states)
        uuids.update(s['uuid'] for s in states)
        pids={p['pid'] for s in states for p in s['processes']};assert len(pids)==1
        monitor[name]=dict(samples=len(states),pid=list(pids)[0])
    assert len(uuids)==1
    formal={};stages={};samples={}
    for m in MODES:
        rs=[read(f'{m}_{r}') for r in range(3)];ts=[r['partition_s'] for r in rs]
        formal[m]=dict(times=ts,mean_s=statistics.mean(ts),sd_s=statistics.stdev(ts),median_s=statistics.median(ts),
            active_peak_gib=max(r['active_peak'] for r in rs)/2**30,
            iterations=[r['implementation']['iterations'] for r in rs],
            variation=[r.get('variation_vs_repeat0') for r in rs])
        d=read(m+'_diagnostic');total={}
        for scopes in [d['initial_stages'],*[r['stages'] for r in d['rows']],d['final_stages']]:
            for k,v in scopes.items():
                acc=total.setdefault(k,dict(event_ms=0.,host_ms=0.,calls=0))
                for field in acc:acc[field]+=v[field]
        stages[m]=dict(all=total,top_level_s={k:total.get(k,{}).get('event_ms',0)/1000 for k in TOP},
            iteration_wall_s=sum(r['wall_s'] for r in d['rows']),
            full_refresh_count=sum(r.get('refresh',False) for r in d['rows']),
            refresh_update_event_ms=sum(r['stages']['update']['event_ms'] for r in d['rows'] if r.get('refresh',False)),
            delta_update_event_ms=sum(r['stages']['update']['event_ms'] for r in d['rows'] if not r.get('refresh',False)))
        samples[m]=read(m+'_trace')['samples'];assert len(samples[m])==6
        for r in samples[m]:
            assert r['missing_launch_correlation']==0
            assert abs(sum(p['kernel_ms'] for p in r['phases'].values())-r['kernel_ms'])<1e-6
    summary=dict(formal=formal,diagnostic=stages,kernel_samples=samples,
        note='CUDA event scopes include launch gaps and instrumentation; not additive components of formal elapsed time. Nested phases must not be added to parents.')
    (RUN/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    (RUN/'FINAL_AUDIT.json').write_text(json.dumps(dict(status='passed',exact_previous_anisotropic=True,
        same_input=True,source_hashes=True,unique_gpu=list(uuids),monitor=monitor),indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    vals=[formal[m]['mean_s'] for m in MODES];colors=['#0072B2','#E69F00','#009E73']
    axes[0].bar(LABELS,vals,yerr=[formal[m]['sd_s'] for m in MODES],capsize=4,color=colors)
    for i,m in enumerate(MODES):
        axes[0].scatter([i-.08,i,i+.08],formal[m]['times'],color='black',s=15)
        axes[0].text(i,vals[i]+formal[m]['sd_s']+.15,f'{vals[i]:.3f} s',ha='center')
    axes[0].set_ylim(0,max(vals)*1.2);axes[0].set_ylabel('Formal complete partition time (s)')
    bottom=[0.,0.,0.]
    for k in TOP:
        v=[stages[m]['top_level_s'][k] for m in MODES];axes[1].bar(LABELS,v,bottom=bottom,label=k)
        bottom=[a+b for a,b in zip(bottom,v)]
    axes[1].set_ylabel('Independent event spans (s)');axes[1].legend(fontsize=8,loc='upper left',bbox_to_anchor=(1,1))
    axes[0].set_title('Three fresh runs per method');axes[1].set_title('Diagnostic timing includes instrumentation')
    fig.suptitle('T2I 1M, K=2000: formal comparison and whole-trajectory diagnosis')
    fig.tight_layout();fig.savefig(RUN/'PARTITION_BREAKDOWN.png',dpi=170);plt.close(fig)
    sample=samples['anisotropic']
    groups={
        'Assignment: GEMM':('assignment_mm',),
        'Assignment: loss cache writes':('assignment_losses',),
        'Assignment: argmin':('assignment_argmin',),
        'Update: grouping / gather / statistics':('grouping','batch_metadata','gather_weight','first_order','stat_writeback'),
        'Update: Gram GEMM':('gram_bmm',),
        'Update: prepare / factor / solve':('system_prepare','cholesky','triangular_solve','center_scatter'),
    }
    covered={k for keys in groups.values() for k in keys}
    groups['Other kernels']=tuple({k for r in sample for k in r['phases']}-covered)
    fig,ax=plt.subplots(figsize=(13,6));bottom=[0.]*6
    for (label,keys),color in zip(groups.items(),['#0072B2','#E69F00','#D55E00','#009E73','#56B4E9','#CC79A7','#999999']):
        v=[sum(r['phases'].get(k,{}).get('kernel_ms',0) for k in keys) for r in sample]
        ax.bar(range(6),v,bottom=bottom,label=label,color=color);bottom=[a+b for a,b in zip(bottom,v)]
    ax.set_xticks(range(6),[str(r['iteration']) for r in sample]);ax.set_xlabel('Iteration');ax.set_ylabel('Actual sampled CUDA kernel time (ms)')
    ax.set_title('Current anisotropic implementation: assignment + update + convergence')
    ax.legend(loc='upper left',bbox_to_anchor=(1,1),fontsize=9);fig.tight_layout();fig.savefig(RUN/'KERNEL_BREAKDOWN.png',dpi=170);plt.close(fig)
    lines=['# T2I完整分区重新profiling','','## 正式结果','',
        '同卡同输入/初始中心，三方法各3次；包含完整分区与倒排整理，无量化和查询。','',
        '|方法|三次秒|均值±SD秒|峰值GiB|轮数|','|---|---|---:|---:|---|']
    for m,label in zip(MODES,LABELS):
        f=formal[m];lines.append(f"|{label}|{' / '.join(f'{t:.3f}' for t in f['times'])}|{f['mean_s']:.3f} ± {f['sd_s']:.3f}|{f['active_peak_gib']:.3f}|{f['iterations']}|")
    lines+=['','## 独立100轮阶段事件统计','',
        '事件跨度包含主机提交间隙及插桩影响；不是正式时间的可加拆分。host/event不相加，父子作用域不相加。','',
        '|阶段|普通秒|球面秒|各向异性秒|','|---|---:|---:|---:|']
    for k in TOP:lines.append('|'+k+'|'+'|'.join(f"{stages[m]['top_level_s'][k]:.4f}" for m in MODES)+'|')
    lines+=['','## 当前版细分阶段','',
        '下列仅列子作用域，不重复列assignment/update父作用域。尚未归因的间隙不直接称作Python开销。','',
        '|子阶段|事件累计ms|主机累计ms|调用次数|','|---|---:|---:|---:|']
    for k,v in sorted(stages['anisotropic']['all'].items(),key=lambda z:-z[1]['event_ms']):
        if k not in TOP:lines.append(f"|{k}|{v['event_ms']:.3f}|{v['host_ms']:.3f}|{v['calls']}|")
    lines+=['','## 证据与边界','',
        '- 当前版全部正式/诊断/trace输出与上一轮b256_0中心、标签、倒排、计数、逐轮位移hash一致。',
        '- 普通/球面FP32原子累加跨次差异见各JSON variation_vs_repeat0；不据其hash不同判失败。',
        '- CUPTI采样独立于事件轨迹，六个代表轮的实际kernel按最内层作用域归因，每个计一次，无丢失launch correlation。',
        '- 输入/源代码/同卡监测见FINAL_AUDIT和SOURCE_LOCK；完整中心标签及trace保存在.cache/center_update_profile/20261201_partition_reprofile/。',
        '- 完整阶段数值见SUMMARY.json，解释与下一步优先级见INTERPRETATION.md。','']
    (RUN/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(dict(formal=formal,top_level={m:stages[m]['top_level_s'] for m in MODES}),indent=2))
if __name__=='__main__':main()
