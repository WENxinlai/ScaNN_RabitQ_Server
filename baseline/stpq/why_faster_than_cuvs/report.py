"""Rebuild presentation from raw attribution records; safe during partial queue."""
import textwrap
import sqlite3
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
CAP='Fixed identical cuVS partition; Cluster-Centric (No Quantization) is FP16 with K-tiling.'
STAGES={'preprocess':'Query projection / cast','coarse':'L2 cluster selection','routing':'Cluster scheduling','stage1':'Stage 1 scan','merge':'Unfused merge','stage2':'Tail rerank','merge_rerank':'Fused merge + rerank','native_search':'Native search (all internal stages)','output_mapping':'Output / zero handling'}

def save(fig,name):
    fig.text(.5,.015,CAP,ha='center',fontsize=9);fig.tight_layout(rect=(0,.055,1,.92));fig.savefig(OUT/name,dpi=180);plt.close(fig)

def present(rows):
    return [{**r,'method':NAMES.get(r.get('method'),r.get('method'))} for r in rows]

def mdtable(rows,keys,labels):
    s='|'+'|'.join(labels)+'|\n|'+'|'.join(['---']*len(keys))+'|\n'
    for row in rows:
        vals=[]
        for k in keys:
            v=row.get(k,'N/A');v=NAMES.get(v,v) if k=='method' else v
            if isinstance(v,float):v=f'{v:.4g}'
            vals.append(str(v))
        s+='|'+'|'.join(vals)+'|\n'
    return s

def main():
    results=[];points=[];sharing=[];stages=[];sources={};raw=[]
    for p in sorted((OUT/'runs').glob('*/*/RESULT.json')):
        z=json.loads(p.read_text());results.append(z);sources[str(p)]=file_sha(p)
        with (p.parent/'RAW.csv').open() as f:rr=list(csv.DictReader(f))
        sources[str(p.parent/'RAW.csv')]=file_sha(p.parent/'RAW.csv');raw.extend(rr)
        for orig in z['points']:
            group=[r for r in rr if (r['experiment'],int(r['batch']),int(r['top_c']),int(r['qt']))==(orig['experiment'],orig['batch'],orig['top_c'],orig['qt'])]
            assert len(group)==6
            sec=float(np.mean([float(r['seconds']) for r in group]));recs=[float(r['recall']) for r in group]
            points.append(dict(orig,seconds=sec,qps=orig['batch']/sec,recall=float(np.mean(recs)),recall_min=min(recs),recall_max=max(recs),group_mean_sd_s=float(np.std([float(r['seconds']) for r in group],ddof=1)),group_mean_min_s=min(float(r['seconds']) for r in group),group_mean_max_s=max(float(r['seconds']) for r in group)))
        sharing+=z['sharing']
        for key in sorted({(r['experiment'],r['batch'],r['top_c'],r['qt'],r['stage']) for r in z['stages']}):
            rr=[r for r in z['stages'] if (r['experiment'],r['batch'],r['top_c'],r['qt'],r['stage'])==key]
            stages.append(dict(dataset=z['dataset'],method=z['method'],experiment=key[0],batch=key[1],top_c=key[2],qt=key[3],stage=key[4],mean_ms=float(np.mean([r['milliseconds'] for r in rr])),sd_ms=float(np.std([r['milliseconds'] for r in rr],ddof=1)),calls=len(rr)))
    csv_write(OUT/'POINTS.csv',present(points));csv_write(OUT/'SHARING.csv',present(sharing));csv_write(OUT/'STAGES.csv',present(stages))
    e1=[p for p in points if p['experiment']=='E1'];e2=[p for p in points if p['experiment']=='E2'];e3=[p for p in points if p['experiment']=='E3']
    targets=[];matched=[]
    for ds in CONFIG:
        selected=[]
        for m in METHODS:
            subset=[p for p in e2 if p['dataset']==ds and p['method']==m]
            t=target(subset,ds)
            if t:selected.append(dict(t,both_directions_meet_threshold=t['recall_min']>=(.9 if ds=='GIST' else .95)))
        base=next((r for r in selected if r['method']=='rabitq_individual'),None)
        for p in selected:
            p['speedup_vs_individual']=p['qps']/base['qps'] if base else None
        targets+=selected
        for p in e2:
            if p['dataset']==ds and p['top_c']==FIXED[ds]:matched.append(p)
    factors=[]
    step_order=['rabitq_individual','fp16','unfused','ours']
    for ds in CONFIG:
        for scope,table in [('threshold_selected',targets),('matched_prior_budget',matched)]:
            rr={p['method']:p for p in table if p['dataset']==ds}
            for before,after in zip(step_order,step_order[1:]):
                if before in rr and after in rr:
                    factors.append(dict(dataset=ds,scope=scope,from_method=NAMES[before],to_method=NAMES[after],from_budget=rr[before]['top_c'],to_budget=rr[after]['top_c'],speedup=rr[after]['qps']/rr[before]['qps']))
    csv_write(OUT/'STEP_FACTORS.csv',factors)
    qt_summary=[]
    for ds in ('LAION','COHERE'):
        rr={p['qt']:p for p in e3 if p['dataset']==ds}
        ss={p['qt']:p for p in stages if p['experiment']=='E3' and p['dataset']==ds and p['stage']=='stage1'}
        sh={p['qt']:p for p in sharing if p['experiment']=='E3' and p['dataset']==ds}
        if all(q in rr and q in ss and q in sh for q in (16,32)):
            qt_summary.append(dict(dataset=ds,method='ours',qt16_qps=rr[16]['qps'],qt32_qps=rr[32]['qps'],complete_speedup_qt32_vs16=rr[32]['qps']/rr[16]['qps'],qt16_stage1_ms=ss[16]['mean_ms'],qt32_stage1_ms=ss[32]['mean_ms'],stage1_speedup_qt32_vs16=ss[16]['mean_ms']/ss[32]['mean_ms'],qt16_candidate_read_bytes=sh[16]['candidate_tile_vector_loads']*CONFIG[ds][1]*2,qt32_candidate_read_bytes=sh[32]['candidate_tile_vector_loads']*CONFIG[ds][1]*2,head_read_reduction=sh[16]['candidate_tile_vector_loads']/sh[32]['candidate_tile_vector_loads']))
    csv_write(OUT/'QT_COMPARISON.csv',present(qt_summary))
    speedups=[]
    for p in e1:
        row=dict(p)
        for m in ('rabitq_individual','rabitq_fast'):
            b=next((a for a in e1 if a['dataset']==p['dataset'] and a['batch']==p['batch'] and a['method']==m),None)
            if b:row['speedup_vs_'+m]=p['qps']/b['qps']
        speedups.append(row)
    csv_write(OUT/'BATCH_SCALING.csv',present(speedups));csv_write(OUT/'STEP_TARGETS.csv',present(targets));csv_write(OUT/'MATCHED_BUDGET.csv',present(matched))
    if e1:
        fig,axs=plt.subplots(1,2,figsize=(13,5))
        for ax,ds in zip(axs,('LAION','COHERE')):
            for m in METHODS:
                r=sorted([p for p in e1 if p['dataset']==ds and p['method']==m],key=lambda p:p['batch'])
                if r:ax.plot([p['batch'] for p in r],[p['qps'] for p in r],'-o',color=COLORS[m],label=NAMES[m])
            ax.set(xscale='log',yscale='log',xlabel='Batch size',ylabel='QPS',title=ds);ax.grid(alpha=.2)
        handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=2,fontsize=9);save(fig,'BATCH_SCALING.png')
    if sharing:
        fig,axs=plt.subplots(2,2,figsize=(13,8))
        for col,ds in enumerate(('LAION','COHERE')):
            for row,key,title in [(0,'mean_queries_per_visited_cluster','Cluster-level sharing'),(1,'mean_queries_per_active_block','Active queries per block')]:
                ax=axs[row,col]
                for m in METHODS:
                    r=sorted([s for s in sharing if s['experiment']=='E1' and s['dataset']==ds and s['method']==m],key=lambda s:s['batch'])
                    if r:ax.plot([s['batch'] for s in r],[s[key] for s in r],'-o',color=COLORS[m],label=NAMES[m])
                ax.set(xscale='log',yscale='log',xlabel='Batch size',ylabel='Mean queries',title=ds+' — '+title);ax.grid(alpha=.2)
        h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=2,fontsize=9);save(fig,'QUERY_SHARING.png')
    if targets:
        fig,axs=plt.subplots(1,3,figsize=(17,6));order=['rabitq_individual','fp16','unfused','ours']
        for ax,ds in zip(axs,CONFIG):
            rr=[next((t for t in targets if t['dataset']==ds and t['method']==m),None) for m in order]
            vals=[t['speedup_vs_individual'] if t and t['speedup_vs_individual'] is not None else np.nan for t in rr]
            bars=ax.bar(range(4),vals,color=[COLORS[m] for m in order])
            for bar,v in zip(bars,vals):
                if np.isfinite(v):ax.text(bar.get_x()+bar.get_width()/2,v,f'{v:.2f}×',ha='center',va='bottom')
            ax.set_xticks(range(4),['\n'.join(textwrap.wrap(NAMES[m],20)) for m in order],fontsize=8)
            ax.set(title=ds,ylabel='Speedup vs individual');ax.margins(y=.2);ax.grid(axis='y',alpha=.2)
        fig.suptitle('Threshold-qualified four-step comparison (actual recalls differ)');save(fig,'STEP_ABLATION.png')
        fig,axs=plt.subplots(1,3,figsize=(17,6));sc=list(STAGES)
        palette=plt.get_cmap('tab20')
        for ax,ds in zip(axs,CONFIG):
            bottom=np.zeros(4)
            for i,st in enumerate(sc):
                vals=[sum(s['mean_ms'] for s in stages if s['experiment']=='E2' and s['dataset']==ds and s['method']==m and s['stage']==st) for m in order]
                if any(vals):ax.bar(range(4),vals,bottom=bottom,color=palette(i),label=STAGES[st]);bottom+=vals
            ax.set_xticks(range(4),['\n'.join(textwrap.wrap(NAMES[m],20)) for m in order],fontsize=8);ax.set(title=ds,ylabel='CUDA-event stage time (ms)')
        h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=4,fontsize=8);save(fig,'STAGE_TIMES.png')
    if e3:
        fig,axs=plt.subplots(1,2,figsize=(12,5));summary=[]
        for ax,key,title in [(axs[0],'qps','Complete QPS'),(axs[1],'stage1_ms','Stage 1 time (ms)')]:
            for offset,qt,color in [(-.18,16,'#E69F00'),(.18,32,'#0072B2')]:
                vals=[]
                for ds in ('LAION','COHERE'):
                    rr=[p for p in e3 if p['dataset']==ds and p['qt']==qt]
                    st=[s for s in stages if s['experiment']=='E3' and s['dataset']==ds and s['qt']==qt and s['stage']=='stage1']
                    vals.append((rr[0]['qps'] if key=='qps' and rr else st[0]['mean_ms'] if key=='stage1_ms' and st else np.nan))
                ax.bar(np.arange(2)+offset,vals,width=.36,color=color,label='QT='+str(qt))
            ax.set_xticks([0,1],['LAION','COHERE']);ax.set_ylabel(title);ax.legend();ax.grid(axis='y',alpha=.2)
        fig.suptitle(NAMES['ours']+' — query sharing ablation');save(fig,'QT_ABLATION.png')
    profiles=[];kernels=[];categories=[];models=[];geometry=[];phases=[]
    for p in sorted((OUT/'profiles').glob('*/*/RESULT.json')):
        ds,m=p.parts[-3:-1];v=json.loads(p.read_text());profiles.append(dict(dataset=ds,method=m,**v));sources[str(p)]=file_sha(p)
        for fname,dest in [('KERNELS.csv',kernels),('KERNEL_CATEGORIES.csv',categories)]:
            with (p.parent/fname).open() as f:dest.extend(dict(dataset=ds,**r) for r in csv.DictReader(f))
        mm=json.loads((p.parent/'MEMORY_MODEL.json').read_text());models.append(dict(mm,**{k:v[k] for k in v if k.startswith('modeled_') or k=='profiled_scan_ms_per_query'}))
        db=sqlite3.connect(str(Path(v['rep_file']).with_suffix('.sqlite')))
        sql='SELECT s.value,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,k.registersPerThread,k.dynamicSharedMemory,COUNT(*),SUM(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id GROUP BY s.value,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,k.registersPerThread,k.dynamicSharedMemory'
        for name,gx,gy,gz,bx,by,bz,reg,smem,count,ns in db.execute(sql):
            if any(token in name for token in ('head_scan','fused_rank','computeInnerProductsWithLUT16')):
                geometry.append(dict(dataset=ds,method=m,kernel=name,grid_blocks=gx*gy*gz,threads_per_block=bx*by*bz,registers_per_thread=reg,dynamic_shared_bytes=smem,launches=count,mean_kernel_ms=ns/count/1e6))
        ranges=list(db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'formal_query_%' ORDER BY start"))
        assert len(ranges)==3
        phase_raw=[]
        for start,end,label in ranges:
            kk=list(db.execute('SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id WHERE k.start>=? AND k.end<=? ORDER BY k.start',(start,end)))
            primary=[k for k in kk if ('head_scan' in k[2] if m=='ours' else 'computeInnerProductsWithLUT16OptBlockSort' in k[2])]
            assert len(primary)==1
            first,last=primary[0][:2]
            accum={}
            for st,en,name in kk:
                if 'head_scan' in name:phase='Stage 1 head scan'
                elif 'fused_rank' in name:phase='Fused merge + rerank'
                elif 'computeInnerProductsWithLUT16OptBlockSort' in name:phase='RaBitQ scan + local selection'
                elif en<=first:phase='Pre-scan query preparation / routing'
                elif st>=last:phase='Post-scan merge / output'
                else:raise AssertionError('unexpected overlapping primary scan')
                ns,count=accum.get(phase,(0,0));accum[phase]=(ns+en-st,count+1)
            for phase,(ns,count) in accum.items():phase_raw.append(dict(dataset=ds,method=m,query=label,phase=phase,total_ns=ns,launches=count))
        csv_write(p.parent/'KERNEL_PHASES_RAW.csv',present(phase_raw))
        for phase in dict.fromkeys(r['phase'] for r in phase_raw):
            rr=[r for r in phase_raw if r['phase']==phase]
            phases.append(dict(dataset=ds,method=m,phase=phase,milliseconds_per_query=sum(r['total_ns'] for r in rr)/3/1e6,launches_per_query=sum(r['launches'] for r in rr)/3,time_share_pct=sum(r['total_ns'] for r in rr)/(v['gpu_kernel_sum_ms_per_query']*3e6)*100))
        assert sum(r['launches'] for r in phase_raw)==v['total_kernel_launches']
        db.close()
    csv_write(OUT/'KERNEL_PHASES.csv',present(phases))
    csv_write(OUT/'KERNEL_LAUNCH_GEOMETRY.csv',present(geometry))
    csv_write(OUT/'KERNELS.csv',present(kernels));csv_write(OUT/'KERNEL_CATEGORIES.csv',present(categories));csv_write(OUT/'MEMORY_READ_MODEL.csv',present(models))
    if profiles:
        fig,axs=plt.subplots(1,3,figsize=(15,5));cats=list(dict.fromkeys(r['category'] for r in categories))
        for ax,ds in zip(axs,CONFIG):
            bottom=np.zeros(2)
            for i,cat in enumerate(cats):
                val=[sum(float(r['time_share_pct']) for r in categories if r['dataset']==ds and r['method']==m and r['category']==cat) for m in ('ours','rabitq_individual')]
                ax.bar([0,1],val,bottom=bottom,color=plt.get_cmap('tab20')(i),label=cat);bottom+=val
            ax.set_xticks([0,1],['\n'.join(textwrap.wrap(NAMES[m],25)) for m in ('ours','rabitq_individual')]);ax.set(title=ds,ylabel='Share of summed GPU kernel time (%)',ylim=(0,105))
        h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=4,fontsize=8);save(fig,'KERNEL_TIME_SHARE.png')
        fig,axs=plt.subplots(1,2,figsize=(13,5))
        for off,m in [(-.18,'ours'),(.18,'rabitq_individual')]:
            rr=[next((p for p in profiles if p['dataset']==ds and p['method']==m),None) for ds in CONFIG]
            for ax,key,title in [(axs[0],'total_kernel_launches','GPU kernel launches / query'),(axs[1],'gpu_kernel_sum_ms_per_query','Summed kernel time / query (ms)')]:
                vals=[(p[key]/3 if key=='total_kernel_launches' else p[key]) if p else np.nan for p in rr]
                bars=ax.bar(np.arange(3)+off,vals,width=.36,color=COLORS[m],label=NAMES[m]);ax.set_xticks(range(3),list(CONFIG));ax.set_ylabel(title)
                for b,v in zip(bars,vals):
                    if np.isfinite(v):ax.text(b.get_x()+b.get_width()/2,v,f'{v:.3g}',ha='center',va='bottom',fontsize=9)
        h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=2);save(fig,'KERNEL_LAUNCHES.png')
        fig,axs=plt.subplots(1,3,figsize=(15,5))
        for ax,ds in zip(axs,CONFIG):
            for i,m in enumerate(('ours','rabitq_individual')):
                rr=[r for r in models if r['dataset']==ds and r['method']==m]
                if not rr:continue
                r=rr[0];lo=r['modeled_read_lower_bytes']/2**20;hi=r['modeled_read_upper_bytes']/2**20
                ax.bar(i,lo,color=COLORS[m]);ax.bar(i,hi-lo,bottom=lo,facecolor='none',edgecolor=COLORS[m],hatch='//')
            ax.set_xticks([0,1],['\n'.join(textwrap.wrap(NAMES[m],25)) for m in ('ours','rabitq_individual')]);ax.set(title=ds,ylabel='Scoped logical read model (MiB)')
        fig.suptitle('Main payload model: solid = mandatory; hatched = conditional upper bound (not DRAM counters)');save(fig,'MEMORY_READ_MODEL.png')
    txt='# Why faster than cuVS IVF-RaBitQ\n\n'
    txt+=f'Completed query pipelines: {len(results)}/14; complete-QPS points: {len(points)}/208; Nsight Systems profiles: {len(profiles)}/6.\n\n'
    txt+='Same original native cuVS centers/labels and validated hashes; original independent queries and exact cosine Top-10 GT. '+CAP+'\n\n'
    txt+='E1 budgets stay fixed at LAION32/Cohere96 for every batch; small-batch Recall is reported without retuning. E2 sweeps all13 approved budgets and selects fastest measured mean-Recall qualifying points (.95/.95/.90), no interpolation. The two directional Recall ranges and qualification flags are retained. E3 uses one prepared index for both QT variants. Complete QPS uses 2 warmups + 3×3 synchronized wall-clock per direction, GPU FP32 query to GPU Top10.\n\n'
    if len(points)==208:
        txt+='## Observed attribution\n\n'
        for ds in CONFIG:
            rr={p['method']:p for p in targets if p['dataset']==ds}
            if all(m in rr for m in ('rabitq_individual','fp16','unfused','ours')):
                a=rr['fp16']['qps']/rr['rabitq_individual']['qps'];b=rr['unfused']['qps']/rr['fp16']['qps'];c=rr['ours']['qps']/rr['unfused']['qps']
                txt+=f'- {ds}: representation/cluster-centric implementation step {a:.3f}×; additional STPQ step {b:.3f}×; fused merge/rerank step {c:.3f}×. Cumulative Ours/individual = {a*b*c:.3f}× at the prescribed threshold.\n'
        txt+='\n'
        for ds in ('LAION','COHERE'):
            rr={(p['method'],p['batch']):p for p in speedups if p['dataset']==ds}
            a=rr['ours',1];b=rr['ours',10000]
            txt+=f'- {ds}: Ours/individual changes from {a["speedup_vs_rabitq_individual"]:.3f}× at batch1 to {b["speedup_vs_rabitq_individual"]:.3f}× at batch10000. These points use identical fixed search budgets; report the actual recalls in the batch table.\n'
        for q in qt_summary:
            txt+=f'- {q["dataset"]}: QT32/QT16 complete-query speedup {q["complete_speedup_qt32_vs16"]:.3f}×; Stage1 speedup {q["stage1_speedup_qt32_vs16"]:.3f}×; modeled head-candidate payload requests reduced {q["head_read_reduction"]:.3f}×. Request reduction is not the same as DRAM traffic reduction.\n'
        txt+='\nThese adjacent factors are measured implementation contrasts. They need not be independent or imply that each mechanism yields the same factor in other configurations.\n\n'
    txt+='## E2 four-step results\n\n'+mdtable(targets,['dataset','method','top_c','recall','recall_min','qps','group_mean_sd_s','speedup_vs_individual'],['Dataset','Method','Budget','Recall','Min directional recall','QPS','Group-mean SD (s)','Speedup vs individual'])
    txt+='\nThe first step changes representation and architecture together; it is not a Tensor-Core-only causal effect. STPQ includes head dimensionality reduction, two-stage selection and tail scoring. Fusion compares the same representation and Stage1, with Top-R/Top10 equality checks. tc2000 uses the existing unfused capacity fallback. MATCHED_BUDGET.csv supplies the additional common-budget comparison.\n\n'
    txt+='## E1 batch scaling and sharing\n\n'+mdtable(speedups,['dataset','method','batch','top_c','recall','qps','speedup_vs_rabitq_individual','speedup_vs_rabitq_fast'],['Dataset','Method','Batch','Budget','Recall','QPS','vs individual','vs fast'])
    txt+='\nSHARING.csv distinguishes cluster-level mean queries from effective queries per productive block. Cluster sharing=sum(m_c)/number of visited clusters; block sharing=sum(m_c on nonempty clusters)/sum(ceil(m_c/QT)). Native per-pair blocks have QT1; Ours/FP16 QT32. Guard blocks do not contribute.\n\n'
    txt+='## E3 QT comparison\n\n'+mdtable(e3,['dataset','method','qt','top_c','recall','qps'],['Dataset','Method','QT','Budget','Recall','QPS'])
    txt+='\n'+mdtable(qt_summary,['dataset','qt16_stage1_ms','qt32_stage1_ms','complete_speedup_qt32_vs16','stage1_speedup_qt32_vs16','head_read_reduction'],['Dataset','QT16 Stage1 ms','QT32 Stage1 ms','QT32 complete speedup','QT32 Stage1 speedup','Head payload read reduction'])
    txt+='\nSTAGES.csv includes separate Stage1 times. QT16/32 also changes block resource use and occupancy; timing alone does not isolate all causes.\n\n'
    volatile=[p for p in points if p['group_mean_max_s']>5*p['group_mean_min_s'] or p['group_mean_sd_s']>.2*p['seconds']]
    if volatile:
        txt+='## Timing variability retained\n\n'
        txt+='The following points have group-mean max/min above5× or group-mean sample SD above20% of the mean. All groups remain in the arithmetic mean as prescribed; no trimming or best-direction substitution. These ratios should not be interpreted as stable microarchitecture effects. Group means each cover3 calls, not individual-call distributions.\n\n'
        txt+=mdtable(volatile,['experiment','dataset','method','batch','top_c','group_mean_min_s','group_mean_max_s','qps'],['Experiment','Dataset','Method','Batch','Budget','Min group mean (s)','Max group mean (s)','QPS'])+'\n'
    txt+='## E4 microarchitecture diagnostics\n\nNo ncu executable was found; the driver permits non-admin profiling (RmProfilingAdminOnly=0). Tool absence is not a permission-denied result. DRAM read bytes, L2 hit rate and Tensor Core activity are unavailable, never replaced with modeled values.\n\n'
    txt+='Nsight Systems captures3 complete calls after2 warmups via cudaProfilerStart/Stop, with CPU sampling disabled. Kernel names, launch counts, summed durations and percentage shares are in KERNELS.csv/KERNEL_CATEGORIES.csv. They come from separate profiled calls and are never used to calculate complete-QPS points. CUDA-event stage intervals can include launch gaps; summed kernel times are a different metric.\n\n'
    if len(profiles)==6:
        for ds in CONFIG:
            rr={p['method']:p for p in profiles if p['dataset']==ds}
            native_scan=next(c for c in categories if c['dataset']==ds and c['method']=='rabitq_individual' and c['category']=='RaBitQ scan + local selection')
            own_scan=sum(float(c['milliseconds_per_query']) for c in categories if c['dataset']==ds and c['method']=='ours' and c['category'] in ('Stage 1 head scan','Fused merge + rerank'))
            txt+=f'- {ds}: native scan/local-selection kernel takes {float(native_scan["milliseconds_per_query"]):.3f}ms/query ({float(native_scan["time_share_pct"]):.2f}% of its summed GPU kernel time); Ours head scan + fused merge/rerank takes {own_scan:.3f}ms/query. Total GPU kernel launches/query: Ours {rr["ours"]["total_kernel_launches"]/3:g}, native {rr["rabitq_individual"]["total_kernel_launches"]/3:g}.\n'
        txt+='\nOurs does not have fewer total kernel launches in these traces. The observed advantage is concentrated in scan work and its organization, with the STPQ and fusion contributions measured separately above. Trace timing is a separate run and is not substituted for the wall-clock speedup.\n\n'
    txt+=mdtable(profiles,['dataset','method','total_kernel_launches','gpu_kernel_sum_ms_per_query','modeled_effective_read_lower_GBs','modeled_effective_read_upper_GBs'],['Dataset','Method','Launches / 3 queries','Kernel ms / query','Modeled read GB/s lower','Modeled read GB/s upper'])
    txt+='\nMEMORY_READ_MODEL.csv gives exact routed-workload main-payload formulas and bounds, NOT total memory traffic or physical DRAM transactions. Native short codes/factors and per-pair LUT loads are mandatory; dynamic threshold survivors make long-code/factor/ID/query reads conditional, bounded by0 and all visited candidates. Ours models head/query and actual Top-R tail loads; source-level scale loads and distinct scale payload are separate. Routing, metadata, heap, atomics, writes and global merge traffic are excluded. Modeled effective GB/s divides these bytes by corresponding profiled scan time and can exceed physical DRAM bandwidth due to reuse/cache effects. PROTOCOL.md states formulas and scopes.\n\n'
    if phases:
        txt+='\n### GPU kernel time by query phase\n\nThese are summed kernel-active durations inside each of the3 NVTX query ranges, partitioned before/main/after the primary scan. They exclude host launch gaps and do not replace CUDA-event stage intervals or wall-clock QPS.\n\n'
        txt+=mdtable(phases,['dataset','method','phase','milliseconds_per_query','launches_per_query','time_share_pct'],['Dataset','Method','Phase','GPU kernel ms/query','Launches/query','Kernel time share (%)'])+'\n'
    if geometry:
        txt+='\n### Main scan kernel launch geometry\n\nKernel launches and CUDA thread blocks are different counts. Each scan call launches one scan kernel containing the following number of blocks; Ours includes guard blocks beyond its productive query tiles. Register/shared-memory metadata is not a measurement of Tensor Core activity.\n\n'
        txt+=mdtable(geometry,['dataset','method','kernel','grid_blocks','threads_per_block','registers_per_thread','dynamic_shared_bytes','launches'],['Dataset','Method','Kernel','Blocks/launch','Threads/block','Registers/thread','Dynamic shared bytes/block','Launches / 3 queries'])+'\n'
    if kernels:
        tops=[]
        for ds in CONFIG:
            for m in ('ours','rabitq_individual'):
                rr=sorted([k for k in kernels if k['dataset']==ds and k['method']==m],key=lambda k:-int(k['total_ns']))[:3]
                tops+=rr
        txt+='\n### Three largest kernels per profile\n\n'+mdtable(tops,['dataset','method','kernel','launches_per_query','milliseconds_per_query','time_share_pct'],['Dataset','Method','Kernel','Launches/query','ms/query','GPU kernel time share (%)'])+'\n'
    txt+='All figures use original measurements, high-contrast colors and PNG only; no polished inputs. Source, partition, native-library hashes and GPU interference checks are retained. No root production or cuVS core source is modified.\n'
    (OUT/'REPORT.md').write_text(txt);dump(OUT/'SOURCES.json',sources)

if __name__=='__main__':main()
