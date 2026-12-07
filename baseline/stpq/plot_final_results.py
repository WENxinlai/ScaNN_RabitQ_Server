"""CPU-only presentation of completed stage-2 records. Historical PNGs untouched."""
import csv,hashlib,json,math,textwrap
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from baseline.stpq.plot_style import style,bar_kwargs,line_kwargs,frontier,PARTITION_ORDER,QUERY_ORDER
ROOT=Path(__file__).resolve().parents[2]

def write_csv(path,rows):
    if not rows:return
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n');w.writeheader();w.writerows(rows)

def panels(datasets):
    cols=min(3,len(datasets));fig,axes=plt.subplots(math.ceil(len(datasets)/cols),cols,figsize=(7*cols,6.2*math.ceil(len(datasets)/cols)),squeeze=False)
    for ax in axes.flat[len(datasets):]:ax.axis('off')
    return fig,list(axes.flat)

def bars(out,rows,datasets,key,title,ylabel,name,context='partition',sd=None):
    if not rows:return
    fig,axes=panels(datasets)
    order=PARTITION_ORDER if context=='partition' else QUERY_ORDER
    methods=[m for m in order if any(r['method']==m for r in rows)]
    handles=[Patch(label=style(m,context).label,**bar_kwargs(m,context)) for m in methods]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.955),ncol=4,fontsize=9)
    fig.suptitle(title,fontsize=16,y=.995)
    for ax,ds in zip(axes,datasets):
        rr=sorted([r for r in rows if r['dataset']==ds],key=lambda r:order.index(r['method']))
        for i,r in enumerate(rr):
            value=r.get(key)
            if value is None:
                ax.text(i,.025,'N/A',transform=ax.get_xaxis_transform(),ha='center',fontweight='bold');continue
            b=ax.bar(i,value,yerr=r.get(sd,0) if sd else None,capsize=3,**bar_kwargs(r['method'],context,ds))
            ax.bar_label(b,labels=[f'{value:.2f}'],padding=4,fontsize=9)
        ax.set_xticks(range(len(rr)),[textwrap.fill(style(r['method'],context,ds).label,23) for r in rr],rotation=32,ha='right',fontsize=9)
        ax.set(title=ds,ylabel=ylabel)
        top=max((r[key]+(r.get(sd,0) or 0) if sd else r[key] for r in rr if r.get(key) is not None),default=1)
        ax.set_ylim(0,max(top*1.22,1e-6));ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.tight_layout(rect=(0,0,1,.84 if len(datasets)<=3 else .89));fig.savefig(out/name,dpi=180);plt.close(fig)

def render(out,partition,index,points,stages,datasets):
    out.mkdir(parents=True,exist_ok=True)
    bars(out,partition,datasets,'mean_s','Partition Preparation Time (Training + Final Assignment + Layout)','Seconds; mean ± SD, 3 builds','PARTITION_TIME.png',sd='std_s')
    bars(out,partition,datasets,'peak_gib','Partition Construction: Active GPU Memory Peak','GiB (includes input; excludes pool reservation)','PARTITION_PEAK_MEMORY.png')
    bars(out,index,datasets,'build_mean_s','End-to-End Index Build Time (Partition + Encoding/Quantization + Layout)','Seconds; mean ± SD','BUILD_TIME.png','query','build_sd_s')
    bars(out,index,datasets,'resident_mib','Query-Ready Index Storage (Not Construction Peak)','MiB; required storage / documented allocator estimates','INDEX_MEMORY.png','query')
    write_csv(out/'PARTITION_SUMMARY.csv',partition);write_csv(out/'INDEX_SUMMARY.csv',index)
    write_csv(out/'ALL_QUERY_POINTS.csv',points)
    if points:
        fig,axes=plt.subplots(len(datasets),2,figsize=(14,3.8*len(datasets)),squeeze=False);drawn=[]
        for row,ds in enumerate(datasets):
            for ax,b in zip(axes[row],[1000,10000]):
                if ds=='GIST' and b==10000:ax.axis('off');continue
                for method in QUERY_ORDER:
                    rr=frontier([r for r in points if r['dataset']==ds and r['method']==method and r['batch']==b])
                    if rr:
                        ax.plot([r['recall'] for r in rr],[r['qps'] for r in rr],**line_kwargs(method))
                        drawn.extend(rr)
                ax.set(xlabel='recall@10',ylabel='QPS',yscale='log',xlim=(.85,1),title=f'{ds}, batch={b}');ax.grid(alpha=.2,which='both')
        handles,labels=[],[]
        for ax in axes.flat:
            h,l=ax.get_legend_handles_labels()
            for hh,ll in zip(h,l):
                if ll not in labels:handles.append(hh);labels.append(ll)
        fig.legend(handles,labels,loc='upper center',ncol=3,fontsize=10)
        fig.text(.5,.005,'Strict Pareto frontier over measured points; no smoothing. SIFT: Ours / E-means use FP16 fallback.',ha='center',fontsize=10)
        fig.tight_layout(rect=(0,.025,1,.94 if len(datasets)>3 else .90));fig.savefig(out/'QPS_RECALL.png',dpi=180);plt.close(fig)
        write_csv(out/'PLOT_QUERY_POINTS.csv',drawn)
    if stages:
        rr=[r for r in stages if r['top_c']==64]
        if rr:
            keys=['preprocess','coarse','routing','stage1','scan','merge','stage2','merge_rerank']
            labels=['Query preprocessing','Cluster selection','Task preparation','Head scan','Full scan','Candidate merge','Tail rerank','Fused merge + rerank']
            colors=['#0072B2','#E69F00','#56B4E9','#009E73','#F0E442','#000000','#CC79A7','#D55E00']
            fig,ax=plt.subplots(figsize=(max(14,len(rr)*.65),7));bottom=np.zeros(len(rr))
            for k,l,c in zip(keys,labels,colors):
                v=np.array([r.get(k,0) for r in rr]);ax.bar(range(len(rr)),v,bottom=bottom,color=c,label=l);bottom+=v
            ax.set_xticks(range(len(rr)),[f"{r['dataset']} b{r['batch']}\n"+textwrap.fill(style(r['method'],dataset=r['dataset']).label,22) for r in rr],rotation=45,ha='right',fontsize=8)
            ax.set_ylabel('CUDA event ms (diagnostic only, top_c=64)');ax.legend(loc='upper center',bbox_to_anchor=(.5,1.18),ncol=4)
            fig.tight_layout();fig.savefig(out/'QUERY_STAGES.png',dpi=150);plt.close(fig)

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--scopes',nargs='+',default=['stage2_local','stage2_text']);p.add_argument('--out',default='V100/e2e_final/presentation');a=p.parse_args()
    out=ROOT/a.out;out.mkdir(parents=True,exist_ok=True)
    part=[];index=[];points=[];stages=[];quality=[];sources={};status=[]
    for scope in a.scopes:
        src=ROOT/'V100/e2e_final'/scope
        correction=src/'setup/CAGRA_MEMORY_CORRECTION.json'
        corr=json.loads(correction.read_text())['builds'] if correction.exists() else {}
        if correction.exists():sources[str(correction.relative_to(ROOT))]=hashlib.sha256(correction.read_bytes()).hexdigest()
        for kind in ['partition','query']:
            for path in sorted((src/kind).glob('*/*/RESULT.json')):
                raw=path.read_bytes();sources[str(path.relative_to(ROOT))]=hashlib.sha256(raw).hexdigest();z=json.loads(raw);ds=z.get('dataset',path.parent.parent.name);m=z.get('method',path.parent.name)
                status.append(dict(dataset=ds,method=m,kind=kind,status=z['status']))
                if z['status']!='complete':continue
                bb=z['builds']
                if kind=='partition':
                    assert len(bb)==3,(path,len(bb))
                    tt=[b['times']['total_partition_time'] for b in bb];pp=[b.get('peak_active_bytes') for b in bb]
                    cl=[q['clusters'] for q in z['quality']]
                    part.append(dict(dataset=ds,method=m,label=style(m,'partition').label,mean_s=float(np.mean(tt)),std_s=float(np.std(tt,ddof=1)),peak_gib=max(pp)/2**30 if all(v is not None for v in pp) else None,repeats=3,cv=float(np.mean([c['cluster_size_cv'] for c in cl])),max_cluster=max(c['max_cluster_size'] for c in cl),empty=max(c['empty_clusters'] for c in cl),parameters=json.dumps(bb[0]['config']),source=str(path.relative_to(ROOT))))
                    quality.extend(dict(dataset=ds,method=m,label=style(m,'partition').label,trial=q['trial'],**r) for q in z['quality'] for r in q['points'])
                else:
                    points.extend(z['points']);stages.extend(dict(dataset=ds,method=m,**r) for r in z.get('diagnostics',[]))
                    b=dict(bb[0])
                    if m=='cagra' and 'total_resident_bytes' not in b and ds in corr:b.update(corr[ds][0])
                    size=b.get('total_resident_bytes',b.get('resident_allocator_bytes',b.get('index_device_used_difference_bytes')))
                    tt=[b['total_build_s'] for b in bb]
                    index.append(dict(dataset=ds,method=m,label=style(m,dataset=ds).label,build_mean_s=float(np.mean(tt)),build_sd_s=float(np.std(tt,ddof=1)),resident_mib=size/2**20 if size is not None else None,resident_kind=b.get('resident_kind','Required tensors, deduplicated storage'),source=str(path.relative_to(ROOT))))
    datasets=[d for d in ['SIFT','LAION','GIST','COHERE','OPENAI'] if any(r['dataset']==d for r in part)]
    render(out,part,index,points,stages,datasets)
    # Three local datasets have a compact meeting-friendly view.
    local=[d for d in datasets if d in ['SIFT','LAION','GIST']];sub=out/'local';sub.mkdir(exist_ok=True)
    bars(sub,part,local,'mean_s','Partition Preparation Time (Training + Final Assignment + Layout)','Seconds; mean ± SD, 3 builds','PARTITION_TIME.png',sd='std_s')
    bars(sub,part,local,'peak_gib','Partition Construction: Active GPU Memory Peak','GiB (includes input; Faiss N/A)','PARTITION_PEAK_MEMORY.png')
    write_csv(out/'PARTITION_QUALITY.csv',quality);write_csv(out/'STATUS.csv',status)
    (out/'SOURCES.json').write_text(json.dumps(sources,indent=2)+'\n')
    # Keep compact immutable source records alongside plotted CSVs for Git readers.
    for rel in sources:
        target=out/'source_records'/Path(rel).relative_to('V100/e2e_final')
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/rel).read_bytes())
    lines=['# 分区与端到端结果：统一绘图版本','',
        '本目录从已完成RESULT.json重新生成，不执行新性能实验，不改历史图。SOURCES.json记录输入hash；未知值为N/A。',
        '旧partition_opt/e2e中的Spherical KMeans是自有受控GPU实现（最多100轮），Warm only为球面热启动20轮、refine=0，仍有最终各向异性分配。该旧图没有Faiss。',
        '本图来自阶段2A：自有ordinary/spherical与Faiss均20轮，球面frac=1/.5；cuVS hierarchical原生100轮，E-means原生5 epochs，CG3为15轮球面+3轮精修。不同算法预算明确记录，不解释为同数学工作量微基准。',
        '分区时间包含抽样、训练、最终全量分配、倒排整理/工作区及同步；排除IO、共同归一化、初始H2D、JIT与量化。Faiss内部CPU更新和搬运计入。该口径不能标Clustering Only。',
        'PARTITION_PEAK_MEMORY是构建活跃峰值，含输入；不是最终分区存储。Faiss原生分配未被Torch覆盖，N/A。GPU进程采样峰值单独报告，见 ../partition_memory_diagnostic/REPORT.md，不与活跃峰值混合。',
        'INDEX_MEMORY是完整查询索引常驻量，CAGRA补计所需原始FP32向量；其他不透明cuVS采用分配器估计。精确口径见INDEX_SUMMARY.csv。',
        'SIFT的Ours/E-means查询走FP16回退，Ours与同分区FP16共用测量。未完成/不支持项见STATUS.csv，不填0。',
        'Okabe-Ito只有8个基础颜色。全局固定颜色与marker/hatch/linestyle组合；超过8方法时使用不同形状/纹理区分，不能保证无限种唯一颜色。','',
        '|数据集|方法|分区时间s（均值±SD）|活跃峰值GiB|CV|最大簇|', '|---|---|---:|---:|---:|---:|']
    for r in part:lines.append(f"|{r['dataset']}|{r['label']}|{r['mean_s']:.3f} ± {r['std_s']:.3f}|{r['peak_gib'] if r['peak_gib'] is not None else 'N/A'}|{r['cv']:.3f}|{r['max_cluster']}|")
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('Rendered',len(part),'partition configurations and',len(index),'completed query builds to',out)
if __name__=='__main__':main()
