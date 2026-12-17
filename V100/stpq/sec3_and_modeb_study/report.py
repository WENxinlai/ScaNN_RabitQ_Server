"""Aggregate measured rows and render the requested new-only artifacts."""
import argparse
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *
from baseline.stpq.equal_bit_offline.common import archived

def read(path):return json.loads(Path(path).read_text())

def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])+'\n'

def num(x,fmt='.5f'):
    return 'N/A' if x is None or x=='' else format(float(x),fmt)

def spectra():
    inv=read(OUT/'DATASET_INVENTORY.json');data=[read(OUT/'spectra'/f"{r['dataset']}.json") for r in inv['selected_datasets']]
    dump(OUT/'RESIDUAL_SPECTRA_MULTI_DATASET.json',dict(datasets=data,inventory_sha256=file_sha(OUT/'DATASET_INVENTORY.json'),
        primary_definition='Centered residual covariance; separately retain uncentered second-moment energy.',
        scope='Archived full-base spherical partition for LAION/Cohere/GIST; fresh sampled spherical K2000 for extras. Extra embeddings are supplementary, not additional standard ANN benchmarks.'))
    fig,ax=plt.subplots(figsize=(13,9));colors=plt.get_cmap('tab20').colors
    for i,r in enumerate(data):
        label=r['dataset'].replace('SUPP_','').replace('_openai_clip-vit-large-patch14',' (CLIP)').replace('_gemma_7b_256_mean',' (Gemma)').replace('_gemma_7b_100_mean',' (Gemma)').replace('_gemma_7b_64_mean',' (Gemma)')
        d=len(r['centered_variance']['eigenvalues']);yy=np.r_[0,r['centered_variance']['cumulative']]
        color=colors[(i*2)%20 if i<10 else (i*2+1)%20]
        if i>=10:color=tuple(v*.72 for v in color)
        ax.plot(np.arange(d+1)/d*100,yy*100,label=label,color=color,
            linestyle=['-','--','-.',':'][i//8],linewidth=2.2 if i<8 else 1.5)
    ax.set(xlim=(0,100),ylim=(0,100),xlabel='Retained dimensions (% of D)',ylabel='Cumulative residual variance (%)',
        title='Residual PCA spectra across available datasets')
    ax.grid(alpha=.25);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),ncol=4,fontsize=8)
    fig.text(.5,.015,'Centered covariance; observed eigenvalue prefixes. Main 3: archived spherical partitions; extras: up to 100K sampled base rows.',ha='center',fontsize=9)
    fig.subplots_adjust(bottom=.32);fig.savefig(OUT/'MULTI_DATASET_RESIDUAL_PCA.png',dpi=180);plt.close(fig)
    return data

def measured_rows():
    locked=read(OUT/'SELECTION_LOCK.json');rows=[]
    native_source=ROOT/'V100/stpq/p2a_validation/INTERLEAVED_MAIN_BENCH.csv'
    old=list(csv.DictReader(native_source.open()))
    for spec in locked['rows']:
        row=dict(spec)
        if spec['status']=='selected':
            path=OUT/'offline'/spec['dataset']/'configs'/spec['config_id']/'RESULT.json';r=read(path)
            row.update({k:v for k,v in r.items() if k not in ('recalls','bias_stats')});row['source']=str(path.relative_to(ROOT));row['source_sha256']=file_sha(path)
            row['status']='measured';row['top_c'],row['R'],row['local_k']=BUDGET[spec['dataset']]
        rows.append(row)
    for ds in DATASETS:
        p=OUT/'offline'/ds/'FP16_REFERENCE.json';r=read(p);r.update(status='measured',source=str(p.relative_to(ROOT)),source_sha256=file_sha(p));rows.append(r)
        native=next(r for r in old if r['dataset']==ds and r['method']=='rabitq_individual');stats=archived(ds,'rabitq_individual')
        rows.append(dict(dataset=ds,scheme='cuVS_RaBitQ_individual',status='archived',code_bits_per_dim=8,
            resident_mib=float(native['resident_mib']),mem_ratio_vs_rabitq=1.,neighbor_rmse=stats['neighbor_rmse'],final_recall10=float(native['recall']),
            source=str(native_source.relative_to(ROOT)),source_sha256=file_sha(native_source),
            error_source='V100/stpq/pure_quant_comparison/SUMMARY.csv',error_source_sha256=file_sha(ROOT/'V100/stpq/pure_quant_comparison/SUMMARY.csv'),
            archived_recall_min=float(native['recall_min']),archived_recall_max=float(native['recall_max']),
            top_c=BUDGET[ds][0],note='Archived recall and RMSE come from separate verified experiments on the same fixed partition; not a fresh joint measurement.'))
    for ds in DATASETS:
        uniform=next(r for r in rows if r['dataset']==ds and r['scheme']=='Uniform8')
        native=next(r for r in rows if r['dataset']==ds and r['scheme']=='cuVS_RaBitQ_individual')
        for r in rows:
            if r['dataset']!=ds:continue
            if r.get('base_residual_normalized_mse') is not None:r['measured_mse_ratio_vs_uniform8']=r['base_residual_normalized_mse']/uniform['base_residual_normalized_mse']
            if r.get('neighbor_rmse') is not None:r['neighbor_rmse_ratio_vs_native']=r['neighbor_rmse']/native['neighbor_rmse']
    csv_write(OUT/'MODEB_TEMPLATE_STUDY.csv',rows);return rows

def observations():
    data=[read(OUT/'observations'/ds/'RESULT.json') for ds in DATASETS];locked=read(OUT/'SELECTION_LOCK.json');beta=[];comparisons=[]
    for ds in DATASETS:
        row=next(r for r in locked['rows'] if r['dataset']==ds and r['scheme']=='deployed_v3')
        p=OUT/'offline'/ds/'configs'/row['config_id']/'RESULT.json';r=read(p)
        for st in r['bias_stats']:
            nq=st['query_count'];on=next(v for v in r['recalls'] if v['query_count']==nq and v['beta_mode']=='delta' and v['beta_head_enabled'])
            off=next(v for v in r['recalls'] if v['query_count']==nq and v['beta_mode']=='delta' and not v['beta_head_enabled'])
            beta.append(dict(dataset=ds,config_id=row['config_id'],**st,
                all_query_recall_beta_off=off['final_recall10'],all_query_recall_beta_on=on['final_recall10'],
                all_query_recall_gain_pp=100*(on['final_recall10']-off['final_recall10']),
                all_query_stage1_coverage_beta_off=off['stage1_recall10_in_R'],all_query_stage1_coverage_beta_on=on['stage1_recall10_in_R'],
                note='Recall columns use the complete batch, while score RMSE uses the named subgroup; no subgroup Recall is implied.'))
    for r in data:comparisons.extend(r['partition_comparison'])
    dump(OUT/'SEC3_OBSERVATIONS.json',dict(datasets=data,beta_head_ablation=beta,
        definitions=dict(sharing='Number of distinct probing queries per active cluster; NOT block occupancy.',
        logical_work='sum(query_hits_per_cluster * actual_cluster_size); not measured memory traffic.',
        q_minus_c='Primary: GT Top1 database vector cluster; secondary: query nearest L2 center.',
        candidate_coverage='GT Top10 membership in probed clusters, independent of quantization/scanning kernel.',
        partition_pairing='P2B same-round pairs on LAION/Cohere; GIST cross-round original-native comparison explicitly uncontrolled.')))
    csv_write(OUT/'BETA_HEAD_ABLATION.csv',beta);csv_write(OUT/'PARTITION_COMPARISON.csv',comparisons)
    return data,beta,comparisons

def main():
    data=spectra();rows=measured_rows();obs,beta,comparisons=observations();locked=read(OUT/'SELECTION_LOCK.json')
    lines=['# 第 3 章实证与硬件对齐模板离线研究','',
        '本轮仅做谱统计、量化误差、离线召回和逻辑扫描统计；没有 QPS、新 CUDA 内核或新性能计时。所有新文件隔离在本目录。',
        '', '## 评测口径',
        '- 选型先锁定、查询后验证：`SELECTION_LOCK.json` 为 base-only PCA 理论失真最小点，查询结果不参与选型。57 个标签点、41 个独立表示，3 个约束组合不可行；没有删除失败结果。',
        '- `[8,4,0]` 首段解码为 FP16 参与 Stage 1，零位段直接丢弃。允许 d2/d3=0；预算是码字平均 bit/dim，不是完整常驻存储。完整存储计入 scale、两个 FP16 偏置、完整 P 矩阵、中心、offset、ID/零向量映射。',
        '- 常驻 MiB 是沿用 P1 张量清单的部署表示字节模型；真实打包码字和 scale 字节逐项核对。离线参考实现临时解码的完整 FP16 head、原始 FP32 底库和评测工作区不属于该常驻模型，这不是本脚本运行显存峰值。',
        '- 三集完整查询和固定 L2 路由：LAION 10K / 32/256/32，Cohere 10K / 96/128/32，GIST 1K / 64/64/16（top_c/R/local_k）。同一原生 cuVS K2000 分区及原缓存 PCA，SHA-256 全核验。',
        '- Stage 1 为 FP16 查询/重构头段、FP32 累加；Stage 2 在 Top-R 上按 P0.6b 离线口径重算完整表示的 FP32 内积（不携带 Stage 1 查询舍入），主结果加 FP16 beta_head + FP16 beta_delta；另附直接 FP16 beta_total 对照。没有新 GPU kernel，不能用这些点推断 QPS。',
        '- 量化段使用 seed100 独立 QR 旋转、41 档 rho∈[.55,1] 余弦最优截断、FP32 LS scale 和真实打包码字；FP16 段不旋转。0-bit 理论失真为丢弃的完整谱能量。',
        '- Neighbor RMSE：沿用归档真实查询精确 Top100 对，FP32 内积，FP64 SSE。平方 L2 列以单位归一化底库范数为 1（零向量为 0），由 q²+x²−2IP 估计，与实际 FP32 平方 L2 比较；不是欧氏距离开方 RMSE。10K base 残差重构 MSE 为归一化 SSE/残差能量，不含查询偏置。',
        '- Full FP16 是评分参考，非严格上界。cuVS 对照从 P2-A 摘录 Recall/库存，RMSE 从其引用的 pure_quant_comparison 取值；来源及 SHA 分列，未伪装成本轮新测。',
        '- GIST 10 条零底库向量不编码，估计内积强制 0，检索全局合并零向量；同一个预算标签可复用同一个独立配置结果。',
        '', '## 1. 数据盘点与残差谱',
        '扫描范围及读取失败记录见 DATASET_INVENTORY.json / SCAN_ERRORS.txt；发现的候选文件完整保留。24 组可用数组中，8 组是主数据/常见 ANN 数据或 LAION 文本模态，16 组是现成 CLIP/Gemma 补充嵌入，不能把后者称为额外标准 ANN 基准。没有下载数据；未发现可确认的 MSMARCO/BGE 独立 base 数组。',
        '主三集复用 P2-B 全底库球面分区并抽样 100K 残差；其他数据在至多 100K 非零归一化 base 上新做 K2000、20 轮轻量球面聚类，PCA 在同一训练样本上统计，属于 in-sample 描述，不能当统一聚类质量竞赛。样本少于 100K 则全取。',
        '主图采用中心化残差协方差；未中心化二阶矩谱另存，不与 P2-A 的二阶矩选型谱混为一谈。分数节点取 ceil(f·D) 的实际维度，同时保存 32 维节点。', '']
    tab=[]
    for r in data:
        nodes=r['centered_variance']['fraction_nodes'];vals={v['requested_fraction']:v['cumulative_fraction'] for v in nodes}
        tab.append([r['dataset'],r['shape'][0],r['shape'][1],r['n_sample'],num(vals[.25]*100,'.2f'),num(vals[.5]*100,'.2f'),num(vals[.75]*100,'.2f')])
    lines.append(table(['数据集','N','D','谱样本','25%D 方差%','50%D 方差%','75%D 方差%'],tab))
    lines+=['图：`MULTI_DATASET_RESIDUAL_PCA.png`。完整所有特征值、归一化累计谱、样本/分区/源数据哈希见 `RESIDUAL_SPECTRA_MULTI_DATASET.json`。', '', '## 2. 模板完整结果',
        'Neighbor RMSE/native <1 表示近邻内积误差优于归档 individual；Mem/native ≤1 才满足完整等存储。码字预算≤8 不自动满足此门槛。Loss 为相对同分区 Full FP16 的百分点差，负值保留。']
    for ds in DATASETS:
        lines+=['',f'### {ds}']
        tab=[]
        for r in rows:
            if r['dataset']!=ds:continue
            label=r['scheme']
            if r.get('budget') is not None:label+=f" / {r['budget']:g}b / eta={r['eta']:g} / {r['tail_constraint']}"
            if r['status']=='infeasible':tab.append([label,'不可行']+['—']*10);continue
            tab.append([label,'/'.join(map(str,r.get('dims',[]))) or '—',num(r.get('code_bits_per_dim'),'.3f'),num(r.get('resident_mib'),'.3f'),
                num(r.get('mem_ratio_vs_rabitq'),'.4f'),num(r.get('theoretical_ratio_vs_uniform8'),'.4f'),num(r.get('base_residual_normalized_mse'),'.6e'),
                num(r.get('neighbor_rmse'),'.6e'),num(r.get('neighbor_rmse_ratio_vs_native'),'.4f'),num(r.get('stage1_recall10_in_R'),'.5f'),num(r.get('final_recall10'),'.5f'),num(r.get('delta_recall_pp'),'.3f')])
        lines.append(table(['配置/预算/eta/尾段约束','维度','码字 b/d','MiB','Mem/native','理论比U8','base NMSE','近邻 IP RMSE','RMSE/native','Stage1 C@R','Recall@10','Loss pp'],tab))
    lines+=['', '### 用于 Method 决策的直接对照']
    core=[]
    for ds in DATASETS:
        rr=[r for r in rows if r['dataset']==ds]
        for r in rr:
            include=r['scheme'] in ['B107_auto','deployed_v3','Uniform8','Full_FP16','cuVS_RaBitQ_individual'] or (r['scheme']=='B840' and r.get('budget')==8 and r['tail_constraint'] in ('keep','drop')) or r['scheme']=='A1684'
            if not include:continue
            label=r['scheme']+(f" {r['budget']:g}b eta={r['eta']:g} {r['tail_constraint']}" if r.get('budget') is not None else '')
            core.append([ds,label,str(r.get('dims','—')),num(r.get('final_recall10')),num(r.get('neighbor_rmse'),'.5e'),num(r.get('resident_mib'),'.2f')])
        keep=next(r for r in rr if r['scheme']=='B840' and r.get('budget')==8 and r['tail_constraint']=='keep')
        drop=next(r for r in rr if r['scheme']=='B840' and r.get('budget')==8 and r['tail_constraint']=='drop')
        a=next(r for r in rr if r['scheme']=='A1684' and r.get('budget')==8 and r['eta']==0)
        lines.append(f"- {ds}：8b 允许不丢尾的 B840 选择 {keep['dims']}；强制丢尾选择 {drop['dims']}，近邻 RMSE 为保留尾端的 {drop['neighbor_rmse']/keep['neighbor_rmse']:.2f}×，Recall 差 {100*(drop['final_recall10']-keep['final_recall10']):+.3f} pp。A1684 在 8b、eta=0 时选 {a['dims']}，Stage 1 能量 {a['stage1_energy_fraction']:.3%}，Recall={a['final_recall10']:.5f}、Loss={a['delta_recall_pp']:.3f} pp。")
    lines.append(table(['数据集','方案','切分','Recall@10','Neighbor IP RMSE','Resident MiB'],core))
    lines+=['- 本轮支持的是精度、存储和逻辑工作量决策。理论最优不等于查询最优；选择更宽的 Stage 1 会改变计算量，不能沿用已部署 v3 的 QPS。',
        '- `[8,4,0]` 在 8b 上允许退化为全维 8-bit，这个点不能当成“三段截尾成功”；强制截尾与保留尾端结果单列。`[16,8,4]` 预算放宽点也不能标称与 8-bit RaBitQ 等显存。',
        '- 放开 eta 后，A1684 的理论最优倾向于很短的 FP16 head；三集 8b 点均仅 32D，最终召回远低于部署配置。即使 eta=.70，Cohere/GIST 的理论最优 A 点仍分别是 H160/H128，不能仅靠降低总重构误差保证 Stage 1 候选覆盖。当前证据支持在分配器中显式约束粗筛质量/计算成本，而非仅把 10/8/7 换成一个新模板。',
        '', '## 3. 第 3 章统计', '', '### 主预算下的簇共享密度（固定原生 cuVS 分区）']
    tab=[]
    for item in obs:
        ds=item['dataset'];p=next(p for p in item['partitions'] if p['partition']=='fixed_native')
        for s in p['sharing']:
            if s['top_c']!=BUDGET[ds][0]:continue
            hot=next(h for h in s['hot_clusters'] if h['threshold']==32);st=s['queries_per_active_cluster']
            tab.append([ds,s['query_count'],s['top_c'],s['total_probes'],s['active_clusters'],num(st['mean'],'.2f'),num(st['median'],'.2f'),num(st['p90'],'.2f'),num(st['p99'],'.2f'),num(st['maximum'],'.0f'),num(hot['fraction_of_active_clusters']*100,'.2f'),num(hot['fraction_of_logical_vector_work']*100,'.2f')])
    lines.append(table(['数据','Q','tc','总探测','活跃簇','均值','中位','P90','P99','最大','≥32簇%','≥32扫描工作%'],tab))
    lines+=['共享度是“一个簇被多少条查询命中”，不是单 block 有效查询数，也不是实测 DRAM/L2 流量。JSON 保留每簇大小与命中数，阈值16/32/64、共同预算32/64/96和各分区完整统计。','', '### 查询到中心的距离']
    tab=[]
    for item in obs:
        p=next(p for p in item['partitions'] if p['partition']=='fixed_native')
        for s in p['distances']:
            a=s['gt_top1_cluster'];b=s['nearest_L2_center']
            tab.append([item['dataset'],s['query_count'],s['group'],a['count'],num(a['mean'],'.4f'),num(a['median'],'.4f'),num(b['mean'],'.4f'),num(b['median'],'.4f')])
    lines.append(table(['数据','Q','子集','样本数','GT簇均值','GT簇中位','最近簇均值','最近簇中位'],tab))
    lines+=['', '### beta_head 消融（现部署配置，固定 native 分区）']
    lines.append(table(['数据','Q','分数子集','近邻RMSE无β','有β','SSE减少%','全批Recall无β','有β','收益pp'],[[r['dataset'],r['query_count'],r['group'],num(r['head_rmse_off'],'.5e'),num(r['head_rmse_on'],'.5e'),num(None if r['sse_reduction_fraction'] is None else r['sse_reduction_fraction']*100,'.2f'),num(r['all_query_recall_beta_off']),num(r['all_query_recall_beta_on']),num(r['all_query_recall_gain_pp'],'.3f')] for r in beta]))
    for ds in DATASETS:
        r=next(v for v in beta if v['dataset']==ds and v['query_count']==(1000 if ds=='GIST' else 10000) and v['group']=='all')
        lines.append(f"- {ds} 全量查询：beta_head 减少粗筛分数 SSE {100*r['sse_reduction_fraction']:.2f}%，端到端 Recall 提高 {r['all_query_recall_gain_pp']:.3f} pp。")
    lines.append('这些结果验证了偏置补偿有收益；仅凭本消融不能宣称中心交叉项是全部数据集粗筛误差的主导来源，仍存在被丢弃尾段与 q−c 的交互误差。')
    lines+=['分数 RMSE 按全体/高相似度子集分别计算；表中的 Recall 始终为完整批次，不把子集 RMSE 与全量 Recall 混称同一分母。最终 Stage 2 表示与偏置固定，仅切换 Stage 1 beta_head 是否影响候选。', '', '### 球面与欧氏分区：相同探测预算的候选 GT 覆盖率']
    lines.append(table(['数据','Q','tc','球面覆盖','欧氏覆盖','差pp','球面残差范数','欧氏残差范数','来源'],[[r['dataset'],r['query_count'],r['top_c'],num(r['spherical_gt10_coverage']),num(r['euclidean_gt10_coverage']),num(r['coverage_difference_pp'],'.3f'),num(r['spherical_mean_residual_norm'],'.4f'),num(r['euclidean_mean_residual_norm'],'.4f'),r['comparison_scope']] for r in comparisons]))
    lines+=['此表统计候选集合中的 GT Top10，不依赖量化或查询 kernel。LAION/Cohere 使用 P2-B 同轮配对；GIST 缺同轮欧氏缓存，因此仅做跨轮描述，不能称受控算法收益。P3-B 历史质量/构建信息另附在 JSON 的 archive_context，不替换本表分区。',
        '', '### P2-B / P3-B 归档背景（不与本轮观测混合）']
    context=[];p2tab=[];p3tab=[]
    for item in obs:
        ds=item['dataset']
        p2=item['archive_context'][0]
        for r in p2['rows']:
            if int(r['top_c'])==BUDGET[ds][0] and int(r['R'])==BUDGET[ds][1] and float(r['tau'])==(.925 if ds=='COHERE' else .9):
                p2tab.append([ds,r['tau'],r['top_c'],r['R'],num(r['spherical_recall']),num(r['cuvs_recall']),num(r['delta_recall_pp'],'.3f')])
                context.append(dict(kind='P2B_query_level_duplicate_recall',dataset=ds,source_sha256=p2['sha256'],**{k:r[k] for k in ['tau','top_c','R','spherical_recall','cuvs_recall','delta_recall_pp']}))
        p3=item['archive_context'][1]
        for frac in [1.,.5]:
            rr=[r for r in p3['rows'] if float(r['frac'])==frac and r['variant']=='b3_dual_stream_overlap']
            assert len(rr)==3
            rec=[float(r['recall10']) for r in rr];delta=[float(r['recall_delta_pp']) for r in rr];obj=max(abs(float(r['objective_delta'])) for r in rr)
            p3tab.append([ds,frac,f'{min(rec):.5f}–{max(rec):.5f}',f'{min(delta):+.3f}–{max(delta):+.3f}',num(obj,'.3e')])
            context.append(dict(kind='P3B_b3_archived',dataset=ds,frac=frac,source_sha256=p3['sha256'],recall_min=min(rec),recall_max=max(rec),signed_recall_delta_pp_min=min(delta),signed_recall_delta_pp_max=max(delta),objective_absolute_delta_max=obj))
    csv_write(OUT/'ARCHIVE_CONTEXT_SUMMARY.csv',context)
    lines.append(table(['数据','tau','tc','R','球面去重Recall','cuVS去重Recall','差pp'],p2tab))
    lines.append(table(['数据','frac','b3 Recall范围','相对FP32有符号差pp','最大绝对目标差'],p3tab))
    lines+=['P2-B 为 query-level 去重 Recall，P3-B 为其各自新分区的全维 FP16 ANN Recall；本轮表格是固定预算的簇候选 GT 覆盖率。三种指标分母/候选筛选不同，不能互相替代。P3-B 超过0.05pp的波动亦保留，未挑选试次。',
        '', '## 审计与交付',
        '`AUDIT.json` 汇总选择锁、源数据/分区/pair/PCA 哈希、实际打包字节、正交误差、原始 SSE 重算与旧文件保护检查。`UNIT_TESTS.json` 为 CPU 码流单测。运行时 GPU 进程记录见 GPU_MONITOR.jsonl；发生一次外来进程时只终止了自己的谱 worker，已完成谱保留，空闲后续跑。',
        '冻结部署表示的 Pstar 哈希与既有 fresh-v3 构建完全一致，常驻字节精确复现；直接 beta_total 对照的三集 Stage 1 覆盖率、最终 Recall、Full FP16 参考和路由哈希均精确复现 P0.6b。主表使用 beta_head+delta，故与直接 total 对照的少量舍入差保留在 CSV/JSON。',
        '纯查询无关的选择和谱阶段没有读取 query/GT；离线验证和第3章统计在锁定选择后按授权读取查询与 GT。禁止把整个研究称为“完全不读查询”。',
        '', '图路径：`/home/lwx/V100/stpq/sec3_and_modeb_study/MULTI_DATASET_RESIDUAL_PCA.png`。CSV/JSON 保留全精度；本报告显示值仅作排版舍入。']
    (OUT/'REPORT.md').write_text('\n\n'.join(lines)+'\n')
    print(table(['数据集','方案','切分','Recall@10','Neighbor IP RMSE','Resident MiB'],core).rstrip())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--spectra-only',action='store_true');args=p.parse_args()
    spectra() if args.spectra_only else main()
