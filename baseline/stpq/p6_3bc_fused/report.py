from .aggregate import *
def report():
    w,build,rat,qps,qs,quality,mem,stages,times=aggregate()
    wi=locked('WINNER')
    def get(d,b,v):
        return next(z['median'] for z in build if z['dataset']==d and z['window']==b and z['version']==v)
    def ratio(d,b,u,v):return next(z for z in rat if z['dataset']==d and z['window']==b and z['numerator']==u and z['denominator']==v)
    def g(b,u,v):return float(np.exp(np.mean([np.log(get(d,b,u)/get(d,b,v)) for d in DATASETS])))
    def memsize(d,v):return next(z['resident_mib'] for z in build if z['dataset']==d and z['version']==v and z['window']=='C')
    def form(z):return f"{z['ratio']:.3f} [{z['lo']:.3f}, {z['hi']:.3f}]"
    def stages_for(d,v,b):return sorted([z for z in stages if z['dataset']==d and z['version']==v and z['window']==b],key=lambda z:-z['gpu_event_s'])
    flag=lambda ok:'PASS' if ok else 'FAIL'
    def query(d,tc,v):return next(r for r in qps if r['dataset']==d and r['top_c']==tc and r['version']==v)
    def result(d,b,n,p):return get(d,b,n)/get(d,b,p)
    summary=[];ab=[];gate=[]
    for d in DATASETS:
        x=dict(dataset=d,version=w)
        for b in 'ABC':
            x.update({b+'_'+v:get(d,b,v) for v in ['V0','V1',w,'cuVS']})
            x[b+'_speed']=result(d,b,'V0',w)
            x[b+'_vs_cuVS']=result(d,b,w,'cuVS')
            x[b+'_saved']=get(d,b,'V0')-get(d,b,w)
        x.update(resident=memsize(d,w),cuVS_resident=memsize(d,'cuVS'))
        summary.append(x)
        q=[r for r in qs if r['dataset']==d and r['ref']=='V0']
        q1=[r for r in qs if r['dataset']==d and r['ref']=='V1']
        def status(group):
            if any(r['hi']<1 for r in group):return 'FAIL'
            return 'INCONCLUSIVE' if any(r['lo']<=1 for r in group) else 'PASS'
        gate.append(dict(dataset=d,execution='PASS',numerical='BITWISE',quality='PASS',resident=flag(memsize(d,w)==memsize(d,'V0')),
            encoding5=flag(x['A_speed']>=5),encoding10=flag(x['A_speed']>=10),encoding_seconds=flag(x['A_'+w]<=.8),build3=flag(x['C_speed']>=3),
            build4=flag(x['C_speed']>=4),vs_cuvs_15=flag(x['C_vs_cuVS']<=1.5),vs_cuvs_11=flag(x['C_vs_cuVS']<=1.1),
            qps_lower=sum(r['ratio']<1 for r in q),qps_clear_loss=sum(r['hi']<1 for r in q),
            qps_vs_v0=status(q),qps_vs_v1=status(q1),qps=status(q+q1)))
        for b,u,v in [('A','V0','V1'),('A','V1','V2'),('A','V2','V3'),('A','V3','V4'),('B','V4','V5S'),('B','V4','V5G'),
                      ('A','V41','V5S'),('A','V1',w),('A','V0',w),('C','V0',w),('C',w,'cuVS')]:
            ab.append(ratio(d,b,u,v))
    csv_write(OUT/'SUMMARY.csv',summary)
    csv_write(OUT/'ACCEPTANCE.csv',gate)
    csv_write(OUT/'ATTRIBUTION.csv',ab)
    text=[]
    a=text.append
    def tab(headers,data):
        a('');a('| '+' | '.join(headers.split())+' |');a('|'+('---|'*len(headers.split())))
        for r in data:
            assert len(r)==len(headers.split()),r
            a('| '+' | '.join(str(k) for k in r)+' |')
        a('')
    main=[z for z in quality if z['version']==w and z['target']]
    a(f"""# P6-3B/C/D ｜ 固定 Mode A 的融合编码、建库和查询回归

## 结论

- 独立选型锁定 **{w}**。五集使用相同实现。与 V1 比较，九个主点和五个压力点的Top-R 与有序 Top10 完全一致。相对 V0 的最坏主点损失为 {max(float(r['v0_loss_pp']) for r in main):.3f} pp，所有绝对目标达到，常驻字节不变。
- 五集正式时间比的几何均值为纯编码 {g('A','V0',w):.2f}×，完整建库 {g('C','V0',w):.2f}×。对比 cuVS individual，完整建库用时比为 {g('C',w,'cuVS'):.3f}。下表逐集验收，不用均值抵消失败。
- 在 PyTorch 上改变搜索和计算精度，V0 到 V1 的纯编码提速为 {g('A','V0','V1'):.2f}×。固定简化算法后，V1 到 {w} 的执行提速为 {g('A','V1',w):.2f}×。同精度同布局 CUDA 版 V41 到 V5S 为 {g('A','V41','V5S'):.2f}×。前两项可连乘。第三项是独立控制变量对照，不能重复计入。
- 查询相对 V0 有 {sum(r['qps_lower'] for r in gate)} 个点的吞吐点估计下降，其中 {sum(r['qps_clear_loss'] for r in gate)} 个点的配对区间整体低于 1。未设查询非劣容差，区间跨 1 记证据不足。
- 触发 RMS 完整补测的数据集为{', '.join(d for d in DATASETS if read(OUT/d/'OPTIONAL.json')['trigger']) or '无'}。仅在 A 超过 0.8 秒、慢于本轮 cuVS 且 Far 融合段时长居首时触发。

## 正式建库结果

A 为纯编码，B 为分区后准备，C 为从零到 GPU 索引可直接查询。每个单元为同步 wall-clock 秒数中位数。各窗口独立测量，不能相加。""")
    for b in 'ABC':
        a('### '+b)
        tab('Dataset V0_s V1_s '+w+'_s cuVS_s V0/'+w+' '+w+'/cuVS Saved_vs_V0_s',[[d,*[f'{get(d,b,v):.5f}' for v in ['V0','V1',w,'cuVS']],form(ratio(d,b,'V0',w)),form(ratio(d,b,w,'cuVS')),f"{get(d,b,'V0')-get(d,b,w):.4f}"] for d in DATASETS])
    a('方括号为 2,000 次配对 bootstrap 的 95% 逐点区间。速度比取中位耗时之比，重采样复用配对轮次。五轮样本量有限。BUILD_RATIOS.csv 另存逐轮比值中位数。')
    a('### 预分配诊断与显存')
    tab('Dataset V5S_D0_s Native_D0_s Ratio Index_MiB Native_MiB C_peak_MiB C_extra_MiB Native_peak_MiB',
        [[d,f"{get(d,'D0','V5S'):.5f}",f"{get(d,'D0','cuVS'):.5f}",form(ratio(d,'D0','V5S','cuVS')),f'{memsize(d,w):.3f}',f"{memsize(d,'cuVS'):.3f}",
          *[f"{next(z[k] for z in mem if z['dataset']==d and z['version']==v and z['window']=='C'):.1f}" for v,k in [(w,'nvml_peak_mib'),(w,'nvml_extra_peak_mib'),('cuVS','nvml_peak_mib')]]] for d in DATASETS])
    a('D0 两侧都预分配最终编码缓冲，V5S 仍有变换拼接和元数据创建，原生路径包含 finish 和短码转置。诊断起点已备好变换及倒排元数据。表中常驻和峰值均为 C 窗口，常驻含 ID 映射。cuVS 的 A/D0 拆分接口额外保留一份 2000×D FP32 旋转中心，按缓冲指针核验，分窗记录原字节数。B/C 无此副本。NVML 每 10 ms 采样进程占用，含上下文和池，可能漏掉瞬时峰值。额外峰值相对该诊断开始时的进程占用。Torch 统计不覆盖全部原生分配。')
    a('### 分项验收')
    tab('Dataset A≥5 A≥10 A≤0.8s C≥3 C≥4 C/native≤1.5 C/native≤1.1 Q/V0 Q/V1',[[r['dataset'],*[r[k] for k in ['encoding5','encoding10','encoding_seconds','build3','build4','vs_cuvs_15','vs_cuvs_11','qps_vs_v0','qps_vs_v1']]] for r in gate])
    a('## 优化归因')
    a('独立 B 选型阶段每版相对 V0 的五集耗时比几何均值如下。低者优先，未用查询结果调参。')
    tab('Version B_ratio',[[k,f'{v:.7f}'] for k,v in wi['geomeans'].items()])
    pilot=read(OUT/'PILOT.json')
    micro=[dict(bits=r['bits'],width=r['width'],warps=r['warps'],registers=r['reg'],local_bytes=r['local'],
                shared_bytes=r['shared'],occupancy=r['occupancy'],median_ms=np.median(r['ms']))
           for r in pilot if r.get('ms')]
    csv_write(OUT/'WARP_TRIALS.csv',micro)
    a('长段合成微测使用 16,385 行，统计预热后五组各十次调用的单次时间中位数。下表只包含段内搜索与写码，未启用中心项。Occupancy 是资源上限。')
    tab('Bits D Warps Reg/thread Local_B Shared_B Occupancy Time_ms',
        [[r['bits'],r['width'],r['warps'],r['registers'],r['local_bytes'],r['shared_bytes'],f"{r['occupancy']:.2%}",f"{r['median_ms']:.5f}"] for r in micro if r['width']>=320])
    a('正式阶段各步耗时比大于 1 表示后者较快。V41 使用 V5S 布局。')
    changes=[('A','V0','V1'),('A','V1','V2'),('A','V2','V3'),('A','V3','V4'),('B','V4','V5S'),('B','V4','V5G'),('A','V41','V5S')]
    tab('Dataset '+' '.join(f'{b}_{u}/{v}' for b,u,v in changes),[[d,*[f'{result(d,b,u,v):.4f}' for b,u,v in changes]] for d in DATASETS]+[['GeoMean',*[f'{g(b,u,v):.4f}' for b,u,v in changes]]])
    a("""V0 保留 P6 的原始 G41 和 FP64 评分及偏置。V1 复用 P6-3A choose，包含其内置并列和候选计数，排除事后统计。V0 到 V1 同时改变搜索、精度和 PyTorch 调用序列。V2 CUDA 选码保留短生命周期 8,192 行 int16 tile。V3 去掉旧通用 pack、逐块断言、过渡码和多次 launch。V4 将头段转换及各段中心内积融入生成过程，另用轻量核顺序汇总 β。V3 到 V4 包含这些联合变化。V5S 额外构造逆排列并按源行 scatter，V5G 按目标行 gather 投影结果。直接布局比较以 B 为准。融合段无法独立测出的部分不作相减归因。

### 关键路径与时间线

以下为独立 A 插桩中耗时最长的三个事件区间。括号为相对本次插桩 A 同步总时长的比例。投影含残差和已合并旋转的矩阵乘法。事件跨度可能包含主机发射间隙。""")
    tab('Dataset Version First Second Third',[[d,v,*[f"{t['stage']} {1000*t['gpu_event_s']:.2f}ms ({t['pct']:.1f}%)" for t in stages_for(d,v,'A')[:3]]] for d in DATASETS for v in ['V0',w]])
    a('Nsight Systems 分别捕获两个版本各一次独立 B 构建。GPU 忙时按区间并集计算，主机同步等待可以和 GPU 执行重叠。未通过时间线判断显存带宽饱和。')
    tab('Dataset Version Kernels Busy_s Gaps_s Sync_calls Host_wait_s Copy_MiB Copy_s',
        [[r['dataset'],r['method'],r['kernels'],f"{r['busy_union_s']:.4f}",f"{r['gaps_s']:.4f}",r['sync_calls'],f"{r['sync_host_s']:.4f}",f"{r['copy_bytes']/2**20:.2f}",f"{r['copy_s']:.4f}"] for r in times])
    a('### 现在时间花在哪里')
    parts=[]
    for d in DATASETS:
        def ms(b,labels):
            return sum(t['gpu_event_s'] for t in stages_for(d,w,b) if t['stage'] in labels)*1000
        before=ms('A',['bias_original_cross_term'])
        proj=ms('A',['projection_head','projection_mid','projection_far'])
        after=ms('A',['center_projection','finish_beta'])
        wall=stages_for(d,w,'A')[0]['wall']*1000
        part=ms('C',['native_partition'])
        parts.append([d,*[f'{z:.2f}' for z in [before,proj,ms('A',['fused_head']),ms('A',['fused_mid']),ms('A',['fused_far']),after]],
                      f'{100*proj/wall:.1f}%',f'{part/1000:.4f}',f"{part/10/stages_for(d,w,'C')[0]['wall']:.1f}%"])
    tab('Dataset cr_ms Projection_ms Head_ms Mid_ms Far_ms Center+Finish_ms Proj/A Partition_s Part/C',parts)
    a(f"""以上各列来自独立插桩。cr 是中心与原残差内积，Projection 包含三次按行取数、计算残差、分段投影及写入。Center+Finish 只含中心投影与最终 β 汇总，各段的交叉项已在段内融合。Part/C 只计 C 插桩中的原生分区区间。

**建议保留现场 β，直写作为小幅增益。** 同批次正式数据中，V3→V4 的 A 耗时几何均值减少 {(1-1/g('A','V3','V4'))*100:.1f}%，V4→V5G 的 B 耗时几何均值减少 {(1-1/g('B','V4','V5G'))*100:.1f}%。V5G 在 {sum(get(d,'B','V5G')<get(d,'B','V5S') for d in DATASETS)}/5 集 B 中位数优于 V5S，二者非常接近。聚类已经占据完整建库的主要时间。若继续限定编码器，下一步优先验证共享残差读取，考察能否让三次分段投影与原始交叉项共用输入。必须重新检查工作区峰值、GEMM 舍入和原始 ID 排名。该建议尚未实测。

### 回归样本和数值边界

- 在冻结五集的完整表示中，CUDA 与对应 P11 的逐字段差异数均为 0。对齐原始行后比对赢家、字节、scale、FP16 头段、变换和三个偏置。恢复顺序的双射、空簇、末块和重复编码均检查。按相同位序解包相同字节并乘相同尺度，解码值也相同。V41 对照 PT41，CF 对照 V1。V0 与 V1 另按各自 P6-3A 结果验收。
- 额外 11 行合成回归的 768D CF 首次断言失败，已保留日志。ATen Reduce.cuh 的 set_block_dimension 对 11 行取 64 个横向线程，常规批次取 32 个。相同 11 行在 11 行与 8192 行参考中赢家及打包完全一致，2 个尺度和 7 个中心内积项有差异，最大绝对差分别为 9.31e-10 和 2.33e-9。仅改变 ATen 行数，32、64、128、256、512、576、1024、4096 行均重现 8192 行参考。独立 NumPy 归约树重放匹配差异数、首个位置和最大值。当前 CUDA 固定 32 线程，11 行实际发射在三种布局下均匹配生产分块参考。不能承诺和任意极小批次的 PyTorch 逐位一致。
- 低四位为偶数维的无符号码，高四位为奇数维。搜索以半整数码与投影向量的内积平方除以码平方范数为目标，优先较小原始网格下标。M1 同样拟合 FP32 最小二乘尺度。令 v=cr−head_cross，bh=half(v)，bt=half((v−mid_cross)−far_cross)，bd=half(float(bt)−float(bh))。交叉项使用已舍入头段和已定案尺度，同 stream 在三段就绪后汇总。每次编码在最后读设备异常标志，B/C 另含正交与哈希检查。""")
    ties=read(OUT/'GIST/NATIVE_TIE_CHECK.json')
    a(f"\nGIST 原生 cuVS 固定分区 A/B/D0 冒烟查询出现 {ties['formal_hashes']} 种有序 ID 哈希。另做 12 次不计时重放，覆盖其中 {ties['also_observed']} 种。相对首次输出，最多 {max(r['ordered_mismatches'] for r in ties['rows'])} 个位置的 ID 改变，集合不同的行累计 {sum(r['set_row_mismatches'] for r in ties['rows'])}，向量值不同的位置累计 {sum(r['vector_mismatches'] for r in ties['rows'])}。这支持重复向量同分换序的解释，未重现的哈希无法逐 ID 追溯。原生对照只用于建库计时。\n")
    a('## 完整查询质量与速度')
    tab('Dataset tc/R Goal V0_Recall CF_Recall Loss_pp CI95_pp Coverage RMSE MiB',[[r['dataset'],r['top_c']+'/'+r['R'],r['target'] or 'stress',f"{(int(r['hits'])+int(r['v0_lost']))/(100000 if r['dataset'] in ('LAION_S100','COHERE') else 10000):.5f}",f"{float(r['recall']):.5f}",f"{float(r['v0_loss_pp']):.3f}",f"[{r['v0_lo95']}, {r['v0_hi95']}]",f"{float(r['coverage']):.5f}",f"{float(r['rmse']):.7g}",f"{int(r['resident'])/2**20:.3f}"] for r in quality if r['version']==w])
    a('损失为 V0 减融合版，使用原始 ID。仅 3/9 主点的损失区间上界不超过 0.02 pp。点估计通过不能当作统计上的整体非劣。GIST 完全重复向量的边界同分修正对主点增益为 0，压力点多 1 个命中，均未用于判定。Top100 误差沿用历史 bh+bd，另列直接 bt 的 total_rmse。GIST 实际查询模式 2 使用 bt 并补偿头部查询舍入。')
    tab('Dataset tc/R V0_QPS V1_QPS CF_QPS CF/V0_CI CF/V1_CI vs_V0',
        [[r['dataset'],str(r['top_c'])+'/'+str(r['R']),*[f"{query(r['dataset'],r['top_c'],v)['qps']:.0f}" for v in ['V0','V1',w]],form(r),form(qs[j+1]),r['judgment']] for j,r in enumerate(qs) if r['ref']=='V0'])
    for ref in ['V0','V1']:
        trials=[r for r in qs if r['ref']==ref]
        small=[r for r in trials if r['ratio']<1]
        a(f"\n对 {ref}，吞吐点估计下降 {len(small)}/9，配对区间完全低于 1 的有 {sum(r['hi']<1 for r in trials)} 个。下降点如下。")
        for r in small:
            a(f"- {r['dataset']} {r['top_c']}/{r['R']} 下降 {100*(1-r['ratio']):.4f}%，{r['judgment']}。")
    a('Q/V0 和 Q/V1 独立判定。出现任一置信区间上界低于 1 记 FAIL，全部下界高于 1 记 PASS，其他情况记 INCONCLUSIVE。按未舍入比值判定，详见 QUERY_RATIOS.csv。DEEP-256 的 48/128 点相对 V1 下降约 1.11%，比值区间 [0.96188, 0.99830]。相对 V0 区间仍跨 1。同一检索入口、相同的编码值和 ID 不能排除布局分配地址、调度或时钟的影响，本次没有分离这些因素。逐点区间未进行多重比较调整。')
    a("""
### 使用范围

1. 复测主窗口为 C。五集的中位耗时均低于原生 individual。GIST 的 C 耗时比区间包含 1，尚不能认定有稳定领先。只对给定数据和固定切分作结论。LAION S100 的常驻高于原生，源数据沿用 FP16 归一化后转为 FP32 的精度。GIST 的 10 条零向量在编码前剔除，查询按零分合并。
2. V5G 作为实验推荐入口，V0 保留高精度回退。只有当前完整工作负载的编码与 P11 逐位一致。保留小批次回归反例，跨硬件、跨框架版本需重做精度回归。没有线上切换，未更改生产检索流程。
3. 原生分区在 C 每轮从头训练。相同的种子和超参数没有保证标签逐位相同。五集两种主实现各五轮 C 均观测到五份不同标签哈希。正式质量比较统一在冻结分区进行。未把单次冒烟或历史速度用于正式查询结论。

## 复现口径与限制

- 固定 P6-3A 数据和 9 个主点、5 个压力点。DBpedia 与 DEEP-256 各 1K，GIST 1K，Cohere 与 LAION S100 各 10K。GIST local_k 为 16，其余 32。查询计时只含主点。输入 GPU FP32，输出 GPU 原始 ID。包含路由、扫描、精排、零向量处理，不含建库、JIT、传输、GT。五轮正反序，每时段预热两次，三次同步均值，十组取中位数和 IQR。区间按轮次与方向匹配的时段重采样。
- 同集同卡，建库每窗一次预热、五次交替配对，保留原有 B/C 正交检查和变换哈希。A 内 STPQ 自分配，V0 至 V4 排除后置重排，V5 直写。cuVS individual 的预分配在 A 外，倒排写入与编码融合。A 仅为各接口实耗对照。B 重新拟合 PCA。C 从 GPU 已归一化 FP32 输入开始，各自执行原生分区协议，K=2000，20 轮、seed 137、训练样本最多 512K。变换由 100K 底库残差未中心化二阶矩拟合，seed 100。同参数独立训练未强制逐行一致，标签哈希随记录保存。仅 C 作为完整建库对外结论。固定切分不代表等显存。
- 原始选择、试验和复测文件分开，见 REPRODUCE.md。初始备用 RMS 在 768D 出现差异，PyTorch MeanOps 用乘以 FP32 倒数计算均值。改为相同运算顺序后全部小批对照通过。主 CF 未改规则。线程微测按宽度冻结单 warp，长段双 warp 在本次样本上较慢。候选从同一数组读取，编译关闭 FMA 收缩和 fast math。寄存器与理论驻留见 PILOT.json。运行时覆盖和语义见代码 README。
""")
    (OUT/'REPORT.md').write_text('\n'.join(text).rstrip()+'\n')
if __name__=='__main__':report()
