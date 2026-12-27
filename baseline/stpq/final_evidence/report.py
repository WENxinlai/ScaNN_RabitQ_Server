"""Render the run-specific narrative with data-bound numeric tables."""
from .common import *
from . import lineage
def src(k):return rows(OUT/(k+'.csv'))
def md(header,body):
    def tr(a):return '| '+' | '.join(map(str,a))+' |'
    return '\n'.join([tr(header),tr(['---']*len(header)),*map(tr,body)])
def n(x,k,p=3):
    return f'{float(x[k]):.{p}f}' if x.get(k) else '—'
def points(x,k):
    return x[k+'_C']+'/'+x[k+'_R'] if x.get(k+'_C') else '—'
def main():
    (OUT/"CLAIMS.md").write_text((CODE/"CLAIMS.md").read_text())
    lineage.manifest();lineage.points();lineage.summaries()
    main=src('MAIN');build=src('BUILD');obs=src('DEDUP');usage=read(loc('USAGE'))
    diag=[x for x in src('SEED_DIAG') if x['seed']=='101']
    diag.sort(key=lambda x:(x['dataset'],x['target'],x['scope']!='limited'))
    assert len(diag)==6 and len(obs)==4
    names=dict(zip(DATASETS,['DEEP','DBpedia','Cohere','GIST','LAION S100','LAION S101','LAION S102']))
    def label(x):return names[x['dataset']]
    def task(x):return 'Cohere' if x['dataset']=='COHERE_FIXED' else 'LAION 原顺序'
    def rng(v,k):
        a=v[k+'_min'];b=v[k+'_max']
        return a if a==b else a+'–'+b
    def mib(v,k):return f'{int(v[k])/2**20:.2f}' if v[k] else '—'
    full=md(['划分','目标','切分','P/N MiB','C/R','实测 Recall','P QPS','P/小池','P/N [95% CI]','状态'],
          [[label(x),x['target'],x['shape'] or '拒选',mib(x,'bytes')+'/'+mib(x,'B0'),points(x,'P'),x['P_recall'] or '—',n(x,'P_qps',0),
            n(x,'ref_ratio')+('*' if x['identical_path']=='True' else ''),f"{n(x,'N_ratio',2)} [{n(x,'N_lo',2)}, {n(x,'N_hi',2)}]" if x['N_ratio'] else '—',x['status']] for x in main])
    times=md(['划分','有效对','P 秒','N 秒','P/N','IQR 宽','95% CI','缩短 %','P/F'],
          [[label(x),x['P_N_pairs'],n(x,'P_median'),n(x,'N_median'),n(x,'P_N_median'),n(x,'P_N_iqr'),
            f"[{n(x,'P_N_lo')}, {n(x,'P_N_hi')}]" if int(x['P_N_pairs'])>1 else '单对',n(x,'saved_pct',2),n(x,'P_F_median')] for x in build])
    depth=md(['划分','就绪/请求','拒选','Recall','联合','已建成且 ≤B0','同点'],
        [[names.get(x['group'],x['group']),x['ready']+'/'+x['builds'],x['reject'],x['recall']+'/'+x['goals'],x['joint']+'/'+x['goals'],x['within_B0'],x['same_point']] for x in src('COVERAGE') if x['scope']=='all'])
    equal=md(['划分','路径','残差 NMSE','近邻 IP RMSE','最高 Recall','最少行 C/R','行/查询','该点 Recall','QPS'],
            [[label(x),x['method'],n(x,'nmse',7),n(x,'RMSE',7),x['max_recall'],points(x,'min'),n(x,'min_scans',1),n(x,'min_recall',5),n(x,'min_qps',0)] for x in src('LAION_CASE')])
    cases=md(['seed101','目标','范围','P C/R','参考 C/R','平均扫描 P / 参考','实测 QPS P / 参考','保持率 [95% CI]'],
        [[label(x),x['target'],x['scope'],points(x,'P'),points(x,'ref'),n(x,'P_scans',0)+' / '+n(x,'ref_scans',0),
          n(x,'P_qps',0)+' / '+n(x,'ref_qps',0),f"{n(x,'ref_ratio')} [{n(x,'ref_lo')}, {n(x,'ref_hi')}]"] for x in diag])
    performance=md(['任务','窗口','P 毫秒','N 毫秒','N/P [95% CI]','配对节省 ms','质量'],
        [[task(x),x['window'],*[f"{float(x[k+'_median'])*1000:.2f}" for k in 'PN'],
          f"{n(x,'N_over_P')} [{n(x,'ci_lo')}, {n(x,'ci_hi')}]",f"{float(x['net_s'])*1000:.2f}",x['status']] for x in obs])
    quality=md(['任务','方法','C/R','正例','TP','FP','FN','最低重复召回','索引 MiB','额外 FP32 MiB','冷峰值 MiB'],
        [[task(x),k,x[k+'_C']+'/'+(x[k+'_R'] if k=='P' else '—'),*[rng(x,k+'_'+s) for s in ['positive','tp','fp','fn']],
         n(x,k+'_recall_min',5),mib(x,k+'_index_bytes_min'),mib(x,k+'_gpu_verify_bytes_min'),n(x,k+'_nvml_peak_mib_max',0)] for x in obs if x['window']=='cold' for k in 'PN'])
    pro=md(['划分','全量 X 秒','512000 Y 秒','X 原 V2 → 复核','Y 原 V2 → 复核'],
        [[names[d],*[n(next(x for x in src('DEVELOPMENT_2X2') if x['dataset']==d and x['training']==k),'median_partition_s') for k in 'XY'],
          *[' → '.join(x['s'] or '拒选' for x in src('DEVELOPMENT_2X2') if x['dataset']==d and x['training']==k) for k in 'XY']] for d in DATASETS])
    rawcounts=sum(len(prior.locked(d+f'/T{j}_PAIRED')['rows']) for d in DATASETS for j in range(1,6))
    text=f"""# SpectraDedup · 冻结版论文证据

**本轮执行完成，方法部分通过。** 归档基线为 17b04a4（P8.5）。保留 Y + V2-R + V5G Gather 供论文复现。SMQ 指 Spectrum-Aware Mixed-Precision Quantization，STPQ 是仓库历史路径。没有更改模型、规则、种子、预算、生产默认或论文。

| 可检验问题 | 观察 | 写作范围 |
|---|---|---|
| 四集能否同时加快建库和查询并控制索引显存 | 建库配对比 0.724–0.803，首种子 6/6 达标且索引均小于 cuVS，ANN 3.34–10.43× | 四集首种子查询与五轮建库分别陈述。留出种子联合通过仅 14/24 |
| 同字节下误差能否决定检索代价 | P8 S101 较小误差方案达到 0.97 需扫描 5.28 倍的行。另一切分该点 QPS 为其 3.39 倍 | 同分区实测反例，三段宽度一起变化 |
| 补齐参数能解释几项失败 | seed101 三项中两项重新超过 90%，DEEP 0.95 仍只有 89.0% | 两个实例的诊断。原始 20/30 不变 |
| 去重端到端收益 | Cohere 冷、热均快。原序 LAION 仅热查询更快，冷启动耗时增加 15.6% | 两个已知案例，统一 FP32 核验 |

## 1　冻结版本、比较对象与计时

P 使用 512000 个有效向量训练，球面 b3、K=2000、20 轮、tile 8192，最终全库分配。每次用底库 100K 条残差拟合未中心化二阶矩 PCA，seed 100。E2 窗口、128 条 base 校准、留一折及真实两级字节上限沿用原版。Tier 2 成功且存在合法等字节邻居才复核一次，seed 2026 取互斥 256 条。仅对最后切分全量编码一次，SMQ [16,8,4]、M1/CF/P11 与两阶段查询不变。N 为 cuVS 8-bit IVF-RaBitQ individual，原生 seed 137。F 为全量训练旧版 V2。B0 等于 N 实际索引字节，放宽上限为 floor(1.2 B0)。统计包含实际辅助存储。首种子分区 seed 100 与 LAION 文件划分编号互相独立。

### 首种子，独立复测

{full}

星号表示主路径和参考共用同一复测点。参考池由同分区主版、单级 B、固定参考构成，去除重复或不存在的切分。对每个目标求跨切分最佳达标 QPS，再选择覆盖全部目标且最坏相对保持率最大的固定切分。平手先常驻字节再切分升序，POOL.csv 没有不同切分同为最优的平局。工作点取最快合格点，平手先 C 后 R。主版可以胜出，复测保持率也可大于 1。四集首种子有 3/6 为同点，五种子 13/30 为同点，不能当成独立胜过对手。P/N 使用另一个同期外部对照。四集六点的 P/N 区间下界都大于 1。

C/R 为离线扫描后锁定的整数参数。1K 完整查询用于 DEEP、GIST、DBpedia，10K 用于 Cohere 和各 LAION。GIST L=16，其他 L=32。归一化余弦、全库 FP32 Top10、原始 ID，GIST 同分仍严格计 ID。GPU FP32 query 到 GPU 原始 Top10 ID 含在线步骤，排除建库、JIT、传输与 GT。每点正反五轮，每时段 2 预热与 3 次同步 wall-clock，QPS 用批量除以 10 个时段均值的中位数。按轮成块重采样 2000 次保留正反方向，召回差按查询配对。区间是逐点估计，五轮不足以证明总体非劣。独立复测沿用同一查询集。

### 五种子全分母

{depth}

四集为 DEEP-256、DBpedia-OpenAI-1536、Cohere-768、GIST-960。首种子全网格 6/6 达到绝对目标且保持率 ≥90%。后四种子只迁移各路径的工作点和邻近 C，缺点走原协议高预算档。24/24 达召回，14/24 联合通过。原流程按发现阶段比值触发扩网，35 个实例无一次扩网。独立复测速率未用于回选。四集 20/30 低于预设 29/30。跨划分结果是计数，不将 75 项当作独立同分布样本。

全体 28/28 个已建索引均在上限内，另 7/35 拒选无索引。只统计已建成时，全体 Recall 52/54、联合 40/54，LAION 为 22/24 和 20/24。七次拒选对应 21 项失败，另有两项受测点未达和 12 项保持率不足。S101 分区种子 102 与 S102 种子 104 的 0.97 在受限点未达，不能外推全网格。INSTANCES_35、REQUESTS_75、COVERAGE 三表分别给实例、目标和条件统计。

### 建库及训练量

{times}

起点为 GPU 已归一化 FP32 底库，终点为查询就绪并同步。完整重做分区与索引，P 含 PCA、校准、条件复核、编码和布局。预热一次，五轮同卡交错。P/N 和 P/F 分别先计算逐轮时间比，再求中位数、IQR 和按轮重采样 2000 次的 95% 区间。P、N 两列为各自就绪样本的边际中位数，不能相除代替配对。LAION 拒选不形成时间比，保留耗时，S101 仅一对，表格原始重采样退化不支持推断。四集时间缩短 19.7%–27.6%，五轮同时包含种子变化和计时噪声。

{pro}

开发对照固定分区种子 100、相同初始中心，每档三次分区（含稳定布局）取中位数。四集等权 1.500 → 0.853 秒。首次异常长的准备记录保留在 DEVELOPMENT_2X2.csv。每档共享首轮 V2 决策，复核另记增量。FIXED_CONTROL.csv 的 21 对固定切分只用于分区诊断。没有独立 2×2 全流程因果分解。正式 P/F 是两套系统的变化，不能把全部收益归给减小训练量。

## 2　原 P8 全量球面等显存案例

P8 F 自动选 192/160/160，P8 S 用原生路径 Q 的 224/64/224 在同一球面分区重编码。两者每向量 4992 bit，完整索引各 646970884 字节。每划分每切分 25 个合法点，L=32。下表后四列只从 Recall ≥0.97 的观测中取最少平均扫描行数。

{equal}

S101 的 0.97021 是 C=1024 的最高观测，最早过线为 C=512 的 0.97014。实际 M 为每查询探测列表 offsets 差值之和的均值，单位为有效行，不含 tile 补齐。F/S 的 M 比为 5.2758，S/F 的 QPS 比为 3.3909，两者均来自曲线观测，不提供跨工作点配对区间。相同 C=96、R=256 时两者路由覆盖均为 0.99505，局部保留 0.97874 / 0.98587，Top-R 保留 0.97358 / 0.98354，最终 0.96709 / 0.97282。同候选 FP32 复排为 0.97356 / 0.98352。F 的 Top-R 仍足以支持 0.97，最终排序也造成损失。不能单独归因于前段或据此评价 SAQ、MRQ。

P8 的三个 F 均在 Tier 2 首窗 128/160/192 接受 192，未访问 224。P8.5 七次拒选来自 S100 的 100/102/104 与 S101 的 100/101/103/104。两层均无共同可行切分，未触发 V2-R。256/32/224 至少 678665220 字节，超过 Bmax 652814745。最大合法前段 224 在第二层均扩窗扫描至最大 C=2000。依据 p7_6_budget/selector.py 的 Request.tier，首次非空回放名单不随扩窗重选，首次最大 192，故可推断 224 未回放。两份同哈希开发记录直接确认仅回放 192，最高 0.96875、0.96953125，另五次具体回放身份和预测分数未保存。七个拒选实例的同分区固定 224 参考在 96/256 均达到 0.97（0.97139–0.97340）。这证明存在可行参考，不能证明改动窗口就能让选择器通过。见 ORIGINAL_WINDOW、REJECTIONS、LAION_STAGES 和 REQUESTS_75。

## 3　DEEP 与 GIST 的有限追查

{cases}

十个旧联合失败全是召回达标后的吞吐不足。DEEP 0.95 有两次，0.97 四次。GIST 四次。仅补首个失败留出种子 101，按同一状态、PCA、原始 ID 和索引指纹恢复。有限与完整版分开测，后者复用 25 个旧发现点并新测 281 点。三个切分均完整扫描，锁定后同轮重新测六点。表中每一个比值的分子分母同步配对，跨行变化仅作描述。

- DEEP 0.97 保持相同扫描量，主路径 R 从 256 降到 128，恢复到 110.4%。0.95 的 C 从 64 减为 48，R 从 64 增至 128，仍略低于 90%，区间跨线。两档的固定参考从 96/96/64 改为 96/64/96。全网格主版为 64/64/128，在相同 M 下仍比参考多保留四倍 R。现有证据不能分离 R、切分与运行波动。
- GIST 101 主路径是 128/448/384，C 不变，R 从 128 降为 32，参考从 96/640/224 变为 96/832/32，恢复至 100.5%，区间跨 1。64/768/128 对 96/640/224 的已有对照在种子 100 和 104。两次主版均用 96/128，参考用 64/64，保持率分别 90.4% 和 84.4%。未追加其他种子。
- 两例支持受限迁移遗漏较好工作点。参考赢家和部分测量时段也改变，无法将差额归于单一操作。SEED_DIAG 是复测，SEED_BEST 是发现，TRANSFER_POINTS 和 TRANSFER_GRID 给出受限候选，SEED_GRID 给出完整两例。历史成绩保持不变。

## 4　真实跨集去重

{performance}

{quality}

旧 P8-5 全量训练的 18 个历史质量请求在 LEGACY_P8_DEDUP.csv 保留，10 个共同达标。选原已公开的两个 10K 任务。双方均从 S 检索 Top10，用 GPU 常驻归一化 FP32 原底库逐候选核验，返回样本级标志及保留行号。S 和 Q 的原始 ID 互斥，不做 Q 内互查。真值为 FP32 穷举最大余弦且包含阈值边界，两份测试 GT 哈希与 P8-5 一致。Cohere 1M 用 ≥0.925、重复召回 ≥0.95，以独立验证集选点。LAION 使用原始文件顺序 990448 + 10000，≥0.90、重复召回 ≥0.99，回顾性选点。代码键 LAION_S100 仅继承设备和折参数，不是 ANN 随机 S100。

固定 P 的 R/L 分别 32/32、128/32。各方法各任务 13 个 C 取满足约束的最低实测时间，平手按 C、R。N 的发现记录复用 P8-5。双方五轮冷、热 Precision 均为 100%，冷、热逐轮判定一致。TP/FP/FN 为五轮范围，N 的分区标签哈希每轮变化，P 各任务只有一种。质量为点估计，小样本置信下界见 DEDUP_TRIALS.csv。五对时段按轮成块 bootstrap 2000 次，速度用 N 时间中位数除以 P 时间中位数。配对节省是逐轮差的中位数。

冷测从主机 embedding 到主机判定，包含归一化、传输、完整新建库及在线操作。热测复用当轮刚建好的索引及核验底库，重新传入查询并核验。每组一次预热五次正式，轮间交替，排除磁盘、embedding 生成、编译、GT 和选点。首次发现预建可能包含延迟编译，未纳入正式耗时。Cohere 的 P 冷测由旧版 2.611 秒变为 2.079 秒，LAION 从 1.901 秒变为 1.977 秒，旧值仅作背景。无同轮单变量证据把变化全归因于训练量。LAION 本轮首次选型与额外复核中位数分别为 0.519、0.270 秒，二者已含在总时间中。

DEDUP_COST.csv 按窗口列出分项中位数。Cohere 和 LAION 的主机原底库分别占 3072000000 和 1014218752 字节，查询分别 30720000 和 10240000 字节。冷测上传两者，热测仅传查询。GPU 核验复用已上传的底库，无额外核验传输，原向量占用仍须和索引分开计。热测在线 CUDA 事件覆盖上传与归一化、ANN、验证与筛选、输出，事件在总时间内。冷测创建返回时间是主机标记，未额外同步，N 内部融合阶段无独立数字。NVML 为进程 10 ms 抽样，含上下文、保留池和活跃建库对象，可能漏过瞬时峰值。主机 RSS 是进程历史高水位，不作净增量。仅索引和核验底库之和不代表整体峰值。

## 5　归档与边界

- 复用 P8.5 正式 105 次构建记录（含拒选）、993 个小池发现点、{rawcounts} 个去重后复测路径点，35 个实例、75 个目标。P8 原生发现 91 点、历史附表 903 点、等字节案例 150 点与 18 个 FP32 复排诊断。历史批量扩展和簇复用仅作证据检查。
- C 新增 {usage['new_C']} 个发现点，复用 26 个 N 点，20 冷和 20 热正式，另各 4 次预热。D 复用的 25 点包含在上述 993 点中，新增 {usage['new_D']} 点及 {usage['retests']} 个独立复测点。最多两张 V100 并发，四个进程全部正常退出。占用 {usage['card_hours']:.4f} 卡时，首个进程启动到最后退出 {usage['elapsed_s']:.1f} 秒，含编译与数据检查。未重跑大网格或追加种子。
- SOURCE_MANIFEST.csv 按行键列出来源。GT_sha 为输入清单中的 Top10 指纹，运行时 Top100 单列。DEDUP 使用最大相似度真值。原始日志只保留在服务器，计时 JSON、设备清单、哈希和命中向量随包交付。图表由同源 CSV 生成。重画命令为 `bash baseline/stpq/final_evidence/run.sh redraw`。
- 复算未发现影响主张的版本冲突。缺少对另五次拒选逐点回放、原生融合算子分项、其他留出种子全网格和独立 LAION 去重测试集的证据。冻结论文证据，保留原回退，不追加调参。
"""
    (OUT/'REPORT.md').write_text(text)
if __name__=='__main__':main()
