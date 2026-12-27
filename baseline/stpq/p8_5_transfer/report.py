"""Derive all publication tables and figures from the same checkpoint set."""
from .metrics import *
from . import history,plot
from .contrast import contrasts
def gates(s,build,obs):
    def block(d,k):
        return next(v for v in s if v['dataset']==d and v['scope']==k)
    first=block('priority','first');p=block('priority','all')
    n=sum(x['pass110'] for x in build[:4])
    vals=[('First Recall',first['absolute'],6),('First within B0',first['B0'],4),
          ('First joint',first['joint'],6),('Five-seed Recall',p['absolute'],30),
          ('Five-seed joint',p['joint'],29),('Paired build ≤1.10',n,4),
          ('Build challenge ≤1.05',sum(x.get('P_N_median',2)<=1.05 and x['P_N_pairs']==5 for x in build[:4]),4),
          ('All selected indices within Bmax',sum(x['ratio'] is not None and x['ratio']<=1.2 for x in obs),sum(x['ratio'] is not None for x in obs))]
    rs=[dict(gate=k,observed=int(v),required=w,status='PASS' if v>=w else 'FAIL') for k,v,w in vals]
    dump(OUT/'GATES.json',rs)
    return rs
def cell(v):
    if v is None or (isinstance(v,(str,list)) and len(v)==0):return '—'
    if isinstance(v,(np.floating,float)):return f'{v:.5f}'.rstrip('0').rstrip('.')
    if isinstance(v,(list,tuple)):return '/'.join(map(str,v))
    return str(v)
def md(cols,rows):
    return '\n'.join(['| '+' | '.join(cols.split())+' |','|'+'---|'*len(cols.split())]+[
        '| '+' | '.join(cell(x) for x in r)+' |' for r in rows])
def result():
    shutil.copyfile(CODE/'METHOD.md',OUT/'METHOD.md')
    shutil.copyfile(CODE/'README.md',OUT/'REPRODUCE.md')
    history.history();verified_trajectory();development()
    build=construction()
    rows,inst=scan()
    groups=aggregate(rows,inst)
    gate=gates(groups,build,inst)
    vol=resources();prediction_check()
    contrasts()
    ver=locked('DECISION_LOCK')
    prefix=ver['mode']+' + '+('V2-R' if ver['review'] else 'V2')
    info=['# SpectraDedup P8.5 · 训练量与同字节切分',
        f"按底库数据预先锁定 **{prefix}**。优先四集按 DEEP-256、DBpedia-OpenAI、Cohere 和 GIST 定义。LAION 三份划分完整保留，拒选不记通过。所有正式倍率来自同卡同轮，判断使用原始值。",
        md('Gate Observed Required Status',[[*v.values()] for v in gate]),
        '## 1　首种子独立复测',
        'P 表示本轮冻结版，N 是 cuVS individual。P/ref 使用本次分区的小参考池，包括单级 B、P8 固定参考与本轮主版。每套切分固定，允许按目标调整工作点。仅双方通过时给出速度比。',
        md('Split Goal Widths MiB %N C R Recall QPS P/ref CI-low CI-high P/N Status',
           [[r['dataset'],r['target'],r['shape'],r['bytes'] and round(r['bytes']/2**20,2),r['relative'] and round(100*r['relative'],2),
             r.get('P_C'),r.get('P_R'),r.get('P_recall'),round(r['P_qps']) if r.get('P_qps') else None,r.get('ref_ratio'),r.get('ref_lo'),r.get('ref_hi'),r.get('N_ratio'),r['status']] for r in rows if r['seed']==100]),
        '## 2　跨分区种子',
        '首种子扫完整合法网格。留出种子默认只迁移同一路径第一种子的达标点和相邻 C，初次触发条件时仅四集可扩一次。保留率范围仅针对配对达标点，拒选和未达仍留在分母。详见 REQUESTS_75.csv、INSTANCES_35.csv、SEED_RANGES.csv。',
        md('Split Scope Targets Recall Joint Matched Min Median Max Reject Expanded',[[v[k] for k in 'dataset scope n absolute joint n_matched worst median best reject extensions'.split()] for v in groups if v['scope']!='first']),
        '## 3　含选型建库',
        '单位为秒。F 代表同期全量训练和原 V2。各自耗时列仅统计成功建库，拒选尝试的耗时仍保存在 BUILD_TRIALS.csv。训练节省为 F 减 P 的训练段，净节省为同轮完整建库差的中位数。配对比与区间仅含双方建成的轮次，缺轮不判达标。每轮更换球面种子，区间同时反映种子差异和计时波动。',
        md('Split N F P P-ready Train-save Review-if-run Net-save P/N 95%-low 95%-high P/F Pairs',[
            [a.get(k) for k in 'dataset N_median F_median P_median completed_P train_saved_median P_review_conditional saved_median P_N_median P_N_lo P_N_hi P_F_median P_N_pairs'.split()] for a in build]),
        '配对比中位数不等于两列中位数相除。只有上界低于 1 且五次配对齐全才支持稳定领先。开发首次 X 的原始记录含惰性编译，按预注册三次中位数选训练档，未用首次校准值推算正式速度。',
        '## 4　训练量与实际扫描',
        f"开发四集分区加稳定布局的等权时间由 {ver['seconds']['X']:.4f} 秒降至 {ver['seconds']['Y']:.4f} 秒。Y 在每集取 512000 条，与原生训练等规模，与原生样本 ID 是否一致尚未核实。DEV 中 X 的七份分区、原始 ID 和 PCA 摘要与 P8 相符。旧 GIST matched 仅 511999 条。",
        '以下为 C=64 的 FP32 路由上界和平均扫描行数 M。固定切分控制见 CONTROL.csv。P8_ACCESS.csv 单列不同口径下最小达标 M 与最快点 M，旧原生 N 未存 M。共享 FP16 旧图来源及范围见 METHOD.md。',
        md('Split X-U Y-U X-M Y-M',[[d]+[next(float(x[key]) for x in readcsv(OUT/'ROUTES.csv') if x['dataset']==d and x['mode']==m and x['C']=='64') for key in ('U','scans') for m in 'XY'] for d in DATASETS]),
        '## 5　同字节复核',
        '原 P8 三个 LAION 划分均在 Tier 2 的首个窗口结束。这一层入围宽度为 128、160、192，V2 仅回放 192/160/160，224/64/224 在原窗口外，未与其进行成本竞争。二者均为 4992 位和 646970884 字节。V2-R 只增加一个邻居。以下为开发复核结果，完整预测、回放和不确定性分别见 MODEL_POINTS、REVIEW、BASE_PAIRED。两个候选在配对伪查询上的 C/R 可能不同。',
        md('Split Arm Original Checked Action Review-s',[[x[k] for k in 'dataset mode V2_shape V2R_shape status checked_s'.split()] for x in readcsv(OUT/'DEVELOPMENT.csv') if x['dataset'].startswith('LAION')]),
        '同分区原始检索各级真值存活与精确复排核验如下。FP32 列用相同 Top-R 的原向量重排，不进入在线吞吐。两种切分的中尾段也不同。吞吐来自 P8 原始曲线。',
        md('Split Arm C R U Local TopR Final FP32 M QPS',[[x['dataset'],x['label'],x['C'],x['R']]+[float(x[k]) for k in 'U A S recall fp32'.split()]+[round(float(x['scans'])),round(float(x['qps']))] for x in readcsv(OUT/'EQUAL_BYTES.csv')]),
        'S101 在 192D 时 C=512、R=256 首次过 0.97，最高 0.97021 在 C=1024 和 2000 观察到。达到 0.97 的最少平均扫描行数约 274002，对照 224D 约 51935。S100、S102 仅能判定原网格未达。P8 S 的 15/15 是召回计数，S/Q、F/S、F/Q 已另列 P8_PAIRED.csv。DBpedia 在 0.97 的 F/Q 为 86.7%，旧重建的 10/10 使用当时同分区小池作为分母。',
        '## 6　范围和交付',
        f"新增首种子 {vol['first_new']}、留出种子 {vol['holdout_new']} 个发现点，含扩展 {vol['expansion']} 点。独立复测 {vol['paired']} 点，另有新增路由 {vol['route_new']}、固定控制 {vol['control_new']}、原 Top-R 精确复排 {vol['rerank']} 点。复用 N 的 91 个历史观测仅做锁点。详见 VOLUME.json。",
        f"按各 UUID 工作进程的墙钟累计约 {vol['gpu_h']:.2f} 卡时，包含编译、等待、上传与中断尝试（中断部分按停止时刻估计约 {vol['interrupted_gpu_h']:.2f} 卡时），不代表 GPU 忙时。锁至最后完成约 {vol['recorded_wall_h']:.2f} 小时。原上传进程在预热前因主机内存回收压力停止，按 IO_LOCK 改为 4096 行分块并核对完整哈希。无首轮正式样本被替换。",
        '绘图数据与图位于同目录 CSV 和 figures/。代码 README.md 列出复现命令。未修改生产入口，未启动 P9。']
    info.extend([
        '## 7　复核索引',
        'SEED_PAIRS.csv 记录同轮初始中心和跨训练量的标签变化。SEED_REVIEW.csv 每行是一个目标，同一建库的复核成本只计一次。FIXED_XY.csv 和 ROUTE_CONTROL_ACCESS.csv 区分固定切分诊断与 FP32 路由，前者的 QPS 分属于两次实验。STAGE_LOSSES.csv 将每个实测点拆成路由、局部截断、合并与精排损失。ACCESS.csv 含每个目标的最少扫描与最快达标观测，范围以 full 和 points 两列为准。',
        'GRID.csv 提供发现网格。PAIRED.csv 和七个划分子目录中的 T*_PAIRED.json 保存独立复测和计时原样本，分母由 T*_PLAN.json 固定。GIST 使用严格 ID，完全相同向量的边界诊断保存在 event_ms。MEMORY.csv 保存建库峰值及索引构成。临时目录中的命中数组和分区快照用于本机复核，未提交大型缓存。',
        '时间线按 LOCK → DECISION_LOCK → IO_LOCK → INDEX_LOCK → 各划分 TEST → 每次 PLAN → PAIRED 保存。阶段检查点的 SHA256 由 AUDIT.json 逐一核验。执行 PASS 只表示流程与完整性核查通过，方法目标以 GATES.json 为准。'
    ])
    note=OUT/'INTERPRETATION.md'
    if note.exists():info.insert(2,note.read_text().strip())
    (OUT/'REPORT.md').write_text('\n\n'.join(info)+'\n')
    plot.draw()
if __name__=='__main__':result()
