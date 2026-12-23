"""Build the Chinese report from the paired samples and independent diagnostic data."""
from .common import *
def readcsv(f):
 with (OUT/(f+'.csv')).open() as stream:return list(csv.DictReader(stream))
def table(header,rows):
 return '\n| '+' | '.join(header)+' |\n|'+'---|'*len(header)+'\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)+'\n'
def main():
 lines=[];add=lines.append
 sums=readcsv('SUMMARY');bd=readcsv('BREAKDOWN');s=readcsv('STAGES');mem=readcsv('MEMORY');pc=readcsv('PROFILE_CHECK')
 def pair(r):return f"{float(r['stpq_s']):.3f} / {float(r['cuvs_s']):.3f}"
 add("""# P6 · 固定 Mode A 的编码和建库耗时

五集正式样本 150 次，另有 30 次有效预热。按轮配对，STPQ 的编码接口用时为 cuVS individual 的 **12.25–16.84 倍**，冻结分区到可查询索引为 **11.38–15.58 倍**，独立从零建库为 **4.31–5.33 倍**。两侧 C 都包含较长的相同协议聚类阶段，因此端到端倍率更小。A 有输出预分配和融合写入差异，只解释为当前实现生成查询码的接口耗时比，严格相同内部分配与写回边界的纯算术倍数不可测。未使用历史时间。

首要优化对象为 41 档截断选码。两段合计占 A 插桩壁钟的 79.2%–85.3%，占 B 的 79.4%–84.0%。下一轮建议保留全部候选、顺序、舍入和 FP64 目标，先用一个分块融合选码原型减少逐档中间张量和 Python 调度。本轮未实施。

## 1. 正式计时

每格为 STPQ / cuVS 秒数中位数。× 为五个同轮比值的中位数。A、B、C 相互包含，不能相加。""")
 rows=[]
 for ds in DATASETS:
  v=[ds]
  for r in sums:
   if r['dataset']==ds:v.extend([pair(r),f"{float(r['paired_median']):.2f}"])
  rows.append(v)
 add(table(['Dataset','A encode (s)','A ×*','B post-partition (s)','B ×','C fresh (s)','C ×'],rows))
 add("""**A 已测，边界有差异。** 两侧参数、映射和簇元数据预先准备，从未变换向量生成码字、尺度与偏置。STPQ 使用原底库和行映射，在窗口内分配输出，拼接变换列供偏置使用，包含原编码器的有限性检查与直方图，最终重排、正交检查和变换哈希在此窗口之外。cuVS 的 prepare_quantization_on_gpu 在窗口前已分配码字和工作区，quantize_on_gpu_only 从紧凑非零 FP32 行 gather，逐簇生成因子并直接写倒排存储。中心初始化和短码转置在 A 后完成。无法从融合操作中扣掉存储时间。

**B 已测且可比。** 同一冻结原生 K=2000 中心与标签，重做零向量映射、排序、offsets、PCA、变换、编码与布局，直至可查询。cuVS 使用 construct_on_gpu 和短码转置。**C 已测且可比。** 只有归一化 GPU 输入和配置进入计算。每次训练原生 balanced L2Expanded 分区，seed 137、20 轮、512K 训练上限、全库 predict。STPQ 用独立分区包装器，之后按编码上下文再次构造行映射，cuVS 用原生 build。两侧均包括查询初始化。C 不读取已载入的冻结参数，保留在进程中的只读输入计入显存起点。两侧每集各六次 C 的标签哈希均不同，按协议配对，不主张逐行相同。

TCR、Torch 2.6.0+cu124、V100-SXM2-32GB、4 CPU 线程。原生桥沿用 cuvs_bench_env 的 nvcc 和原隔离源，sm_70，8-bit individual，fast=false，LUT16 仅用于冒烟。每集同卡，两侧串行，正式第 1/3/5 轮 STPQ 先。轮间在计时外清理对象和 Torch 缓存。GPU 同步前后包围主机 wall-clock。内部复制、CPU 与检查保留，上传、磁盘、JIT、查询、独立审计排除。每轮边界检查独占，未连续监视瞬时占用。下表列四分位区间和按轮配对 bootstrap 2,000 次、seed 100 的描述性区间，五对样本的区间精度有限。""")
 def quart(r,m):return '–'.join(f"{float(r[m+'_'+k]):.3f}" for k in ['q1','q3'])
 add(table(['Dataset','Window','STPQ Q1–Q3 s','cuVS Q1–Q3 s','Ratio 95% CI'],[[r['dataset'],r['window'],quart(r,'stpq'),quart(r,'cuvs'),f"{float(r['lo95']):.2f}–{float(r['hi95']):.2f}"] for r in sums]))
 add('## 2. 输入、布局及显存\n\n数值对为 STPQ / cuVS，单位 MiB。C 常驻按张量 storage 或原生指针去重，含原始 ID 映射，不含原始底库和建库工作区。峰值取独立诊断的 NVML 进程 10 ms 采样，含上下文和内存池，可能漏掉短峰。增量相对该次窗口起点。Torch 活跃量看不到全部原生分配。A 的原生拆分实现额外保留一份旋转中心，正式索引以 B/C 为准。')
 rows=[]
 for ds in DATASETS:
  a=read(OUT/ds/'INPUT_AUDIT.json');n,d=a['shape'];dim=DIMS[ds]
  v=[ds,n,a['zero_rows'],'/'.join(map(str,dim)),f"{np.dot(dim,[16,8,4])/d:.3f}"]
  for k in ['resident_MiB','nvml_peak_mib','nvml_extra_peak_mib','torch_peak_mib']:
   v.append(' / '.join(f"{float(i[k]):.2f}" for i in mem if i['dataset']==ds and i['window']=='C'))
  rows.append(v)
 add(table(['Dataset','N','Zeros','D1/D2/D3','bit/dim','Resident','Peak','Extra','Torch'],rows))
 add("""各段均为 32D 对齐，五个总维度均无额外 128D padding。非等码长，LAION 常驻高于 cuVS。P4 DBpedia 按锁定行号从源向量分块归一化。DEEP 为 256D。Cohere、GIST 用冻结 P1/P2 数据。GIST 排除十条零向量编码，查询合并零分。LAION Image 是 P4 S100。补充范数检查发现 LAION 最大偏差 0.00064534，未通过 1e-4 诊断。按 P4 prepare_data.py:12 和 P3 data.py:11 逐行复现，源 FP16 以同精度归一化再存 FP32，990,448 行与缓存完全相同。两侧输入一致，不能声称 LAION 在 FP32 中完成归一化。没有重写底库。

## 3. 分项与瓶颈

STPQ 经 p6_build_profile/worker.py → stpq.py → equal_bit_p06/codec.py → p3_template_tradeoff/data.py 的 index。PCA 用 seed 100 的 100K 非零残差，FP64 未中心化二阶矩和 eigh。非头段 CPU 高斯 seed 100、GPU FP64 QR 后与 PCA 列合并。每段 16,384 行分块读底库减簇心，残差重复三遍，另算偏置交叉项。每段投影一次，无独立全库旋转 GEMM。GIST 存 β_total，其他为 β_delta。B/C 保留正交检查及变换哈希。

下表为独立 B 的 CUDA 事件跨度秒数、占该次 B 同步壁钟百分比和区间调用数。残差行不含拟合样本，search 的每次区间各遍历 41 档。事件包含设备等待主机发射的间隙。主机提交区间含阻塞，与设备执行重叠，不可相加。""")
 names=list(dict.fromkeys(r['stage'] for r in s if r['method']=='STPQ' and r['window']=='B'))
 def entry(i):return f"{float(i['gpu_event_s']):.5f} / {float(i['wall_share_pct']):.2f}% / {i['calls']}"
 add(table(['Stage · s / % / calls',*DATASETS],[[name]+[entry(i) for i in s if i['window']=='B' and i['stage']==name] for name in names]))
 add('下表为 STPQ 独立 C 的聚类子区间，已包含在分区总跨度中。cuVS 原生完整构建未暴露独立 fit/predict 计时，不能拿 STPQ 子区间替代。最后一列取另一次导出分区诊断中原生构建内部的编码循环计时，未计入正式比值。')
 add(table(['Dataset','Train s','Predict s','C event residual s','C profile vs formal','Repeat C wall s','Native encode loop s'],[[r['dataset'],*[f"{float(r[k]):.4f}" for k in ('train_gpu_s','assign_gpu_s','unattributed_s')],f"{float(r['instrument_diff_pct']):+.1f}%",f"{read(OUT/r['dataset']/'EXTRA_AUDIT.json')['seconds']:.4f}",f"{read(OUT/r['dataset']/'EXTRA_AUDIT.json')['native_fresh_replay']['native_internal_encode_s']:.4f}"] for r in pc if r['train_gpu_s']]))
 add('DEEP 首次 C 插桩偏慢 42%，追加诊断为 4.22 s，正式计时仍取 3.85 s。分项与预测使用原始独立诊断，未挑选更快记录。其余窗口插桩偏差、未归因时间见 PROFILE_CHECK.csv。')
 add('## 4. 时间线证据\n\nNsight Systems 2024.6.2 只采 B。按外层 NVTX 区间合并 kernel、Memcpy 和 Memset 时间，Gap 表示该进程未见设备活动。Sync 为主机 API 等待，Alloc 为 CUDA 分配及释放调用，均可与 GPU 时间重叠。拷贝量仅为显式 Memcpy。')
 add(table(['Dataset','Method','Wall s','Kernels','GPU union s','Gap s','Sync calls / s','Alloc calls / ms','Copy MiB / ms'],[[r['dataset'],r['method'],f"{float(r['wall_s']):.3f}",r['kernels'],f"{float(r['busy_union_s']):.3f}",f"{float(r['gaps_s']):.3f}",f"{r['sync_calls']} / {float(r['sync_host_s']):.3f}",f"{r['allocator_calls']} / {float(r['allocator_host_s'])*1e3:.2f}",f"{float(r['copy_bytes'])/2**20:.1f} / {float(r['copy_s'])*1e3:.2f}"] for r in readcsv('TIMELINE')]))
 add("""STPQ 的两段搜索合计在 DBpedia 启动 221,552 个 kernel，在 Cohere 和 DEEP 各 223,368 个。DBpedia 仅两段选码的 kernel 时间即 10.77 s，FP64 逐元素乘法为整条 B 时间线最大单类热点。DEEP 的追踪壁钟 5.49 s，明显高于正式 3.36 s，主机调度与跟踪开销无法精确分离。cuVS 每集仅约一万个 kernel，其中 exrabitq_fused_kernel_batch_ori 调用 2,000 次。源码见冻结 ivf_gpu.cu 的 424、544、568、1126 行以及 fixed_cuvs_partition/bridge.cu。完整名称、次数、均时及累计时间见 KERNELS.csv。

每次 8,192 行分块内 41 档逐一评估，并未物化全库距离矩阵。DBpedia 的 768D 尾段单个满块 FP64 临时矩阵为 48 MiB，FP32 全段输出约 2,927 MiB，均为形状推算。大量张量操作不等于同等数量的驱动分配。打包入口 bool 检查和直方图会触发同步。DBpedia 的两处打包区间记录了 6.72 s 主机同步，包含等待先前搜索完成，不能当作打包独占开销。没有 DRAM 硬件计数器数据，无法判定带宽饱和。

## 5. 下一轮优先级与理论空间

以下对编码模块按操作合并，按五集 B 占比算术平均排列。完整 C 另含不可忽略的共同聚类开销。每项独立估计，f 为该操作占对应独立窗口壁钟的事件跨度。预测为 1/(1−f+f/s)，不叠加多个操作的预测。""")
 rows=[]
 for w in 'BC':
  for phase in ['Both searches','Packing','Bias']:
   a=[r for r in readcsv('AMDAHL') if r['phase']==phase and r['window']==w]
   rows.append([w,phase,*[f"{np.mean([float(r[k]) for r in a])*factor:.3f}" for k,factor in [('event_s',1),('share',100),('speed_2x',1),('speed_5x',1),('limit',1)]]])
 add(table(['Window','Operation','Mean s','Mean %','2×','5×','Limit'],rows))
 add("""1. **选码**。equal_bit_p06/codec.py:24–35 每块重复逐元素算子、FP64 转换和行归约。优先尝试固定 41 档融合选码，先保留严格大于的并列规则、FP64 累加、floor 边界和 FP32 LS。归约顺序可能改变最优码，需逐码核验。低维重点减少启动，高维重点减少中间写回。
2. **打包与块间同步**。codec.py:5–15、37–44 使用通用逐字节循环及范围检查。可评估 8-bit 直接写、4-bit 两码合并和批量检查。验证高低半字节顺序、尾块、直方图和越界检测。不把主机等待全部视作可节省成本。
3. **偏置**。p3_template_tradeoff/data.py:47–49、82–89 和 codec.py:46–49 重新解包并做 FP64 交叉项。可评估复用编码阶段坐标和残差，合并归约后再舍入。重点检查 β_head、β_total 与差值舍入。DBpedia 此项比打包更贵。PCA 与随机旋转已经合并，重复残差和分块优化可后续验证，优先级低于选码。

## 6. 复现与异常

- STPQ 各集各窗口预热与原 materialize/index 在相同参数下核验全部张量哈希和前 32 条 Top10。另将插桩版 C 与原实现逐张量比对。4/8-bit 打包、尾块、尺度及偏置见 SMOKE_TEST 和 EXTRA_AUDIT。不同方法之间不要求返回同一 ID。
- GIST 首次 B 原生预热的有序 ID 断言失败，后续 10 个缺少完整预热的样本全部剔除，原始文件保留。18 组固定分区诊断均为相同集合和逐位相同向量。完整重测见 GIST/REPAIRED_B.json，原始 FORMAL_COMPLETE 仍为 PARTIAL，恢复凭证见 RECOVERY.json。首次 GIST 显存诊断多保留了一份输入，MEMORY.csv 使用独立进程 isolated 的重采值，原记录保留。
- **GIST 新分区严格 ID 重放未通过**。一次第 10 名在 ID 681908 与 681946 间变化。又用六份新分区各做原版和隔离版重放，共 12 组。两条路径分别有 5 和 8 个查询行出现集合差异，差异位置的向量均逐元素相等。原生 C 的构建和查询有效，其计时只说明建库开销，不能保证 ID 级完全复现。其余四集额外重放通过。首轮失败未保存差异 ID，具体例子来自后续复查。
- 配置锁在正式测量前写入，测量源码清单在后台启动后补录，审计核对其后未改。失败日志保存在本地 logs，恢复、计时与核查 JSON 随报告归档。Git 不含数据、索引、二进制和大型 trace。
- 图表为 BUILD_TIMES、ENCODING_BREAKDOWN、HOTSPOTS，各有 PNG/PDF。详见 SUMMARY、STAGES、MEMORY、PROFILE_CHECK、AMDAHL、NVTX_SUMMARY、TIMELINE、CUDA_API、COPIES 和逐集原始文件。运行说明见 baseline/stpq/p6_build_profile/README.md。
""")
 (OUT/'REPORT.md').write_text('\n'.join(lines))
if __name__=='__main__':main()
