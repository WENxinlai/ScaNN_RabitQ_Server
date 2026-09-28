# GANNS NSW 接入（2026-09-24）

用户决定先落地容易编译、容易跑通的 GPU graph baseline，暂缓 PathWeaver 等适配成本较高的系统。本阶段选 GANNS 的 NSW 路径；HNSW 暂不展开。

## 来源和实现边界

- 官方仓库：https://github.com/yuyuanhang/GANNS
- 固定版本：`855e2cad3390acfd9c8308cb020ed5dbe69aec35`。
- 原始源码、二进制和临时向量/图位于被忽略的 `.cache/ganns/`，不上传第三方源码和索引。
- 使用 TCR 的 CUDA 12.4，`nvcc -O3 -arch=sm_70`；不使用上游 CMake 默认的 Debug / `-G`。
- 128、200、512 维分别编译。FP32 归一化向量上使用原生 L2，精确 GT 使用归一化向量的内积（cosine）；边界浮点差异仍可能存在。
- `resident.cu` 直接包含上游 `nsw_op.h`，调用原始 `SearchK`，保留 256 threads/block、每 warp 一条 query、图起点及完整搜索逻辑。上传、搜索、同步、结果下载各自独立；接口预分配 top10 输出。
- 上游 README 的 CLI 参数顺序与 `main.cu` 不一致。实际 CLI 为 `... k M n_e`；适配器使用具名 `M`（候选池容量，2 的幂）、`e`（上游 n_e，参与继续探索判断的候选范围，1≤e≤M），避免混淆。e 不等于固定距离计算次数。
- 当前启动方式保持上游默认48KiB共享内存限制，超限直接报错；不静默截断预算、不改 block 大小。

## 安装和正确性检查

```bash
CUDA_HOME=/home/lwx/.conda/envs/TCR LD_LIBRARY_PATH=/home/lwx/.conda/envs/TCR/lib /home/lwx/.conda/envs/TCR/bin/python baseline/ganns_adapter/setup.py
CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/home/lwx/.conda/envs/TCR/lib OPENBLAS_NUM_THREADS=8 /home/lwx/.conda/envs/TCR/bin/python baseline/ganns_adapter/check.py
```

检查使用三个真实数据集各前4000条base、前257条独立query，重新计算小规模FP64 cosine GT。原生CLI以NSW/d_min=16/M_build=64构建；比较batch=1/17/257、(M,e)=(32,16)/(128,128)的原生host-copy入口与常驻GPU入口的top10 ID，并检查重复运行、非法参数、无效/重复ID。小规模Recall只用于诊断，不代表百万规模性能。

产物：`V100/ganns_setup/CORRECTNESS.json`、编译与原生构建日志。日志中的上游计时输出不是正式可比性能数据。

2026-09-24检查已完成：物理GPU0，三个维度均编译成功，18组查询的官方/适配入口ID逐位一致、重复查询一致、无无效或重复ID；每个维度3个非法/超限预算均被拒绝。257条query的小规模Recall如下，仅用来确认搜索预算可调与正确性，不外推到1M：

| 数据集（base=4000） | M=32/e=16 | M=128/e=128 |
| --- | ---: | ---: |
| SIFT | 0.821790 | 0.978599 |
| T2I | 0.863424 | 0.994942 |
| LAION | 0.782879 | 0.962646 |

## 正式评测协议（2026-09-24用户已确认并完成）

1. SIFT/T2I/LAION各1M，单张空闲V100，与现有数据和精确GT缓存的hash一致；独立query前1000/10000，k=10，统一cosine。
2. 固定NSW索引：d_min=16、d_max=32、M_build=64，沿用上游初始化与local graph机制。首轮不扫描图结构或构建参数。
3. 查询候选容量M∈{32,64,128,256}；e∈{1,2,4,8,16,32,64,128,256}且e≤M。每batch30个组合，保留全部点；正式比较按相同Recall阈值的最快实测点，展示0.85–0.99。范围不足时先报告，不自行增加预算。
4. 预热2次＋3×3平均计时；必要查询预处理、搜索、GPU top10、同步计入，排除初始输入传输、GT和结果回传。索引和query常驻GPU。
5. fresh build三次。计入所有CPU/GPU建图工作、工作区、最终可查询状态和同步，单独排除初始base H2D与磁盘I/O。`setup.py`在缓存目录生成内存管理适配头文件：Data可包装已上传向量；LocalGraphCons复用该GPU指针；LocalGraphMerge保留最终GPU图，不再做仅用于CLI保存的D2H与释放；补齐上游小型CPU局部图缓存释放。原始kernel文件保持逐字一致，局部图CPU处理和GPU合并流程不变。每维两次小规模fresh build均与官方CLI图逐位一致后开始正式计时。
6. 正式产物另存 `V100/anns_ganns/`，保留原始JSON/日志/环境/源码hash，只生成PNG；历史CAGRA/GGNN复用结果须标记日期，不称同期复测。

正式入口：`python baseline/ganns_adapter/run_suite.py --gpu 0`（TCR环境）；使用EAGER模块加载，构建计时前完成库加载与初始数据上传，三个数据集顺序执行并每5秒监控GPU负载。已有结果禁止覆盖。

9次完整构建、180个参数点已完成，完整记录及图见`V100/anns_ganns/REPORT.md`。GANNS完整build均值SIFT/T2I/LAION为2.941/5.847/13.520秒；两个batch合计最高Recall为0.98455/0.92275/0.86499。三次图hash逐数据集一致，数据hash/预算/ID/QPS算术与GPU监控检查通过。当前NSW固定设置构建快，高Recall覆盖不足；不将这次结果表述为GANNS最佳配置。尚未扩展预算。

## 两阶段百万复测（2026-09-28）

`benchmark_expanded.py` 在原 `d_min=16,d_max=32,M_build=64` 图上扩展 `M/e` 搜索预算；`benchmark_build_quality.py` 构建 `d_min=32,d_max=64,M_build=128` 的高质量LAION图；`resume_build_quality.py` 从已完成的高质量图继续查询扫描，避免重复建图。结果和PNG图表位于 `V100/anns_ganns_expanded/REPORT.md`。高质量图的有效搜索预算从 `M=64` 开始，因为上游SearchK要求 `M` 不低于图度数；`M=32`会触发共享内存越界，不能作为有效测量点。
