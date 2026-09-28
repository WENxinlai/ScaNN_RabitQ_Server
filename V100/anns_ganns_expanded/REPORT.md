# GANNS 两阶段百万规模复测报告

本轮按用户确认的两阶段方案完成。数据均为1M base、独立query前1000/10000、cosine归一化L2、k=10；查询使用预热2次、3组×3次同步wall time，查询计时包含常驻GPU输入、SearchK和同步，不含初始传输、结果回传、GT和JIT。每个建图配置完成3次fresh build，建图计时包含图构建工作区与同步。

第一阶段固定原GANNS-NSW建图配置 `d_min=16,d_max=32,M_build=64,local_graph_size=2000`，扩展搜索 `M=32/64/128/256/512` 和 `e<=M` 的1、2、4…512预算。第二阶段只在LAION上触发：第一阶段最高Recall低于0.95，因此使用 `d_min=32,d_max=64,M_build=128` 并扫描同一预算。高质量图的度数为64，故查询跳过无效的 `M=32`；该预算会导致上游SearchK共享内存越界，已保留失败记录并在报告中明确。

原始结果：`T2I.json`、`LAION.json`、`LAION_dmin32_Mbuild128.json`；图表：`QPS_RECALL_EXPANDED.png`、`BUILD_TIME_EXPANDED.png`。高质量图文件位于忽略目录 `index/`，不上传Git。

## 建索引时间

|数据集/配置|三次耗时(s)|均值±SD(s)|
|---|---:|---:|
|T2I search-expanded|5.849, 5.847, 5.847|5.848 ± 0.001|
|LAION search-expanded|13.515, 13.513, 13.514|13.514 ± 0.001|
|LAION high-quality-build|91.563, 91.210, 90.576|91.116 ± 0.500|

## Recall上限与最快门槛点

|数据集/配置|Batch|最高Recall (QPS)|≥0.85最快点|≥0.90最快点|≥0.95最快点|≥0.97最快点|
|---|---:|---:|---:|---:|---:|---:|
|T2I search-expanded|1000|0.95660 (11.28k)|0.86430/73.65k|0.92220/31.75k|0.95660/11.28k|—|
|T2I search-expanded|10000|0.95720 (15.69k)|0.86308/156.12k|0.92275/72.60k|0.95720/15.69k|—|
|LAION search-expanded|1000|0.90650 (12.11k)|0.86230/33.03k|0.90650/12.11k|—|—|
|LAION search-expanded|10000|0.90551 (16.30k)|0.86499/38.49k|0.90551/16.30k|—|—|
|LAION high-quality-build|1000|0.95960 (3.34k)|0.89870/13.84k|0.93830/8.40k|0.95040/4.35k|—|
|LAION high-quality-build|10000|0.95867 (4.23k)|0.89818/31.62k|0.93590/7.92k|0.95030/5.50k|—|

## 结论

- 原配置的低Recall主要受搜索预算限制。仅扩大 `M/e` 后，T2I最高Recall从此前约0.923提升到0.9566/0.9572；LAION从约0.862/0.865提升到0.9065/0.9055。
- LAION继续提高建图质量后，最高Recall达到0.9596/0.95867，说明LAION还受到建图质量影响。当前结果支持“参数与建图配置造成主要限制”，不能把此前低上限归因于GANNS算法本身。
- 高质量LAION图的建图均值约91.116s，显著高于原配置13.514s；查询最高Recall点QPS约3.34k/4.23k，低于原图在较低Recall处的吞吐，体现建图质量、搜索预算与查询速度的权衡。
- 阶段一和阶段二均未达到0.99；本轮严格保留全部实测点，不用插值补齐曲线。若要覆盖0.99，需要继续提高建图质量或探索预算，并重新确认计时和显存范围。
- 高质量图首次使用 `M=32` 会触发上游SearchK越界；已通过跳过 `M<degree` 的无效组合完成可复现测量。修复后的适配器保留边界保护和V100动态共享内存设置。

## 复现入口

- 第一阶段：`CUDA_VISIBLE_DEVICES=<空闲卡> TCR/bin/python baseline/ganns_adapter/benchmark_expanded.py --dataset T2I|LAION`。
- 第二阶段建图：`benchmark_build_quality.py --dataset LAION --d-min 32 --m-build 128`。查询失败恢复/正式扫描：`resume_build_quality.py --dataset LAION --d-min 32 --m-build 128`。
- 仅生成PNG，不生成PDF；所有原始JSON和失败信息保留。
