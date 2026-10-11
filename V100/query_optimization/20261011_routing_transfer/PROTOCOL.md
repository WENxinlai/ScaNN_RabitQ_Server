# 第十三轮：任务准备融合迁移

2026-10-11用户要求扩展到SIFT大batch、LAION和T2I两batch。具体性能网格已获得用户明确确认（“同意，按此范围串行验证”）；按下述协议完成正式测量，结果与审计见REPORT.md和VALIDATION.json。

单张空闲V100（准备使用GPU5），SIFT→LAION→T2I独立进程串行；各自1M、固定P0索引、独立query前1000/10000、cosine精确GT/k10。保持现有scan/backend/context，只比较原版、当前版旧路由、当前版histogram路由。

| 场景 | 保持的扫描后端 | context | 诊断top_c | 完整预算档数 |
|---|---|---|---|---:|
| SIFT/10000 | scan_v8_q64_prefetch | 有 | 20/32/96 | 25 |
| LAION/1000 | scan_v7_q32_prefetch | 有 | 77/176/512 | 44 |
| LAION/10000 | scan_v7_q32_prefetch | 无 | 79/180/512 | 44 |
| T2I/1000 | scan_v6_q32_alias | 无 | 24/48/160 | 25 |
| T2I/10000 | scan_v6_q32_alias | 无 | 24/48/160 | 25 |

诊断预算来自历史Recall≥.90/.95/.98最快点；随后固定同一候选重放全部历史预算，包括低Recall区间。预热2次＋3×3，沿用manual预处理均值＋完整pipeline均值；计入预处理、全部动态准备和临时工作区分配、扫描、最终GPU top-k。排除IO/初始传输/结果回传/GT/JIT/build，静态context准备单列build/load。不增加搜索预算，不重测baseline。

任一配置组内波动>8%或候选回退时反序复核，合并保留全部组样本。全预算无回退才接纳，每场景固定配置，不逐预算拼接。所有ID/分数/Recall与同索引原版一致、0非法/重复ID；核验七张量索引及GT/输入/源码SHA、检查同卡无其他进程。SIFT小batch沿用第十二轮已接纳结果，不在本轮重测。

新增迁移测试63项（含10000×1024路由覆盖，D128/256/512边界、同分、重复调用、context/无context及非默认stream）、完整memcheck通过；17项focus racecheck/synccheck通过。原CUDA与routing实现均保持0de5f69版本。结果目录保留全部原始测量，图仅PNG：原版/接纳版、上一版/候选版及五方法汇总；baseline标注历史来源。
