# 第十一轮：SIFT小batch 64线程扫描

用户明确同意。SIFT 1M/batch1000、同一空闲V100 GPU5、固定P0索引、独立query/cosine精确GT/k10。比较原版、当前v8 q32（128线程）、独立v9 q32（64线程），优化版均沿用context。先top_c=20/40/80，再固定v9重放全部25档历史预算，保留负结果与所有原始点。

预热2次＋3×3；正式QPS沿用manual预处理均值＋完整pipeline均值，计入query预处理/任务准备/扫描/最终GPU top-k；排除IO/初始传输/GT/JIT/build/结果回传，静态context准备单列build/load。波动>8%或回退反序复核，合并保留全部计时组。要求ID/分数/Recall完全一致，全预算无回退才接纳。不扩大数据集/batch/搜索预算、不重测CAGRA。

改动限独立D128/Q32扫描实现：128→64线程，每线程预取4→8个uint32，动态shared保持12KiB，生产寄存器96→124、stack/local均0；保留累加顺序、评分公式和稳定top10规则。默认reference、全部历史kernel保留。

先16项正确性/memcheck、7项focus racecheck/synccheck和2项context集成/memcheck，再性能验证。图输出PNG，仅更新SIFT小batch，其他panel保留最近接纳版及历史baseline；SHA来源可追溯。

源码复核修正仅PROFILE分支的计数输出循环（4项）；初次测量与源码保存在同级`20261011_sift_twowarp_precheck_archive/`，不用于最终接纳/绘图。修正后重新进行全部安全检查和完整性能测量。
