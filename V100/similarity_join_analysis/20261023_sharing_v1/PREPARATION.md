# 16/32-query共享实验：实现完成，性能等待GPU

目的：固定T2I1M/c48、同索引/候选/WMMA/融合top10，比较当前32条共享、同共享内存容量的32条共享控制、两组16条独立加载。范围与解释边界见baseline/similarity_join_analysis/sharing/PROTOCOL.md。

已完成24组合成正确性、局部/最终ID和分数一致、memcheck零错误。未完成正式速度测量。GPU2和GPU6两次尝试均在正式计时前因其他作业占用退出；自动选卡也未找到空闲卡，五分钟等待超时。这些记录分别保留，不含有效性能点。

后台队列状态见QUEUE_STATUS.json；成功后RESULT_POINTER.json指向最终报告和PNG。没有RESULT_POINTER.json时不能声称实验已完成或已有加速结论。稳定空闲卡出现后再做全部三版本/两batch的同卡串行测量。

后续完成：最终采用formal_attempt_002；报告见RESULT_POINTER.json，队列已结束。此前等待记录作为历史保留。
