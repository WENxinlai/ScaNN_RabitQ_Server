# 第三轮：top-10固定展开和向量化装载

2026-10-10用户明确确认LAION/SIFT串行验证。各1M、同一空闲V100、数据集独立进程，固定相同索引；独立query前1000/10000、cosine精确GT、k=10。图构建参数、量化及搜索预算保持。

沿用第二轮各batch的tile/D分块/context：LAION1000为32/D128＋context，LAION10000为64/full-D无context，SIFT两种batch为64/full-D＋context。

- 对比reference、第二轮、仅top-10固定展开、仅向量化装载、组合。
- 先测历史Recall≥.90/.95/.98的top_c，再固定胜出实现测全部历史预算（LAION44/SIFT25）。若新实现完整网格出现回退，保留原始记录并保留整条第二轮配置，不逐预算拼接最优实现。
- 预热2次＋3组×3次；主QPS=预处理均值＋完整pipeline均值，包含任务准备/扫描/最终top-k；读取、初始传输、GT、JIT、构建排除。静态context准备时间/字节单列。
- 噪声或相对第二轮回退时反序复测并合并组。输出ID、分数、Recall与reference一致；GPU竞争时终止并保留部分结果。
- 原版及前两轮CUDA完整保留，默认reference不变。新增selection_v3.cu/selection.py，独立变体开关。
- 优先测试边界维度、query/candidate尾块、空簇、相同与交错同分、非默认stream/context；Compute Sanitizer memcheck通过后再正式计时。
- 仅PNG，两线原版/优化图及五方法汇总图保持历史来源可追溯。T2I与其他baseline本轮不重测。

当前状态：已完成。905项正确性与memcheck 0 errors通过；GPU6上LAION→SIFT独立进程严格串行，全部44/25预算完成，两种batch均选择组合版，全部ID/分数/Recall一致、QPS高于第二轮。详见REPORT.md与VALIDATION.json。
