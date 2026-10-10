# 第五轮查询优化协议（2026-10-10，用户已确认）

用户确认：同意，LAION/SIFT串行验证。

- LAION/SIFT各1M，同一空闲V100、两个数据集独立进程串行，固定索引（七张量哈希与P0一致）。独立query前1000/10000、cosine精确GT、k=10。
- 保持第三轮tile/context：LAION1000 q32/D128/context；LAION10000 q64/full-D/no-context；SIFT两batch q64/full-D/context，128线程。
- 比较reference、第三轮、仅warp内评分/top-10、仅D256、组合。D256只测LAION两batch，SIFT跳过重复配置。以第三轮为对照，第四轮候选已淘汰。
- 先用历史Recall≥.90/.95/.98最快实测点的top_c消融，选择所有诊断预算不回退且QPS比值几何平均最高配置；固定胜出配置重放全部历史top_c。完整预算若任意点回退，整条曲线保留第三轮，不逐点拼接。
- 预热2次＋3组×3次；主计时为cast/pad/rotation平均＋完整pipeline平均。包含query预处理/任务准备/扫描/最终GPUtop-k；排除读取/归一化/初始传输/结果回传/GT/JIT/构建。静态准备单列归build/load，无新三次构建评测。
- 计时组max/min>1.08或候选回退时，反序复测全部配对配置，保留全部初测/复测组合并平均。
- ID、分数、Recall与reference完全一致，检测无效/重复ID。保持候选遍历、严格大于同分规则、评分表达式、浮点精度及升序16维WMMA累加顺序。
- 先726项边界/同分/stream/context检查与memcheck；再147项racecheck/synccheck子集。维度32/128/144/256/272/512，新增272覆盖D256尾块。
- 不重测其他baseline，不增加搜索预算；GPU监测发现同卡其他计算进程则停止并保留。输出原版/最终两线图与五方法汇总，PNG only，旧图不覆盖、T2I/其他baseline历史。

## 同步设计

warp内16条query的WMMA结果由该warp的lane0..15消费。结果store后用__syncwarp替代block barrier；装载和下一候选块前的block barrier保留，保护共享候选/查询数组不被提前改写。D128/D256维度块之间继续block同步，未引入第四轮常驻query或全block协作评分。
