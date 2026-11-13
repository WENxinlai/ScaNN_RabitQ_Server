# LAION NeMo固定历史复用结果（完整）

完成84配置/588次含预热调用；显存预检跳过0配置。逐条删除标记和共同参考核验通过。

QPS_RECALL图汇总Ours、SemHash skip exact/M4、cached SemDeDup与新cached NeMo四方法；历史完整NeMo保留在原目录。部分结果图只显示已经完成并通过审计的NeMo配置。

新版本使用官方S-only KMeans构建、恢复cuML predict、缓存按source/id排序的CPU历史分区，直接调用原官方分块核和既有Q来源屏蔽。每批不再启动Ray流程或序列化历史parquet；这些变化与聚类复用共同构成此适配，速度差不能全部归因于聚类单项。官方核仍执行S-S和Q-Q矩阵计算，Q-Q不会影响删除。

NeMo为原L2 KMeans分簇，SemDeDup为球面KMeans；同K不保证相同分区。K改变时独立构建S索引，跨批复用。构建单次观察/累计成本估算见SOURCES_AND_PREPARATION.json及CUMULATIVE_COST.csv。

TARGETS.csv以每次正式重复均达到召回目标且精确率满足99.9%筛选最快实测配置；未达记录not_reached。历史结果来自不同轮次，无同轮配对显著性检验。
