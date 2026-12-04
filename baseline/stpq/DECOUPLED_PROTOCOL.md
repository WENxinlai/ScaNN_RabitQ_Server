# 解耦两阶段离线验证协议（2026-12-04）

状态：用户本轮已明确指定并授权完整离线网格；小规模正确性检查通过后运行。原STPQ Phase 0为NO-GO；不实现stpq_v1.cu。

- 数据：复用Phase 0的SIFT/T2I/LAION各1M与完整10K独立query、同一精确cosine top10 GT；缓存映射见README与offline_feasibility.load。LAION为图片base/文本query，缓存是CPU ScaNN AVQ；不重新聚类。
- 每数据集都测top_c=32/48/64，FP32 q·c选簇，固定相同候选集合。batch=10000指完整查询工作负载，可按簇/小块计算控制显存，不是单一PyTorch矩阵大小。
- 残差PCA：base-label对应残差，未中心化二阶矩，score=q·c+(qP)_head·((x-c)P)_head。原向量PCA：未中心化二阶矩，score=(qP)_head·(xP)_head。两者seed100抽同100K base训练，FP64特征分解，FP32旋转，不使用query或GT训练。称PCA旋转，明确未减全局均值。
- D按原生维度128/200/512报告。D'分别32/48/64、32/48/64/80、64/96/128/160；R=32/64/100/128。Head和旋转query舍入FP16，FP32点积；FP16有舍入误差，“无损”只表示head不再做低bit量化。
- 尾码：每向量自D'起每32维一组，末组补零；每组一个FP16 scale，signed symmetric整数[-7,7]占4bit槽，scale=maxabs/7，按实际保存scale编码、最近偶数舍入、截断。全零组解码0。记录明确量化定义，不声称该方案保证修复离群值。
- 全局Top-R：在所选簇联合候选上精确选择粗分Top-R；另测每簇local_k=16/32后全局合并，local截断是有损近似。各模式逐query选择并精排，不使用32-query候选并集。
- Recall@10@R：全库精确GT top10落入该query粗排候选的比例；另外报告候选集合内exact top10覆盖与FP16 top10保留率，区分路由/粗排损失。
- Stage2分数=head分数+解码尾部内积（残差模式加q·c）；报告最终Recall@10及delta=同候选原向量全维FP16 Recall−最终Recall。0.3%按0.3个百分点=.003。
- 增加相同Top-R用原全维FP16精排的oracle对照，区分候选丢失和尾码损失。全维FP16基线为原向量与query各自FP16舍入后的FP32点积，不用PCA完整旋转基线替代。
- 存储：同时报告向量payload与含共同FP32中心、int32 ID、int64 offsets及额外FP32旋转矩阵的索引比。4bit按实际分组补齐/打包字节估算，scale计入；PyTorch解码工作张量不当作压缩索引大小。
- 理论D/D'用原生D；输出逐query R/扫描量分布以及额外尾部算术比例R*(D-D')/(扫描量*D')，检查<0.5%和<5%假设。均不是实际加速/QPS保证。
- 选择：delta<=.003且D/D'>=2；按D/D'降序、压缩比降序、R升序、Recall降序选择，分别报告每top_c/候选模式与全数据集最佳。没有达标项明确NO-GO；不放宽门槛。保留全网格792条记录。
- 不测QPS/构建性能，不声称Stage2实际耗时<5%。只记录离线任务进度/耗时供运维；不计入性能结论，不启动生产kernel。
- 输出：V100/stpq/decoupled_feasibility/；原始JSON、全网格CSV、最佳配置表、数据/源码指纹与正确性检查。首次小规模正确性使用独立穷举参考，正式结果不得混入小检查。
