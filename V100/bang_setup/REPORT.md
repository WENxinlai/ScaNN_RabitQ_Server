# BANG-InMemory V100 接入验证（2026-09-25）

结论：已在单卡 V100 跑通三种维度，未修改上游搜索 kernel。继续接入具有可行性；高召回配置与百万性能待验证。

| 数据集 | 维度 | base/query | Recall@10（固定小配置） | CUDA memcheck |
|---|---:|---|---:|---|
| SIFT | 128 | 4000/257 | 1.00000 | 0 errors |
| T2I | 200 | 4000/257 | 0.95175 | 0 errors |
| LAION | 512 | 4000/257 | 0.36226 | 0 errors |

所有批次1/17/257均检查合法且不同的top10 ID、两次进程结果一致、候选FP64重排以及缓冲区容量。共18次查询验证＋3次memcheck。

固定R=64、build L=100、PQ32 bytes/vector、search L=64；FP32归一化、独立FP64 cosine GT。小数据容易或配置强弱不同，不能据本表推断百万规模或算法召回上限。LAION Recall偏低，下一步需定位候选覆盖/量化精度后再制定正式搜索网格。

已解决：缺失可选BFS预热定义造成链接失败；编译期数据配置；DiskANN旧版格式转换；rank-major输出解码。原始编译失败日志保留为compile_upstream.log。

未进行QPS比较：原CLI打印的耗时包含不同计时边界及本轮诊断导出，不能直接用于正式图表。尚需常驻GPU计时接口与新的评测协议确认。CPU DiskANN建图/PQ须明确标注，不能称纯GPU构建。

复现命令、源码版本、环境和后续限制见 [适配说明](../../../baseline/bang_adapter/README.md)。原始测试记录见各*_CORRECTNESS.json及*_memcheck.log；不上传数据、图索引和第三方源码。
