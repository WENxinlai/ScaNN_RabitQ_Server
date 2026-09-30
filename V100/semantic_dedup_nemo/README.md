# 静态跨数据集去重结果入口

当前验收目录：`validated_20260930/final_run/`，协议见
`baseline/nemo_adapter/PROTOCOL.md`。运行中以各 JSON 的 status 与 runs 为准；
最终汇总仅在三数据集、两方法、各三次全部成功后生成。

## 历史记录状态

- `formal/`、根目录 `smoke_t2i*.json`：早期调试记录，**不用于正式质量或端到端结论**。
  审计发现旧 SIFT fvecs 读取器错误；Ours 使用量化分数直接判阈值；
  缺少原向量精确验证与最终过滤写出；旧 NeMo 路径只直接调用 cuML。
  `status=complete` 仅表示当时程序执行完成。原文件保留以便追溯。
- `validated_smoke_v1/`：修正后的接口/小规模检查，不能作为百万规模性能。
- `validated_20260930/` 根目录的 LAION 试运行：不进入正式均值。
  其中发生过方法交接时进程重叠，随后停止该轮 Ours，改用串行 suite 重测。
- `validated_20260930/final_run/`：串行正式运行，每方法每数据集 3 次 fresh build，
  所有逐 query 分数、候选 witness 和精确 GT 分数保留在 CSV。

当前 baseline 名称为 **NeMo cross-dataset adapter**：使用安装版 NeMo 的
KMeans 配置、IdentifyDuplicatesStage 和 TextDuplicatesRemovalStage；
跨库簇内 pairwise 与单进程调度是本项目适配。结果不可写成未经修改的
官方 Ray self-dedup 完整工作流性能。
