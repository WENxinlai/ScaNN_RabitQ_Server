# Jasper V100 接入与百万规模评测

官方论文：[GPU-Accelerated ANNS: Quantized for Speed, Built for Change](https://arxiv.org/abs/2601.07048)。官方代码：[saltsystemslab/Jasper](https://github.com/saltsystemslab/Jasper)，固定 `a0173f41a0240ff52800b42320fa0132603f9e08`（2026-10-20）。本次选择官方 RaBitQ beam search，未启用 directional beam search、host-memory 搜索或动态更新。

## 环境及兼容性

- GPU：V100 sm70。官方 CMake 的 FFI 架构列表缺少 sm70，`v100_build.patch` 补充本机目标，并仅实例化本轮所需的官方 FP16/R64/L2 配置，减少编译开销。
- Python/PyTorch 使用 TCR（2.6.0+cu124），编译器与CUDA数学库使用现有 `cuvs_env` CUDA12.9。最新 Gallatin 依赖显式要求 CUDA≥12.8，故没有降低其版本检查。
- TVM FFI `0.1.15.post2` 安装在独立 `.cache/jasper_20261030/python_deps/`。未覆盖现有环境包。
- 源码及依赖只存本地缓存，不纳入项目Git；编译输出 `/tmp/lwx_jasper_cuda129_20261030/`。完整版本、编译日志和正确性记录在 `V100/similarity_join_analysis/20261030_jasper_setup/`。
- `setup.py` 固定主仓库及Gallatin/WarpSpeed/argparse commits并提供重建入口。`run.sh`设置数学库路径和GPU可见性。

## 正确性

`CORRECTNESS_001.json`覆盖2048 base、65 queries、128/200/512维，beam=16/64/256/1536，每个配置2次，共24项。检查所有ID合法/无重复、分数有限且有序、重复运行ID/分数相同，64条查询的返回距离用CPU FP64独立核对FP16存储向量，保存/加载图后再量化也保持结果。

最大返回距离误差 `3.85994e-7`；最高预算下128/512维Recall=1，200维Recall约.99846。Recall基于原始归一化FP32向量的精确GT，FP16存储导致的排名边界差异保留。

## 运行

```bash
/home/lwx/.conda/envs/TCR/bin/python baseline/jasper_adapter/setup.py
JASPER_GPU=0 bash baseline/jasper_adapter/run.sh --mode correctness --output /tmp/jasper_correctness_new.json
JASPER_GPU=0 bash baseline/jasper_adapter/run.sh --mode formal --dataset SIFT --output /tmp/jasper_sift_new/RESULT.json --cache /tmp/jasper_indexes_new
```

正式三数据集使用相同命令分别指定SIFT/T2I/LAION，必须串行。入口拒绝覆盖已有结果或图缓存；正式文件写到 `V100/similarity_join_analysis/20261030_jasper/{dataset}/RESULT.json`。缓存图默认 `/tmp/lwx_jasper_indexes_20261030/{dataset}.graph`，图包含FP16向量和邻接表；RaBitQ码重载时用相同seed重新生成。缓存不提交。

用户已确认的完整参数与计时见 [FORMAL_PROTOCOL.md](FORMAL_PROTOCOL.md)。`runner.py`内 `build()`、`query()` 明确计时范围，调用官方Graph API；没有重写Jasper搜索kernel。`draw_results.py`核对旧五方法来源SHA，创建六方法PNG、门槛表、原始点表和建索引时间表。

`saved_index.save_s`记录缓存图写出及其SHA256校验的合计时间，不纳入fresh-build或查询QPS；它不能作为纯磁盘写出吞吐时间。

```bash
/home/lwx/.conda/envs/TCR/bin/python -m baseline.jasper_adapter.draw_results
```

索引加载不能替代fresh-build计时。历史五方法结果沿用GPU常驻口径；Hitcher的host-to-host结果保持单独展示。
