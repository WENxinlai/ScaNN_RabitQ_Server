# 磁盘空间处理记录（2026-12-06）

已完成：`/home`可用空间从5.25 GiB增加到32.26 GiB，实测释放27.02 GiB。`/tmp`仍约3.1 GiB；未发现其他有30 GiB空闲的持久磁盘。

清理范围：pip的HTTP/wheel下载缓存；Conda安装压缩包、仓库索引及解压包缓存；已转换完成的GIST/Deep原始HDF5下载文件。逐项记录见 `DISK_CLEANUP.json`，554项均删除成功。Conda解压目录含与环境硬链接的文件，清理目录账面体积不能直接等于释放量；以上释放量使用文件系统可用空间差值。

清理前检查5118个符号链接，未发现当前home目录内链接解析到Conda包缓存。仅操作缓存目录，未操作 `.conda/envs`。TCR PyTorch导入和CPU线性求解、cuvs_env的CuPy/cuVS/IVF-Flat/IVF-PQ/CAGRA导入、cuvs_bench_env的Python/NumPy与NVCC版本检查通过。编译环境CuPy未能导入，未因此安装或改动环境；本次没有运行GPU性能测量。

GIST和Deep的标准化base/query逐字节SHA256均与既有manifest相符。保留 `.cache/stpq/decoupled_v2/` 下的标准化数据、GT、分区和原始来源/hash记录。原始HDF5未来若需重新预处理或使用Deep全部9.99M数据，需要重新下载；本轮与后续既定实验使用已保留的百万标准化数据。

所有实验报告、原始结果、T2I/SIFT/LAION数据和已有索引缓存均保留。新数据拟放在 `/home/lwx/.cache/e2e_final/`，下载前再次核查剩余空间。30 GiB为阶段1预留预算，后续多基线索引按需串行构建，不能假定全部索引同时留盘均能容纳。

阶段1仍待实验网格确认；没有开始正式下载或评测。
