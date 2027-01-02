# SpectraDedup P10-B

在 /home/lwx 的 main 执行。依赖 TCR (Python 3.10、NumPy、PyTorch 2.6.0 + cu124、Matplotlib)，仅 GPU 路径需要 CUDA 工具链、V100-SXM2-32GB、归档 encoder.so 和原数据。冻结参照 06786949。结果根目录 V100/stpq/p10b_cost_model/run_20270102_01。已有 archive 足以重绘和复算表格。所有性能测试均需遵守 AGENTS.md 的授权范围。

## 只读历史和 CPU 复算

从仓库根运行。保留 sealed 文件，重新执行同名步骤必须与原锁一致。测试覆盖合成训练复算、预测一致性、跨目标单索引约束、拒选、并列和成对比值。

    export PATH=/home/lwx/.conda/envs/TCR/bin:$PATH PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
    export MPLCONFIGDIR=/tmp/lwx_p10b_20270102_01/mpl
    pkg=baseline.stpq.p10b_cost_model
    CUDA_VISIBLE_DEVICES='' python -m unittest "$pkg.test_offline"
    CUDA_VISIBLE_DEVICES='' python -m "$pkg.audit"
    CUDA_VISIBLE_DEVICES='' python -m "$pkg.plots"

audit 使用现有 DECISIONS、WINNERS、原始发现与复测日志重新生成结果表，核查历史版本需完整 Git 历史。plots 仅从 CSV 重画。若要重新从 20 份 P9.5 缓存复现选择，需要 /tmp/lwx_p95_20261229_01/<dataset>/P_1.npz 至 P_5.npz。先依次执行 core、selection、history、plan 模块。前 3 步也可通过 bash baseline/stpq/p10b_cost_model/job.sh offline 在隐藏 GPU 的 tmux 中前后执行。缺少原始快照时按原归档恢复并匹配 SHA256，不能代入新分区。

## 后台测量与断点

仅在已确认的本次四集任务中执行。每次 worker 都会核对 LOCK、GPU UUID 和占用。原机经核实使用 V100 6、7，其他会话需要自行核实空闲卡。命令创建独立的 tmux server，SSH 断开不会结束会话。会话退出后通过状态文件查看退出码。

    a=baseline/stpq/p10b_cost_model
    t=/tmp/lwx_p10b_20270102_01
    mkdir -p "$t"
    printf 'DBPEDIA\nGIST\n' > "$t/gpu6.plan"
    printf 'COHERE\nDEEP256\n' > "$t/gpu7.plan"
    bash "$a/job.sh" gpu6
    bash "$a/job.sh" gpu7
    tmux -L lwx_p10b_0102 list-sessions
    cat "$t"/gpu*.status
    tail "$t"/gpu*.log

进程异常时先查日志。用同卡同命令恢复，已完成的 RETEST 整集跳过；发现按 DISCOVERY_切分 续跑，WINNERS 已锁定时拒绝变更，复测未完成则整组重做。每份输出有同名 SHA256。计时未完整落盘的时段不能拼接入正式数据。完成后用上方 audit 与 plots 汇总。新的一轮独立实验必须单独锁定目录，不能覆盖本轮。分支保留只读，不更改生产默认。

## B3 跨设备工具

本轮无授权的异构设备，不执行新卡测量。以下为未来经授权后的接口。单卡进程按目标设备 compute capability 编译原查询扩展。需安装对应 CUDA 工具链，使用新扩展缓存，先核验 FP16 路径、索引哈希和 Top10 一致。未对新架构验证，不保证旧 CUDA 源码在任意设备可编译。新设备的真实查询必须用同一索引和评测协议另采，不能把 V100 网格当新卡结果。

    export TORCH_EXTENSIONS_DIR=/tmp/smq-target-specific
    CUDA_VISIBLE_DEVICES=GPU-REPLACE python -m "$pkg.transfer" calibrate --out /tmp/new-calibration.json
    python -m "$pkg.transfer" evaluate --grid /tmp/new-grid.json --calibration /tmp/new-calibration.json --out /tmp/transfer.json

calibrate 使用 P7 的 72 个合成配置，从本机时间拟合 CM-11，记录耗时、架构和原始时段。复用配置而非合成张量字节。evaluate 接收 JSON 数组，字段与 DISCOVERY.csv 相同，其中 s 是三个整数的数组，state 为冻结快照 SHA256，batch/L/C/R 为整数，median 为设备实测每批秒数，recall 是原始 ID Top10 检索分数。每集传同一设备的完整回放池发现网格，允许仅 DEEP256、DBPEDIA、GIST。分别用 V100 与目标卡权重在封存的相同回放记录上打分。输出设备内预测误差、排序、达标率所需逐项标记和相对本机固定索引池的发现保持率。省略 --calibration 即只评冻结系数。设备发现结果不能冒充正式独立复测。本轮 DEVICE_CONTROL 仅为 V100 侧诊断。
