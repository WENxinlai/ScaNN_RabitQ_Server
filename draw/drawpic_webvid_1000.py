import h5py
import json
import os
import glob
import matplotlib.pyplot as plt

# /root/autodl-tmp/project/QPS_recall_T2I_batch100_log
output_dir = "../1118/QPS_recall100_webvid_batch1000_log"
# output_dir = "QPS_recall_LAION_batch1000_log"
os.makedirs(output_dir, exist_ok=True)
algorithm_colors = {
    "FaissIVFFlat": "#1f77b4",        # 蓝色
    "IVFflatcuvs": "#ff7f0e",         # 橙色
    # "IVFPQcuvs": "#2ca02c",           # 绿色
    "ScaNN_CPU": "#d62728",         # 红色
    "Ours": "#9467bd",   # 紫色
    "ScaNN_CPU_parallel":"#ffe278" #黄色
    # "Optim_Reordered":"#17becf" #色
}
plt.figure(figsize=(6, 4))
json_paths = glob.glob(os.path.join(output_dir, "*.json"))
for path in json_paths:

    alg_label = os.path.splitext(os.path.basename(path))[0]

    # 如果算法名称不在预设的颜色字典中，则跳过不绘制
    # if alg_label not in algorithm_colors:
    #     print(f"Skipping '{alg_label}' because it's not in algorithm_colors.")
    #     continue

    with open(path, "r") as f:
        data = json.load(f)

    recalls = data["recall@100"]
    qpss    = data["qps"]
    color = algorithm_colors.get(alg_label, None)
    plt.plot(recalls, qpss, marker="o", label=alg_label, color=color)

plt.xlabel("Recall@100")
plt.ylabel("QPS")
# plt.title("QPS vs Recall@10 Comparison on LAION,batch_size=1000")
plt.title("QPS vs Recall@100 Comparison on webvid,batch_size=1000")
plt.legend()
plt.grid(True)
plt.tight_layout()
# plt.savefig(os.path.join(output_dir, "amd_batch_qps_recall_LAION1000.png"), dpi=150)
plt.savefig(os.path.join(output_dir, "nvidia_batch_qps_recall100_webvid1000.png"), dpi=150)
print(f"图已保存到：{output_dir}")

# import json
# from collections import defaultdict
#
# # JSON 路径
# path = "/root/autodl-tmp/project/search_batch_topk_mean_cap.json"
#
# # 读取 JSON
# with open(path, 'r') as f:
#     data = json.load(f)
#
# # 累积每个算子的总耗时（微秒）和调用次数
# durations = defaultdict(float)
# count = defaultdict(int)
# for e in data.get("traceEvents", []):
#     if e.get("ph") == "X":
#         name = e.get("name", "<unknown>")
#         durations[name] += e.get("dur", 0)
#         count[name] += 1
#
# # 计算所有算子的总耗时（微秒）
# total_all = sum(durations.values())
#
# # 准备统计表：算子名、总耗时(ms)、调用次数、平均耗时(ms)、占比(%)
# summary = []
# for name, dur in durations.items():
#     total_ms = dur / 1_000.0
#     cnt = count[name]
#     avg_ms = total_ms / cnt if cnt else 0
#     ratio = dur / total_all  # 占比（0~1）
#     summary.append((name, total_ms, cnt, avg_ms, ratio))
#
# # 按总耗时降序排序
# summary.sort(key=lambda x: x[1], reverse=True)
#
# # 输出格式化结果
# print(f"{'Name':<30} {'Total(ms)':>12} {'Count':>8} {'Avg(ms)':>12} {'Ratio(%)':>10}")
# print("=" * 76)
# for name, total_ms, cnt, avg_ms, ratio in summary:
#     print(f"{name:<30} {total_ms:12.3f} {cnt:8d} {avg_ms:12.3f} {ratio*100:10.2f}")
#
