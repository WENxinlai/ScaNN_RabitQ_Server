import os
import time
import json
import numpy as np
import faiss
import glob
import matplotlib.pyplot as plt
# --------------------------------------------------
# 1. 加载并预处理数据（LAION 示例）
# --------------------------------------------------
# 图像向量库
img_emb_path     = "../LAION/img_emb_0.npy"
# 文本查询向量
text_emb_path    = "../LAION/text_emb_0.npy"
# ground-truth 前 10 个邻居
gt_path          = "../LAION/knn_ground_truth0.npy"

# 只用前 1e6 个图像向量构建索引
dataset = np.load(img_emb_path)[:1_000_000].astype('float32')
dataset /= np.linalg.norm(dataset, axis=1, keepdims=True)

# 只用前 1e4 个文本向量做查询
queries = np.load(text_emb_path)[:10_000].astype('float32')
queries /= np.linalg.norm(queries, axis=1, keepdims=True)

# 取前 1e4 条 ground truth，top-10
true_neighbors = np.load(gt_path)[:10_000, :10].astype('int64')

# --------------------------------------------------
# 2. 定义 Recall@10 计算函数
# --------------------------------------------------
def calc_recall(found, ground_truth):
    found = np.asarray(found)
    bs, k = found.shape
    hit = sum(np.intersect1d(found[i], ground_truth[i]).size for i in range(bs))
    return hit / (bs * k)

# --------------------------------------------------
# 3. 构建 GPU 上的 IndexIVFPQ，并测量构建时间
# --------------------------------------------------
d       = dataset.shape[1]   # 向量维度
nlist   = 2000               # 倒排分区数
m       = 32                 # PQ 子量化器个数
nbits   = 8                  # 每个子量化器的编码比特数

# 3.1 初始化 GPU 资源
res = faiss.StandardGpuResources()

# 3.2 配置 GPU-IVFPQ
cfg = faiss.GpuIndexIVFPQConfig()
cfg.useFloat16     = False    # 半精度可选
cfg.metricType     = faiss.METRIC_INNER_PRODUCT
cfg.usePreassigned = False
cfg.use_cuvs       = True     # 如果安装了 cuVS，加速索引与扫描

# 3.3 创建 GPU-IVFPQ 索引
gpu_index = faiss.GpuIndexIVFPQ(
    res, d, nlist, m, nbits,
    faiss.METRIC_INNER_PRODUCT,
    cfg
)

# 3.4 训练 + 添加，并记录构建时间
t0 = time.perf_counter()
gpu_index.train(dataset)
gpu_index.add(dataset)
t1 = time.perf_counter()
build_time = t1 - t0

print(f"[IVFPQ] 构建完成：nlist={nlist}, m={m}, nbits={nbits}, time={build_time:.3f}s")

# --------------------------------------------------
# 4. 遍历不同 nprobe，测量 QPS 与 Recall
# --------------------------------------------------
bench_nprobes = [32, 64, 128,  256,512, 1024]
num_queries   = queries.shape[0]
k             = true_neighbors.shape[1]

results = {
    "build_time_s": build_time,
    "nprobe":       [],
    "recall@10":    [],
    "qps":          []
}

for nprobe in bench_nprobes:
    gpu_index.nprobe = nprobe


    # 批量查询并计时
    t0q = time.perf_counter()
    D, I = gpu_index.search(queries, k)
    t1q = time.perf_counter()

    duration = t1q - t0q
    qps      = num_queries / duration
    recall   = calc_recall(I, true_neighbors)

    print(f"nprobe={nprobe:4d} | query_time={duration:.3f}s | QPS={qps:.2f} | Recall@10={recall:.4f}")

    results["nprobe"].append(nprobe)
    results["qps"].append(qps)
    results["recall@10"].append(recall)

# --------------------------------------------------
# 5. 保存结果到 JSON
# --------------------------------------------------
# output_dir = "QPS_recall_log_LAION"
# os.makedirs(output_dir, exist_ok=True)
# alg_name = "FaissIVFPQ"
# outfile = os.path.join(output_dir, f"{alg_name}.json")
# with open(outfile, "w") as fout:
#     json.dump(results, fout, indent=2, ensure_ascii=False)
#
# print(f"已将 FaissIVFPQ 的结果保存到：{outfile}")
#
# plt.figure(figsize=(6, 4))
# json_paths = glob.glob(os.path.join(output_dir, "*.json"))
# for path in json_paths:
#     with open(path, "r") as f:
#         data = json.load(f)
#
#     alg_label = os.path.splitext(os.path.basename(path))[0]
#     recalls = data["recall@10"]
#     qpss    = data["qps"]
#     plt.plot(recalls, qpss, marker="o", label=alg_label)
#
# plt.xlabel("Recall@10")
# plt.ylabel("QPS")
# plt.title("Different algo QPS vs Recall@10 Comparison on T2I")
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.savefig(os.path.join(output_dir, "all_algorithms_qps_recall_T2I.png"), dpi=150)
# print(f"图已保存")