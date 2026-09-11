import gc

import numpy as np
# import h5py
import os
import requests
import json
import time
import glob
import matplotlib.pyplot as plt
import scann
import multiprocessing

"""google的图显示QPS at 90%recall是40000，目前10000个点 recall > 0.95, QPS约为5000(感觉测的有点慢了）"""


def compute_recall(neighbors, true_neighbors):
    if neighbors.ndim == 1:
        neighbors = np.expand_dims(neighbors, axis=0)
    if true_neighbors.ndim == 1:
        true_neighbors = np.expand_dims(true_neighbors, axis=0)
    total = 0
    for gt_row, row in zip(true_neighbors, neighbors):
        total += np.intersect1d(gt_row, row).shape[0]
    return total / true_neighbors.size


def read_fbin(filename, start_idx=0, chunk_size=None):
    """ Read *.fbin file that contains float32 vectors """
    with open(filename, "rb") as f:
        nvecs, dim = np.fromfile(f, count=2, dtype=np.int32)
        nvecs = (nvecs - start_idx) if chunk_size is None else min(chunk_size, nvecs - start_idx)
        arr = np.fromfile(f, count=nvecs * dim, dtype=np.float32,
                          offset=start_idx * 4 * dim)
    return arr.reshape(nvecs, dim)


def read_ibin(filename, start_idx=0, chunk_size=None):
    """ Read *.ibin file that contains int32 vectors """
    with open(filename, "rb") as f:
        nvecs, dim = np.fromfile(f, count=2, dtype=np.int32)
        nvecs = (nvecs - start_idx) if chunk_size is None else min(chunk_size, nvecs - start_idx)
        arr = np.fromfile(f, count=nvecs * dim, dtype=np.int32,
                          offset=start_idx * 4 * dim)
    return arr.reshape(nvecs, dim)


# T2I
# base_path = "../Text2Image/base.1M.fbin"
# query_path = "../Text2Image/query.public.100K.fbin"
# groundtruth_path = "../Text2Image/my_groundtruth.ibin"  #这个是1M的
# #
# # ## webvid
# # # base_path = "../webvid/base.2.5M.fbin"
# # # query_path = "../webvid/query.10k.fbin"
# # # groundtruth_path = "../webvid/gt.10k.ibin"
# # # 读取数据集
# dataset = read_fbin(base_path)[:1000000]
# queries = read_fbin(query_path)[:1000]
# true_neighbors = read_ibin(groundtruth_path)[:1000,:10]
# print(f"dataset.shape: {dataset.shape}")
# print(f"queries.shape: {queries.shape}")
# print(f"true_neighbors.shape: {true_neighbors.shape}")

"""LAION"""
# text_emb_path = "../LAION/text_emb_0.npy"  # 你的文本嵌入文件
# img_emb_path = "../LAION/img_emb_0.npy"  # 你的图像嵌入文件
# ground_truth_path = "../LAION/knn_ground_truth0.npy"
# # output_path="LAION/knn_ground_truth0.npy"
# dataset = np.load(img_emb_path)[:1000000].astype(np.float32)  # 形状: [num_dataset, dim]
# queries = np.load(text_emb_path)[:1000].astype(np.float32)  # 形状: [num_queries, dim]
# true_neighbors = np.load(ground_truth_path)[:1000,:100]
# print(f"dataset.shape: {dataset.shape}")  # （1000000，512）
# print(f"queries.shape: {queries.shape}")  # （10000，512）
# print(f"true_neighbors.shape: {true_neighbors.shape}")  # 100000,100)

"""glove"""
# download_path = "../glove-100-angular.hdf5"
# # Open the downloaded file with h5py
# glove_h5py = h5py.File(download_path, "r")
#
# dataset = glove_h5py['train']
# queries = glove_h5py['test'][:1000]
# true_neighbors = glove_h5py['neighbors'][:1000,:100]
# print(f"dataset.shape: {dataset.shape}")  # (1183514, 100)
# print(f"queries.shape: {queries.shape}")  # （10000，100）
# print(f"true_neighbors.shape: {true_neighbors.shape}")  # 100000,100)


"""sift"""

def read_fvecs(fp):
    a = np.fromfile(fp, dtype='int32')
    d = a[0]
    return a.reshape(-1, d + 1)[:, 1:].copy().view('float32')


def read_ivecs(fp):
    # 从文件中读取整数数组，数据类型为int32
    a = np.fromfile(fp, dtype='int32')

    # 获取向量的维度（d）
    d = a[0]

    # 通过重塑和切片操作，将数据转换成整数向量的形式
    return a.reshape(-1, d + 1)[:, 1:].copy().view('int32')

dataset = read_fvecs('../SIFT/sift_base.fvecs')
queries = read_fvecs('../SIFT/sift_query.fvecs')[:1000]
true_neighbors = read_ivecs('../SIFT/sift_groundtruth.ivecs')[:1000,:10]
print(f"dataset.shape: {dataset.shape}")  # （1000000，128）
print(f"queries.shape: {queries.shape}")  # （10000，128）
print(f"true_neighbors.shape: {true_neighbors.shape}")  # 100000,100)

#num_cpus = multiprocessing.cpu_count() // 2  # 52
# 归一化数据集
normalized_dataset = dataset / np.linalg.norm(dataset, axis=1, keepdims=True)
# num_leaves_to_search_list = [60, 70, 80, 90, 100, 125, 150, 175, 200, 250, 300, 400, 500, 600,700] #glove
# num_leaves_to_search_list = [25, 28, 30, 32, 35, 45, 50, 60, 70, 80, 90, 100, 150, 200, 250, 300, 400, 500] #T2I
num_leaves_to_search_list = [15, 18, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512]
#num_leaves_to_search_list = [90, 100, 120, 150, 200, 250, 300, 400, 500,600,700,800,900,1024,1300,1600]
# 20, 22, 25,
num_leaves         = 2000
training_sample_size = 1_000_000
ah_quant_threshold = 0.2
#reorder_num          = 500 #T2I
reorder_num          = 500
# 结果将保存到这个相对路径文件夹下
#output_dir = "../V100/QPS_recall_T2I_recall10_batch1000_log"
output_dir = "../V100/QPS_recall_SIFT_recall10_batch1000_log"
# output_dir = "../5090/QPS_recall_T2I_recall10_batch10000_log"

os.makedirs(output_dir, exist_ok=True)

results = {
    "num_leaves_to_search": [],
    "recall@10":           [],
    "qps":                  []
}

initial_leaves_to_search = num_leaves_to_search_list[0]
t0 = time.time()
searcher = (
    scann.scann_ops_pybind.builder(normalized_dataset, 10, "dot_product")
    .tree(num_leaves=num_leaves,
          num_leaves_to_search=initial_leaves_to_search,
          training_sample_size=training_sample_size)
    .score_ah(2, anisotropic_quantization_threshold=ah_quant_threshold)
    .reorder(reorder_num)
    .build()
)
t1 = time.time()
index_time = t1 - t0
print(f"num_leaves_to_search={initial_leaves_to_search:4d} | Index 构建时间: {index_time:.2f} 秒")

# 1. 增加测量重复次数，使用更稳定的统计方法
repeat_times = 5  # 每个参数测试5次
#batch_size = queries.shape[0] // num_cpus
for leaves_to_search in num_leaves_to_search_list:
    out_path = os.path.join(output_dir, "ScaNN_CPU_parallel.json")
    # 如果已有结果，先读取
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            results = json.load(f)
    qps_values = []
    recall_values = []

    # 预热查询（稳定缓存状态）
    _ = searcher.search_batched_parallel(
        queries[:10],  # 使用少量查询预热
        final_num_neighbors=10,
        leaves_to_search=leaves_to_search,
        # batch_size=32  # 固定批次大小
    )

    # 多次重复测量
    for _ in range(repeat_times):
        # 清理内存和缓存
        gc.collect()
        # if torch.cuda.is_available():  # 如果在GPU环境
        #     torch.cuda.empty_cache()

        start = time.time()
        neighbors, distances = searcher.search_batched_parallel(
            queries,
            final_num_neighbors=10,
            leaves_to_search=leaves_to_search,
            # batch_size=batch_size  # 不使用固定批次大小而非动态计算
            # threads=min(16, num_cpus)  # 可选：限制线程数
        )
        end = time.time()

        total_time = end - start
        recall = compute_recall(neighbors, true_neighbors[:, :10])
        qps = queries.shape[0] / total_time

        qps_values.append(qps)
        recall_values.append(recall)

    # 使用中位数而非平均值（更能抵抗异常值影响）
    median_qps = np.median(qps_values)
    median_recall = np.median(recall_values)

    print(f"leaves_to_search={leaves_to_search:4d} | Recall@10={median_recall:.4f} | QPS={median_qps:.2f}")

    results["num_leaves_to_search"].append(leaves_to_search)
    results["recall@10"].append(median_recall)
    results["qps"].append(median_qps)

    # 每次迭代后保存结果
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\n已将并行查询结果保存到：{out_path}\n")



# 单点查询
# for leaves_to_search in num_leaves_to_search_list:
#     # （1）构建新的 ScaNN CPU 索引
#     t0 = time.time()
#     searcher = (
#         scann.scann_ops_pybind.builder(normalized_dataset, 10, "dot_product")
#         .tree(num_leaves=num_leaves,
#               num_leaves_to_search=leaves_to_search,
#               training_sample_size=training_sample_size)
#         .score_ah(2, anisotropic_quantization_threshold=ah_quant_threshold)
#         .reorder(reorder_num)
#         .build()
#     )
#     t1 = time.time()
#     index_time = t1 - t0
#     print(f"num_leaves_to_search={leaves_to_search:4d} | Index 构建时间: {index_time:.2f} 秒")
#
#     # （2）对所有查询点逐一计时并计算 recall
#     num_queries = len(queries)
#     query_times = np.zeros(num_queries, dtype=float)
#     recalls_per_query = np.zeros(num_queries, dtype=float)
#
#     for i in range(num_queries):
#         q_vec = queries[i]
#         # 单点查询并计时
#         t_start = time.time()
#         neighbors, distances = searcher.search(q_vec, final_num_neighbors=10)
#
#         t_end = time.time()
#
#         query_times[i] = (t_end - t_start) * 1000.0  # 毫秒为单位
#         # 计算 recall@10；假设 compute_recall 输入是两个 numpy 数组：
#         #   neighbors: 形状 (topk,)；true_neighbors[i]: 形状 (topk,)
#         recalls_per_query[i] = compute_recall(
#             np.array(neighbors, dtype=int),
#             np.array(true_neighbors[i], dtype=int)
#         )
#
#     # 去掉“第一个”查询点（如果你认为它不具备代表性，或想像之前那样去除启动开销）
#     # 下面我们假定要去掉索引 0 的那一次查询
#     valid_times = query_times[1:]
#     valid_recalls = recalls_per_query[1:]
#
#     avg_query_time_ms = query_times.mean()
#     avg_recall       = recalls_per_query.mean()
#     qps_value        = 1000.0 / avg_query_time_ms
#
#     print(f"leaves_to_search={leaves_to_search:3d} | Recall@10={avg_recall:.4f} | QPS={qps_value:.2f}")
#
#     results["num_leaves_to_search"].append(leaves_to_search)
#     results["recall@10"].append(avg_recall)
#     results["qps"].append(qps_value)
#
#
# alg_name = "ScaNN_CPU"
# outfile = os.path.join(output_dir, f"{alg_name}.json")
# with open(outfile, "w") as fout:
#     json.dump(results, fout, indent=2, ensure_ascii=False)
#
# print(f"\n已将结果保存到：{outfile}\n")
#

# start = time.time()
# searcher = scann.scann_ops_pybind.builder(normalized_dataset, 10, "dot_product") \
#     .tree(num_leaves=2000, num_leaves_to_search=300, training_sample_size=1000000) \
#     .score_ah(2, anisotropic_quantization_threshold=0.2) \
#     .reorder(150) \
#     .build()
#
# end = time.time()
# print("IndexTime:", end - start)
# #
# #
# total_time = 0  # 用于累积查询时间
# num_queries = len(queries)  # 查询点的总数
# all_neighbors = []  # 存储每次查询的邻居
# all_distances = []  # 存储每次查询的距离
# query_times = []  # 存储每个查询点的查询时间
# recalls = []  # 存储每个查询点的 recall
# # 单点查询
# # for query in queries:
# for i in range(num_queries):
#     start = time.time()
#     neighbors, distances = searcher.search(queries[i], final_num_neighbors=10)
#     end = time.time()
#
#     query_time = (end - start) * 1000  # 转换为毫秒
#     # query_time = (end - start)
#     query_times.append(query_time)  # 保存当前查询点的查询时间
#     total_time += (end - start)
#     all_neighbors.append(neighbors)
#     all_distances.append(distances)
#     recall = compute_recall(np.array(neighbors), true_neighbors[i])
#     recalls.append(recall)
#
# # 计算平均查询时间
# print(f"Average Query Time: {np.mean(query_times):.3f} ms")
# print(f"query_times (ms): {query_times[:100]}")
#
# # 最终 recall 的均值
# average_recall = np.mean(recalls)
#
# print(f"Average Recall: {average_recall:.4f}")


# start = time.time()
# neighbors, distances = searcher.search(queries[0], final_num_neighbors=5)
# end = time.time()
#
# print(neighbors)
# print(distances)
# print("Latency (ms):", 1000*(end - start))
# searcher.rebalance(config)
# 获取所有数据点的叶节点分配
# leaf_ids = searcher.leaf_ids(normalized_dataset)
#
# # 统计每个叶节点的数据点数量
# unique_leaves, counts = np.unique(leaf_ids, return_counts=True)
#
# # 打印结果
# for leaf_id, count in zip(unique_leaves, counts):
#     print(f"Leaf {leaf_id}: {count} points")

# use scann.scann_ops.build() to instead create a TensorFlow-compatible searcher
# start = time.time()
# searcher = scann.scann_ops_pybind.builder(normalized_dataset, 10, "dot_product").tree(
#     num_leaves=2000, num_leaves_to_search=200, training_sample_size=1000000).score_ah(
#     2, anisotropic_quantization_threshold=0.2).reorder(100).build()
# end = time.time()
# print("IndexTime:", end - start)
# # num_leaves=2000, num_leaves_to_search=200 training_sample_size=250000
# start = time.time()
# neighbors, distances = searcher.search_batched(queries, final_num_neighbors=100)
# end = time.time()
# print("Time1:", end - start)
# # # #
# recall = compute_recall(neighbors, glove_h5py['neighbors'][:, :])
# print("Recall1:", recall)
# #
# t0 = time.time()
# leaves_to_search = 100
# searcher = (
#     scann.scann_ops_pybind.builder(normalized_dataset, 10, "dot_product")
#     .tree(num_leaves=num_leaves,
#           num_leaves_to_search=leaves_to_search,
#           training_sample_size=training_sample_size)
#     .score_ah(2, anisotropic_quantization_threshold=ah_quant_threshold)
#     .reorder(reorder_num)
#     .build()
# )
# t1 = time.time()
# index_time = t1 - t0
# print(f"num_leaves_to_search={leaves_to_search:4d} | Index 构建时间: {index_time:.2f} 秒")
#
# start = time.time()
# neighbors, distances = searcher.search_batched(queries, final_num_neighbors=100)
# end = time.time()
# print("Time1:", end - start)
# #
# recall = compute_recall(neighbors, true_neighbors[:, :10])
# print("Recall1:", recall)
# #
# start = time.time()
# neighbors, distances = searcher.search_batched(queries, final_num_neighbors=10)
# end = time.time()
# print("Time2:", end - start)
#
# recall2 = compute_recall(neighbors, true_neighbors[:, :10])
# print("Recall2:", recall2)
#
# start = time.time()
# neighbors, distances = searcher.search_batched_parallel(
#     queries,
#     final_num_neighbors=10,
#     batch_size=queries.shape[0] // num_cpus
# )
# end = time.time()
# print("Time3:", end - start)
# recall3 = compute_recall(neighbors, true_neighbors[:, :10])
# print("Recall3:", recall3)
# start = time.time()
# neighbors, distances = searcher.search(queries[0], final_num_neighbors=10)
# end = time.time()
# recall3 = compute_recall(neighbors, glove_h5py['neighbors'][0,:10])
# print("Latency (ms):", 1000*(end - start))
# print("Recall:", recall3)



