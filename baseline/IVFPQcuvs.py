import os
import tempfile
import cupy as cp
import numpy as np
import matplotlib.pyplot as plt
import rmm
import urllib.request
import h5py
import json
import time
from rmm.allocators.cupy import rmm_cupy_allocator
from cuvs.common import Resources
from cuvs.neighbors import ivf_pq, refine
import glob
import matplotlib.pyplot as plt


# A clumsy helper for inspecting properties of an object
def show_properties(obj):
    return {
        attr: getattr(obj, attr)
        for attr in dir(obj)
        if type(getattr(type(obj), attr)).__name__ == 'getset_descriptor'
    }
def calc_recall(found_indices, ground_truth):
    found_indices = cp.asarray(found_indices)
    bs, k = found_indices.shape
    if bs != ground_truth.shape[0]:
        raise RuntimeError(
            "Batch sizes do not match {} vs {}".format(
                bs, ground_truth.shape[0]
            )
        )
    if k > ground_truth.shape[1]:
        raise RuntimeError(
            "Not enough indices in the ground truth ({} > {})".format(
                k, ground_truth.shape[1]
            )
        )
    n = 0
    # Go over the batch
    for i in range(bs):
        # Note, ivf-pq does not guarantee the ordered input, hence the use of intersect1d
        n += cp.intersect1d(found_indices[i, :k], ground_truth[i, :k]).size
    recall = n / found_indices.size
    return recall

# We'll need to load store some data in this tutorial
WORK_FOLDER = os.path.join(tempfile.gettempdir(), 'cuvs_ivf_pq')

if not os.path.exists(WORK_FOLDER):
   os.makedirs(WORK_FOLDER)
print("The index and data will be saved in", WORK_FOLDER)

pool = rmm.mr.PoolMemoryResource(
    rmm.mr.CudaMemoryResource(),
    initial_pool_size=2 ** 30
)
rmm.mr.set_current_device_resource(pool)
cp.cuda.set_allocator(rmm_cupy_allocator)
metric = "inner_product"
# # 加载数据集
# download_path = "glove-100-angular.hdf5"
# glove_h5py = h5py.File(download_path, "r")
#
# # 提取数据集
# dataset = cp.array(glove_h5py['train'])  # 转换为 cupy 数组
# dataset = dataset / cp.linalg.norm(dataset, axis=1, keepdims=True)
#
# queries = cp.array(glove_h5py['test'])  # 转换为 cupy 数组
# true_neighbors = cp.array(glove_h5py['neighbors'])  # 转换为 cupy 数组

# 打印数据形状以验证
# print("Dataset shape:", dataset.shape)
# print("Queries shape:", queries.shape)
# print("True neighbors shape:", true_neighbors.shape)

# text_emb_path= "../LAION/text_emb_0.npy"
# img_emb_path= "../LAION/img_emb_0.npy"
# ground_truth_path= "../LAION/knn_ground_truth0.npy"
# dataset = cp.array(np.load(img_emb_path)[:1000000].astype(np.float32))
# dataset = dataset / cp.linalg.norm(dataset, axis=1, keepdims=True)
# queries = cp.array(np.load(text_emb_path)[:100].astype(np.float32))
# true_neighbors = cp.array(np.load(ground_truth_path))[:100,:10]
# print("Dataset shape:", dataset.shape)
# print("Queries shape:", queries.shape)
# print("True neighbors shape:", true_neighbors.shape)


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
"""Yandex T2I"""
# base_path = "../Text2Image/base.1M.fbin"
# query_path = "../Text2Image/query.public.100K.fbin"
# output_path = "../Text2Image/my_groundtruth.ibin"
# dataset = cp.array(read_fbin(base_path))
# dataset = dataset / cp.linalg.norm(dataset, axis=1, keepdims=True)
# queries = cp.array(read_fbin(query_path))
# queries = queries[:1000]
# true_neighbors = cp.array(read_ibin(output_path)[:1000,:10])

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

dataset = cp.array(read_fvecs('../SIFT/sift_base.fvecs'))
dataset = dataset / cp.linalg.norm(dataset, axis=1, keepdims=True)
queries = cp.array(read_fvecs('../SIFT/sift_query.fvecs')[:10000])
queries = queries / cp.linalg.norm(queries, axis=1, keepdims=True)
true_neighbors = cp.array(read_ivecs('../SIFT/sift_groundtruth.ivecs')[:10000,:10])


"""gist"""
# dataset = cp.array(read_fvecs('../gist/gist_base.fvecs'))
# queries = cp.array(read_fvecs('../gist/gist_query.fvecs')[:1000])
# true_neighbors = cp.array(read_ivecs('../gist/gist_groundtruth.ivecs')[:1000,:100])

print("Dataset shape:", dataset.shape)
print("Queries shape:", queries.shape)
print("True neighbors shape:", true_neighbors.shape)

"""Build the index"""
resources = Resources()

# pq_dim = 1
# while pq_dim * 2 < dataset.shape[1]:
#     pq_dim = pq_dim * 2
#pq_dim = 256 T2I
pq_dim = 128 #SIFT
# We'll use the ANN-benchmarks-provided metric and sensible defaults for the rest of parameters.
index_params = ivf_pq.IndexParams(n_lists=2000, metric=metric, pq_dim=pq_dim, pq_bits=8)

# show_properties(index_params)

## Build the index
# This function takes a row-major either numpy or cupy (GPU) array.
# Generally, it's a bit faster with GPU inputs, but the CPU version may come in handy
# if the whole dataset cannot fit into GPU memory.
start = time.time()
index = ivf_pq.build(index_params, dataset, resources=resources)
# This function is asynchronous so we need to explicitly synchronize the GPU before we can measure the execution time
resources.sync()
end = time.time()
print(f"Index time:{end-start}s")

# index_filepath = os.path.join(WORK_FOLDER, "ivf_pq.bin")
# ivf_pq.save(index_filepath, index)
# # loaded_index = ivf_pq.load(index_filepath)
# resources.sync()

"""search"""

k = 10
output_dir = "../V100/QPS_recall_SIFT_recall10_batch10000_log"
#output_dir = "../V100/QPS_recall_T2I_recall10_batch1000_log"
os.makedirs(output_dir, exist_ok=True)

bench_probes = [20,25,28, 32, 40, 48, 56, 64, 80, 96, 128, 160, 200, 256, 320, 384, 512, 640, 768, 1024]
num_queries = int(queries.shape[0])

# Tuned search config for throughput-oriented testing.
# SEARCH_LUT_DTYPE = np.uint8
# SEARCH_INTERNAL_DISTANCE_DTYPE = np.float32
# SEARCH_COARSE_DTYPE = np.float16
# SEARCH_MAX_INTERNAL_BATCH_SIZE = max(4096, num_queries)

results = {

    "n_probes": [],
    "recall@10": [],
    "qps": []
}

# ----------------------------------------------------------------
# 2. 循环测试不同 n_probes，并记录时间与 recall
# ----------------------------------------------------------------
for n_probes in bench_probes:
    # 设置搜索参数
    sp = ivf_pq.SearchParams(
        n_probes=n_probes,
        # lut_dtype=SEARCH_LUT_DTYPE,
        # internal_distance_dtype=SEARCH_INTERNAL_DISTANCE_DTYPE,
        # coarse_search_dtype=SEARCH_COARSE_DTYPE,
        # max_internal_batch_size=SEARCH_MAX_INTERNAL_BATCH_SIZE,
    )

    # 测总时延
    t0 = time.perf_counter()
    # 假设 search 返回 (distances, indices)，我们只关心 indices
    neighbors = ivf_pq.search(sp, index, queries, k, resources=resources)[1]

    resources.sync()  # 确保 GPU 上的操作都完成
    t1 = time.perf_counter()

    total_time_s = t1 - t0
    qps = num_queries / total_time_s

    recall = float(calc_recall(neighbors, true_neighbors))  # 返回整体平均 recall@10

    print(f"n_probes={n_probes:4d} | Time={total_time_s:.4f}s | QPS={qps:.2f} | Recall@10={recall:.4f}")

    results["n_probes"].append(n_probes)
    results["qps"].append(float(qps))
    results["recall@10"].append(recall)

alg_name = "IVFPQcuvs"
outfile = os.path.join(output_dir, f"{alg_name}.json")
with open(outfile, "w") as fout:
    json.dump(results, fout, indent=2, ensure_ascii=False)

print(f"已将 IVFPQcuvs 的结果保存到：{outfile}")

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


# bench_probes = np.exp2(np.arange(11)).astype(np.int32)  # n_probes 值：[1, 2, 4, ..., 1024]
# bench_times = np.zeros_like(bench_probes, dtype=np.float32)  # 用于存储查询时间
# bench_recall = np.zeros_like(bench_probes, dtype=np.float32)  # 用于存储召回率
#
# # 性能评估循环
# for i, n_probes in enumerate(bench_probes):
#     # 设置搜索参数
#     sp = ivf_pq.SearchParams(n_probes=n_probes)
#
#     # 记录查询时间
#     start_time = time.perf_counter()  # 高精度计时器
#     neighbors = ivf_pq.search(sp, index, queries, k, resources=resources)[1]  # 执行搜索
#     resources.sync()  # 同步 GPU 操作
#     end_time = time.perf_counter()  # 结束计时
#
#     # 计算查询时间（秒）
#     query_time = end_time - start_time
#     bench_times[i] = query_time
#
#     # 计算召回率
#     bench_recall[i] = calc_recall(neighbors, true_neighbors)
#     print(f"n_probes = {n_probes}: Query time = {query_time:.4f} seconds, Recall = {bench_recall[i]:.4f}")

# 输出最终结果

# search_params = ivf_pq.SearchParams()
# show_properties(search_params)
# """"""
# start_time = time.perf_counter()
# distances, neighbors = ivf_pq.search(search_params, index, queries, k, resources=resources)
# # Sync the GPU to make sure we've got the timing right
# resources.sync()
# end_time = time.perf_counter()
# elapsed_time = end_time - start_time
# print(f"Execution time: {elapsed_time:.4f} seconds")
#
# recall_first_try = calc_recall(neighbors, true_neighbors)
# print(f"Got recall = {recall_first_try} with the default parameters (k = {k}).")
#
# """with refinement"""
# start_time = time.perf_counter()
# candidates = ivf_pq.search(search_params, index, queries, k * 2, resources=resources)[1]
# distances, neighbors = refine(dataset, queries, candidates, k, resources=resources)
# resources.sync()
# end_time = time.perf_counter()
# elapsed_time = end_time - start_time
# print(f"refinement Execution time: {elapsed_time:.4f} seconds")
#
# recall_refine2x = calc_recall(neighbors, true_neighbors)
# print(f"Got recall = {recall_refine2x} with 2x refinement (k = {k}).")


cp._default_memory_pool.free_all_blocks()
rmm.mr.set_current_device_resource(None)

