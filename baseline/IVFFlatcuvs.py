import os
import tempfile
import cupy as cp
import numpy as np
import rmm
from cuvs.neighbors import ivf_flat
import h5py
import time
from rmm.allocators.cupy import rmm_cupy_allocator
from cuvs.common import Resources
import glob
import matplotlib.pyplot as plt
import json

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
WORK_FOLDER = os.path.join(tempfile.gettempdir(), 'cuvs_ivf_flat')

if not os.path.exists(WORK_FOLDER):
    os.makedirs(WORK_FOLDER)
print("The index and data will be saved in", WORK_FOLDER)

pool = rmm.mr.PoolMemoryResource(
    rmm.mr.CudaMemoryResource(),
    initial_pool_size=6*(2**30)
)
rmm.mr.set_current_device_resource(pool)
cp.cuda.set_allocator(rmm_cupy_allocator)




"""T2I"""
# base_path = "../Text2Image/base.1M.fbin"
# query_path = "../Text2Image/query.public.100K.fbin"
# output_path = "../Text2Image/my_groundtruth.ibin"
# # dataset = cp.array(read_fbin(base_path))
# print("正在加载数据集到 GPU...")
# with open(base_path, "rb") as f:
#     nvecs, dim = np.fromfile(f, count=2, dtype=np.int32)
#     nvecs_to_load = min(nvecs, 1000000)
#
#     # 1. 在 GPU 上预先分配好全部内存
#     dataset = cp.empty((nvecs_to_load, dim), dtype=cp.float32)
#
#     # 2. 定义一个合理的块大小，例如 500k 向量
#     chunk_size_rows = 200000
#
#     # 3. 分块读取并复制到 GPU
#     for i in range(0, nvecs_to_load, chunk_size_rows):
#         start_row = i
#         num_rows = min(chunk_size_rows, nvecs_to_load - start_row)
#
#         # 从文件读取一个块到 CPU (NumPy)
#         chunk_np = np.fromfile(f, count=num_rows * dim, dtype=np.float32)
#         chunk_np = chunk_np.reshape(num_rows, dim)
#
#         # 将 CPU 块复制到 GPU 数组的正确位置
#         dataset[start_row: start_row + num_rows] = cp.asarray(chunk_np)
#         print(f"  已加载 {start_row + num_rows} / {nvecs_to_load} 条向量...")
#
# print("数据集加载完成。")
# queries = cp.array(read_fbin(query_path))
# queries = queries[:10000]
# true_neighbors = cp.array(read_ibin(output_path)[:10000,:10])
# 提取数据集
"""LAION"""
# text_emb_path= "../LAION/text_emb_0.npy"  # 你的文本嵌入文件
# img_emb_path= "../LAION/img_emb_0.npy"  # 你的图像嵌入文件
# ground_truth_path= "../LAION/knn_ground_truth0.npy"
#
# #dataset = cp.array(np.load(img_emb_path)[:1000000].astype(np.float32))    # 形状: [num_dataset, dim]
# print("正在加载 LAION 数据集 (.npy) 到 GPU...")

# cpu_dataset = np.load(img_emb_path, mmap_mode='r')[:1000000].astype('float32')
# nvecs_to_load, dim = cpu_dataset.shape
#
# # 2. 在 GPU 上预分配内存
# dataset = cp.empty((nvecs_to_load, dim), dtype=cp.float32)
#
# # 3. 定义分块大小并逐块传输到 GPU
# chunk_size_rows = 200000  # 可以根据 CPU 内存调整
# for i in range(0, nvecs_to_load, chunk_size_rows):
#     start_row = i
#     num_rows = min(chunk_size_rows, nvecs_to_load - start_row)
#
#     # --- 修改这里 ---
#     # 从 CPU 数组中取出一个块，并使用 .copy() 创建一个常规内存中的副本
#     chunk_np = cpu_dataset[start_row: start_row + num_rows].copy()
#     # --- 修改结束 ---
#
#     # 将常规的 NumPy 块复制到 GPU
#     dataset[start_row: start_row + num_rows] = cp.asarray(chunk_np)
#     print(f"  已传输 {start_row + num_rows} / {nvecs_to_load} 条向量到 GPU...")
#
# # 释放 CPU 内存
# del cpu_dataset
#
# print("数据集加载完成。")
# queries = cp.array(np.load(text_emb_path)[:1000].astype(np.float32))  # 形状: [num_queries, dim]
# true_neighbors = cp.array(np.load(ground_truth_path))[:1000,:100]


# base_path = "../webvid/base.2.5M.fbin"
# query_path = "../webvid/query.10k.fbin"
# output_path = "../webvid/gt.10k.ibin"
# # dataset = cp.array(read_fbin(base_path))[:2500000]
# print("正在加载数据集到 GPU...")
# with open(base_path, "rb") as f:
#     nvecs, dim = np.fromfile(f, count=2, dtype=np.int32)
#     nvecs_to_load = min(nvecs, 2500000)
#
#     # 1. 在 GPU 上预先分配好全部内存
#     dataset = cp.empty((nvecs_to_load, dim), dtype=cp.float32)
#
#     # 2. 定义一个合理的块大小，例如 500k 向量
#     chunk_size_rows = 500000
#
#     # 3. 分块读取并复制到 GPU
#     for i in range(0, nvecs_to_load, chunk_size_rows):
#         start_row = i
#         num_rows = min(chunk_size_rows, nvecs_to_load - start_row)
#
#         # 从文件读取一个块到 CPU (NumPy)
#         chunk_np = np.fromfile(f, count=num_rows * dim, dtype=np.float32)
#         chunk_np = chunk_np.reshape(num_rows, dim)
#
#         # 将 CPU 块复制到 GPU 数组的正确位置
#         dataset[start_row: start_row + num_rows] = cp.asarray(chunk_np)
#         print(f"  已加载 {start_row + num_rows} / {nvecs_to_load} 条向量...")
#
# print("数据集加载完成。")
# --- 修改结束 ---
# queries = cp.array(read_fbin(query_path))
# queries = queries[:1000]
# true_neighbors = cp.array(read_ibin(output_path)[:1000,:100])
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
queries = cp.array(read_fvecs('../SIFT/sift_query.fvecs')[:1000])
true_neighbors = cp.array(read_ivecs('../SIFT/sift_groundtruth.ivecs')[:1000,:10])
"""gist"""
# dataset = cp.array(read_fvecs('../gist/gist_base.fvecs'))
# queries = cp.array(read_fvecs('../gist/gist_query.fvecs')[:1000])
# true_neighbors = cp.array(read_ivecs('../gist/gist_groundtruth.ivecs')[:1000,:100])


"""glove"""
# download_path = "../glove-100-angular.hdf5"
# # Open the downloaded file with h5py
# glove_h5py = h5py.File(download_path, "r")
# dataset = cp.array(glove_h5py['train'])
# queries = cp.array(glove_h5py['test'][:100])
# true_neighbors = cp.array(glove_h5py['neighbors'][:100,:100])


dataset = dataset / cp.linalg.norm(dataset, axis=1, keepdims=True)

metric = "inner_product"
# 打印数据形状以验证
print("Dataset shape:", dataset.shape)
print("Queries shape:", queries.shape)
print("True neighbors shape:", true_neighbors.shape)

"""Build the index"""
resources = Resources()

## Build the index
# This function takes a row-major either numpy or cupy (GPU) array.
# Generally, it's a bit faster with GPU inputs, but the CPU version may come in handy
# if the whole dataset cannot fit into GPU memory.
start = time.time()
build_params = ivf_flat.IndexParams(
    n_lists=2000,
    metric="inner_product",
    kmeans_trainset_fraction=1,
    kmeans_n_iters=300,
    add_data_on_build=True
)

index = ivf_flat.build(build_params, dataset, resources=resources)
resources.sync()
end = time.time()
print(f"Index time:{end - start}s")

# index_filepath = os.path.join(WORK_FOLDER, "ivf_pq.bin")
# ivf_pq.save(index_filepath, index)
# # loaded_index = ivf_pq.load(index_filepath)
# resources.sync()

"""search"""


k = 10
#output_dir = "../104/QPS_recall100_glove_batch100_log"
#output_dir = "../224/QPS_recall100_LAION_batch1000_log"
#output_dir = "../V100/QPS_recall_T2I_recall10_batch10000_log"
output_dir = "../V100/QPS_recall_SIFT_recall10_batch1000_log"
#output_dir = "../1118/QPS_recall100_webvid_batch1000_log"
os.makedirs(output_dir, exist_ok=True)


bench_probes = [15, 18, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448]  # 你可以根据需要调整范围
#bench_probes = [70,75,80, 96, 128, 144, 160, 200, 256, 280, 320, 384, 420, 448, 512,600,700,800,900,1024]  # 你可以根据需要调整范围

#bench_probes = [20,25,28, 32, 40, 48, 56, 64, 80, 96, 128, 160, 200, 256, 320, 384, 512, 640, 768] #, 1024


num_queries  = queries.shape[0]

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
    sp = ivf_flat.SearchParams(n_probes=n_probes)

    # 测总时延
    t0 = time.perf_counter()
    # 假设 search 返回 (distances, indices)，我们只关心 indices
    neighbors = ivf_flat.search(sp, index, queries, k, resources=resources)[1]

    resources.sync()  # 确保 GPU 上的操作都完成
    t1 = time.perf_counter()

    total_time_s = t1 - t0
    qps = num_queries / total_time_s

    recall = calc_recall(neighbors, true_neighbors)  # 返回整体平均 recall@10

    print(f"n_probes={n_probes:4d} | Time={total_time_s:.4f}s | QPS={qps:.2f} | Recall@10={recall:.4f}")

    results["n_probes"].append(n_probes)
    results["qps"].append(qps)
    results["recall@10"].append(recall)

alg_name = "IVFflatcuvs"
outfile = os.path.join(output_dir, f"{alg_name}.json")
with open(outfile, "w") as fout:
    json.dump(results, fout, indent=2, ensure_ascii=False)

print(f"已将 IVF 的结果保存到：{outfile}")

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
# # 性能评估循环
# for i, n_probes in enumerate(bench_probes):
#     # 设置搜索参数
#     sp = ivf_flat.SearchParams(n_probes=n_probes)
#
#     # 记录查询时间
#     start_time = time.perf_counter()  # 高精度计时器
#     neighbors = ivf_flat.search(sp, index, queries, k, resources=resources)[1]  # 执行搜索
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
