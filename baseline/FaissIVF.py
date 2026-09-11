import os
import time
import json

#import h5py
import numpy as np
import faiss
import glob
import matplotlib.pyplot as plt
# --------------------------------------------------
# 1. 加载并预处理数据
# --------------------------------------------------
# text_emb_path       = "../LAION/text_emb_0.npy"
# img_emb_path        = "../LAION/img_emb_0.npy"
# ground_truth_path   = "../LAION/knn_ground_truth0.npy"
#
# # 只取前 1e6 个图像嵌入，归一化后作为索引库
# dataset = np.load(img_emb_path)[:1_000_000].astype('float32')
# dataset = dataset / np.linalg.norm(dataset, axis=1, keepdims=True)
#
# # 只取前 1e4 个文本嵌入，归一化后作为查询向量
# queries = np.load(text_emb_path)[:1000].astype('float32')
# queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
#
# # 取前 1e4 条 ground truth，前 10 个为真实 top-10
# true_neighbors = np.load(ground_truth_path)[:1000, :100].astype('int64')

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
base_path = "../Text2Image/base.1M.fbin"
query_path = "../Text2Image/query.public.100K.fbin"
output_path = "../Text2Image/my_groundtruth.ibin"
dataset = np.array(read_fbin(base_path))
dataset = dataset / np.linalg.norm(dataset, axis=1, keepdims=True)
queries = np.array(read_fbin(query_path))
queries = queries[:1000]
true_neighbors = np.array(read_ibin(output_path)[:1000,:10])
print("Dataset shape:", dataset.shape)
print("Queries shape:", queries.shape)
print("True neighbors shape:", true_neighbors.shape)

## webvid
# base_path = "../webvid/base.2.5M.fbin"
# query_path = "../webvid/query.10k.fbin"
# groundtruth_path = "../webvid/gt.10k.ibin"
# # 读取数据集
# dataset = read_fbin(base_path)[:2500000]
# queries = read_fbin(query_path)[:1000]
# true_neighbors = read_ibin(groundtruth_path)[:1000,:10]
# print(f"dataset.shape: {dataset.shape}")
# print(f"queries.shape: {queries.shape}")
# print(f"true_neighbors.shape: {true_neighbors.shape}")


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

# dataset = read_fvecs('../SIFT/sift_base.fvecs')
# queries = read_fvecs('../SIFT/sift_query.fvecs')[:1000]
# true_neighbors = read_ivecs('../SIFT/sift_groundtruth.ivecs')[:1000,:100]
# print(f"dataset.shape: {dataset.shape}")  # （1000000，128）
# print(f"queries.shape: {queries.shape}")  # （10000，128）
# print(f"true_neighbors.shape: {true_neighbors.shape}")  # 100000,100)

"""gist"""
# dataset = read_fvecs('../gist/gist_base.fvecs')
# queries = read_fvecs('../gist/gist_query.fvecs')[:1000]
# true_neighbors = read_ivecs('../gist/gist_groundtruth.ivecs')[:1000,:100]
# print(f"dataset.shape: {dataset.shape}")  # （1000000，960）
# print(f"queries.shape: {queries.shape}")  # （1000，960）
# print(f"true_neighbors.shape: {true_neighbors.shape}")  # 1000,100)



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

# --------------------------------------------------
# 2. 定义 Recall 计算函数
# --------------------------------------------------
def calc_recall(found_indices, ground_truth):
    found_indices = np.asarray(found_indices)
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
        n += np.intersect1d(found_indices[i, :k], ground_truth[i, :k]).size
    recall = n / found_indices.size
    return recall

# --------------------------------------------------
# 3. 准备 Faiss GPU 索引
# --------------------------------------------------
d     = dataset.shape[1]  # 向量维度
nlist = 2000             # 聚类中心数
k     = 10               # top-k

# 3.1 初始化 GPU 资源
res = faiss.StandardGpuResources()

# 3.2 配置 IVF Flat 并启用 cuVS
config = faiss.GpuIndexIVFFlatConfig()
config.useFloat16 = False    # 可选：半精度加速
config.usePreassigned = False

config.use_cuvs = False       # 不启用 RAPIDS cuVS 加速,QPS会非常低

# 3.3 构建 GPU 上的 IVF Flat 索引，使用 Inner Product 度量
gpu_index = faiss.GpuIndexIVFFlat(
    res,
    d,
    nlist,
    faiss.METRIC_INNER_PRODUCT,
    config
)


t0 = time.perf_counter()
gpu_index.train(dataset)  # 训练聚类中心
gpu_index.add(dataset)    # 添加向量数据
t1 = time.perf_counter()

build_time = t1 - t0
print(f"索引构建完成，nlist={nlist}，build_time = {build_time:.3f}s")
# --------------------------------------------------
# 4. 遍历 nprobe，测试 QPS 与 Recall
# --------------------------------------------------
bench_probes = [18, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 1024]  # 你可以根据需要调整范围
# bench_probes = [80, 96, 128, 144, 160, 200, 256, 280, 320, 384, 420, 448, 512, 640, 768, 850, 1024]# 28, 32,


num_queries  = queries.shape[0]

results = {
    "nprobe":      [],
    "recall@10":   [],
    "qps":         []
}

for nprobe in bench_probes:
    gpu_index.nprobe = nprobe
    # print(f"\n>> 测试 nprobe = {nprobe}")

    # # 同步一次，确保设备就绪
    # res.syncAllDevices()

    # 计时并批量查询
    t0 = time.perf_counter()
    D, I = gpu_index.search(queries, k)
    t1 = time.perf_counter()

    total_time_s = t1 - t0
    qps = num_queries / total_time_s

    recall = calc_recall(I, true_neighbors)

    print(f"n_probe={nprobe:4d} | Time={total_time_s:.4f}s | QPS={qps:.2f} | Recall@10={recall:.4f}")

    results["nprobe"].append(nprobe)
    results["qps"].append(qps)
    results["recall@10"].append(recall)

#output_dir = "../224/QPS_recall10_webvid_batch1000_log"
output_dir = "../V100/QPS_recall_T2I_recall10_batch1000_log"
os.makedirs(output_dir, exist_ok=True)
alg_name = "FaissIVFFlat"
outfile = os.path.join(output_dir, f"{alg_name}.json")
with open(outfile, "w") as fout:
    json.dump(results, fout, indent=2, ensure_ascii=False)

print(f"已将 FaissIVFFlat 的结果保存到：{outfile}")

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
