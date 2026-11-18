// Build-only timing adapter. Links the existing local IVF-RaBitQ implementation.
#include <cuvs/neighbors/ivf_rabitq.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <rmm/cuda_stream_pool.hpp>
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using clock_type = std::chrono::steady_clock;
double elapsed(clock_type::time_point t) {
  return std::chrono::duration<double>(clock_type::now()-t).count();
}
void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
int main(int argc, char** argv) {
  try {
    if (argc != 5) throw std::runtime_error("Usage: binary base.fbin output.json nlist niter");
    std::ifstream input(argv[1], std::ios::binary);
    int32_t shape[2]; input.read(reinterpret_cast<char*>(shape), sizeof(shape));
    const int64_t n = shape[0], d = shape[1];
    if (!input || n < 100 || d < 1) throw std::runtime_error("Bad input header");
    std::vector<float> host(n*d);
    input.read(reinterpret_cast<char*>(host.data()), host.size()*sizeof(float));
    if (!input) throw std::runtime_error("Truncated data");
    raft::device_resources handle;
    raft::resource::set_cuda_stream_pool(handle, std::make_shared<rmm::cuda_stream_pool>(1));
    check(cudaFree(nullptr)); check(cudaDeviceSynchronize());
    cuvs::neighbors::ivf_rabitq::index_params p;
    p.n_lists = std::stoi(argv[3]); p.kmeans_n_iters = std::stoi(argv[4]);
    p.bits_per_dim = 8; p.max_train_points_per_cluster = 256; p.fast_quantize_flag = true;
    // Start with normalized host data; device allocation/upload are timed separately.
    auto total_start = clock_type::now();
    float* device;
    check(cudaMalloc(&device, host.size()*sizeof(float)));
    check(cudaMemcpy(device, host.data(), host.size()*sizeof(float), cudaMemcpyHostToDevice));
    check(cudaDeviceSynchronize());
    double upload_s = elapsed(total_start);
    auto build_start = clock_type::now();
    auto index = cuvs::neighbors::ivf_rabitq::build(handle, p,
        raft::make_device_matrix_view<const float, int64_t>(device, n, d));
    check(cudaDeviceSynchronize());
    double build_s = elapsed(build_start), total_s = elapsed(total_start);
    if (index.size() != n || index.dim() != d) throw std::runtime_error("Index cardinality/dimension mismatch");
    // Untimed validity check. No quality/performance claim from these base-row queries.
    constexpr int64_t nq = 16, k = 10;
    int64_t* ids; float* distances;
    check(cudaMalloc(&ids, nq*k*sizeof(int64_t)));
    check(cudaMalloc(&distances, nq*k*sizeof(float)));
    cuvs::neighbors::ivf_rabitq::search_params s;
    s.n_probes = std::min<uint32_t>(16, p.n_lists);
    s.mode = cuvs::neighbors::ivf_rabitq::search_mode::LUT16;
    cuvs::neighbors::ivf_rabitq::search(handle, s, index,
        raft::make_device_matrix_view<const float, int64_t>(device, nq, d),
        raft::make_device_matrix_view<int64_t, int64_t>(ids, nq, k),
        raft::make_device_matrix_view<float, int64_t>(distances, nq, k));
    check(cudaDeviceSynchronize());
    std::vector<int64_t> hi(nq*k); std::vector<float> hd(nq*k);
    check(cudaMemcpy(hi.data(), ids, hi.size()*sizeof(int64_t), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(hd.data(), distances, hd.size()*sizeof(float), cudaMemcpyDeviceToHost));
    for (int64_t i=0; i<nq*k; ++i) {
      if (hi[i]<0 || hi[i]>=n || !std::isfinite(hd[i])) throw std::runtime_error("Invalid search output");
      for(int64_t j=(i/k)*k; j<i; ++j)
        if(hi[i]==hi[j]) throw std::runtime_error("Duplicate result ID");
    }
    std::ofstream out(argv[2]);
    out << std::setprecision(17)
        << "{\"status\":\"complete\",\"native_build_s\":" << build_s
        << ",\"input_allocation_h2d_s\":" << upload_s
        << ",\"host_to_ready_s\":" << total_s
        << ",\"index_rows\":" << index.size() << ",\"dim\":" << index.dim()
        << ",\"validity_queries\":16,\"validity_passed\":true,\"input_location\":\"GPU\"}\n";
    check(cudaFree(ids)); check(cudaFree(distances)); check(cudaFree(device));
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
