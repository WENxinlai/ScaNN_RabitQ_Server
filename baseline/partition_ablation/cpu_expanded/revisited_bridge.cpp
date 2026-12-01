// Buffer adapter only. Clustering algorithm is included unchanged from pinned upstream.
#include <bits/stdc++.h>
using std::vector;
using std::string;
using std::sort;
#include "lib_api.hpp"

extern "C" int revisited(const float* input, int n, int d, int k, int seed,
                         int iterations, float* centers, int* labels) {
  if (!input || n < k || d < 1 || k < 2 || iterations < 1) return 1;
  std::srand(seed);
  std::vector<std::vector<double>> data(n, std::vector<double>(d));
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < d; ++j) data[i][j] = input[size_t(i)*d+j];
  KMeans km;
  km.initialize(data, k);
  data.clear(); data.shrink_to_fit();
  km.run(KMeans::TerminationCriterion::MaxDiffClusterSizes,
         1.0, false, 0.15, 1.01, true, 0, iterations);
  // Export native IDs consistently. Upstream getLabels sorts IDs, whereas
  // writeCentroids does not; mixing those two exports would mismatch centers.
  for (int i = 0; i < n; ++i) labels[i] = km.bestAssignment[i];
  for (int i = 0; i < k; ++i) {
    Coordinate c = km.clusters[i].getCentroid();
    for (int j = 0; j < d; ++j) centers[size_t(i)*d+j] = c.getValueInDim(j);
  }
  // Upstream destructor does not free bestAssignment.
  delete[] km.bestAssignment;
  return 0;
}
