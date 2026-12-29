/*!
 * \file cubql_wall_gpu_test.cu
 * \brief Standalone test of device AABBs, triangle projection and cuBQL traversal.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
// Compile this file alone to exercise the actual internal kernels.
#include "../Common/src/geometry/wall_query.cu"
#include <iostream>
#include <iomanip>

using su2wall::Face;

namespace walltest {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

__global__ void Evaluate(const Face* faces, const double* xyz, double* distances, int count) {
  const unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < count) distances[i] = sqrt(Distance2(faces[i], xyz + 3 * i));
}
}  // namespace

int main() {
  using namespace su2wall;
  using namespace walltest;
  try {
    constexpr int count = 100;
    Face faces[count]{};
    double probes[3 * count]{};
    for (int i = 0; i < count; ++i) {
      const int j = i % 10 + 1;
      faces[i] = Face{{{0., 0., 0.}, {2., 0., (i / 10 + 1) * 1.e-8}, {2., 2.e-7, j * 1.e-8}}, 3};
      probes[3 * i] = .4;
      probes[3 * i + 1] = 4.e-8;
      probes[3 * i + 2] = j * 2.e-9;
    }
    Face* df;
    Box* boxes;
    double *dp, *dd;
    CheckCuda(cudaMalloc(&df, sizeof(faces)));
    CheckCuda(cudaMalloc(&boxes, count * sizeof(Box)));
    CheckCuda(cudaMalloc(&dp, sizeof(probes)));
    CheckCuda(cudaMalloc(&dd, count * sizeof(double)));
    CheckCuda(cudaMemcpy(df, faces, sizeof(faces), cudaMemcpyHostToDevice));
    CheckCuda(cudaMemcpy(dp, probes, sizeof(probes), cudaMemcpyHostToDevice));
    BuildBoxes<<<1, 128>>>(df, count, boxes);
    Evaluate<<<1, 128>>>(df, dp, dd, count);
    CheckCuda(cudaGetLastError());
    Box actual[count];
    double distances[count];
    CheckCuda(cudaMemcpy(actual, boxes, sizeof(actual), cudaMemcpyDeviceToHost));
    CheckCuda(cudaMemcpy(distances, dd, sizeof(distances), cudaMemcpyDeviceToHost));
    CheckCuda(cudaFree(df));
    CheckCuda(cudaFree(boxes));
    CheckCuda(cudaFree(dp));
    CheckCuda(cudaFree(dd));
    int errors = 0;
    double maximum = 0;
    for (int i = 0; i < count; ++i) {
      double lo[3], hi[3];
      Bounds(faces[i], lo, hi);
      for (int k = 0; k < 3; ++k)
        require(actual[i].lower[k] == lo[k] && actual[i].upper[k] == hi[k], "device bounds differ");
      require(distances[i] >= 0. && std::isfinite(distances[i]), "invalid distance");
      if (distances[i] > 1.e-6) ++errors;
      maximum = std::max(maximum, distances[i]);
    }
#ifdef SU2_ADT_LEGACY_TRIANGLE
    std::cout << "Gram";
#else
    std::cout << "Cross";
    require(maximum < 1.e-20, "unstable triangle projection");
#endif
    std::cout << " skinny max distance " << std::setprecision(14) << maximum
              << ", above 1.e-6: " << errors << "/" << count << std::endl;
    Hit hit{};
    require(Query(faces, 1, probes, 1, 1, &hit) && hit.face == 0, "skinny traversal failed");
    require(hit.distance == distances[0], "projection and traversal differ");
    Face mixed[] = {Face{{{0,0,0},{1,0,0},{0,1,0}},3}, Face{{{0,0,2},{1,0,2},{1,1,2},{0,1,2}},4}};
    const double p[] = {.25,.25,.125, .25,.25,2.5};
    Hit hits[2]{};
    require(Query(mixed, 2, p, 2, 1, hits), "mixed traversal failed");
    require(hits[0].face == 0 && hits[1].face == 1 && hits[0].distance == .125 && hits[1].distance == .5,
            "mixed hits differ");
    // Contiguous device storage in solver order, re-used for the second source.
    // Compare with the full Hit path above and exercise merging in both orders.
    cudaStream_t stream;
    CheckCuda(cudaStreamCreate(&stream));
    CheckCuda(cudaMalloc(&dp, sizeof(p)));
    CheckCuda(cudaMalloc(&dd, 2 * sizeof(double)));
    CheckCuda(cudaMemcpyAsync(dp, p, sizeof(p), cudaMemcpyHostToDevice, stream));
    for (int first = 0; first < 2; ++first) {
      require(QueryDevice(mixed + first, 1, dp, 2, dd, false, stream), "resident query failed");
      require(QueryDevice(mixed + 1 - first, 1, dp, 2, dd, true, stream), "resident merge failed");
      double merged[2];
      CheckCuda(cudaMemcpy(merged, dd, sizeof(merged), cudaMemcpyDeviceToHost));
      require(merged[0] == hits[0].distance && merged[1] == hits[1].distance, "wrong resident distances");
    }
    CheckCuda(cudaFree(dp));
    CheckCuda(cudaFree(dd));
    CheckCuda(cudaStreamDestroy(stream));
    const double outside[] = {2., 0., 2.};
    require(Query(mixed, 2, outside, 1, 1, &hit) && hit.face == 1 && hit.distance == 1.,
            "quad exterior projection");
    require(!Query(nullptr, 2, p, 2, 1, hits), "null faces accepted");
    require(!Query(mixed, 2, p, std::numeric_limits<std::size_t>::max(), 1, hits), "point count overflow");
    mixed[0].n = 5;
    require(!Query(mixed, 2, p, 2, 1, hits), "unsupported face accepted");
    require(hits[0].face == 0 && hits[1].face == 1, "rejected query overwrote hits");
    std::cout << "PASS device AABB, projection, mixed traversal, resident merge, query arguments" << std::endl;
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
