/*!
 * \file cuda_jacobi_check.cu
 * \brief Verify fixed-sweep CUDA Jacobi LU-SGS against a same-order CPU reference.
 * Build from TestCases with nvcc -std=c++17 -O1 -arch=sm_120 cuda_jacobi_check.cu -o check_jacobi
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "../SU2_CFD/src/solvers/CEulerGPU.cu"
#include <cmath>
#include <stdexcept>

namespace su2gpu {
struct JacobiBuffers {
  std::vector<void*> allocations;
  template <class T>
  T* copy(const std::vector<T>& a) {
    T* p = nullptr;
    gpuErrChk(cudaMallocManaged(&p, a.size() * sizeof(T)));
    allocations.push_back(p);
    std::copy(a.begin(), a.end(), p);
    return p;
  }
  ~JacobiBuffers() {
    for (void* p : allocations) gpuErrChk(cudaFree(p));
  }
};

template <int D, int K>
double verifyJacobi(unsigned n, unsigned sweeps, bool wide) {
  constexpr unsigned B = K * K;
  constexpr bool flow = K == D + 2;
  Mesh m;
  if (wide) {
    for (unsigned i = 1; i + 1 < n; ++i) {
      m.edges.push_back({0, i, {}});
      m.edges.push_back({n - 1, i, {}});
    }
  } else {
    for (unsigned i = 0; i < n; ++i) {
      if (i + 1 < n) m.edges.push_back({i + 1, i, {}});
      if (i + 3 < n) m.edges.push_back({i, i + 3, {}});
      if (i % 3 == 0 && i + 2 < n) m.edges.push_back({i, i + 2, {}});
    }
  }
  m.edges.push_back({n, 2, {}});
  m.edges.push_back({5, n + 1, {}});
  m.row.push_back(0);
  m.boundary.push_back(0);
  for (unsigned i = 0; i < n; ++i) {
    int j = 0;
    for (auto& e : m.edges) {
      ++j;
      if (e.left == i) m.incident.push_back(j);
      if (e.right == i) m.incident.push_back(-j);
    }
    m.row.push_back(m.incident.size());
    Face f{};
    f.passive = i == 2;
    f.noSlip = i == 3;
    f.wall = i == 4;
    f.unit[0] = 0.6;
    f.unit[1] = 0.8;
    m.faces.push_back(f);
    m.boundary.push_back(m.faces.size());
  }

  JacobiBuffers buf;
  View<D> v{};
  v.edges = buf.copy(m.edges);
  v.incident = buf.copy(m.incident);
  v.row = buf.copy(m.row);
  v.boundary = buf.copy(m.boundary);
  v.faces = buf.copy(m.faces);
  v.krylov = buf.copy(std::vector<KrylovData>(1));
  std::vector<double> rhs(n * K), left(m.incident.size() * B), right(m.edges.size() * B), inv(n * B);
  for (size_t i = 0; i < rhs.size(); ++i) rhs[i] = std::sin(i + .43);
  for (size_t i = 0; i < left.size(); ++i) left[i] = .06 * std::cos(.21 * i);
  for (size_t i = 0; i < right.size(); ++i) right[i] = .08 * std::sin(.17 * i);
  for (unsigned i = 0; i < n; ++i)
    for (int c = 0; c < K; ++c)
      for (int r = 0; r < K; ++r)
        inv[i * B + r * K + c] =
            ((r == c ? 1. : 0.) - (r ? .2 * inv[i * B + (r - 1) * K + c] : 0.)) / (2. + .01 * i + .1 * r);
  v.left = buf.copy(left);
  v.right = buf.copy(right);
  v.inverse = buf.copy(inv);
  auto* x = buf.copy(rhs);
  auto* z = buf.copy(std::vector<double>((n + 2) * K, 1.e6));
  auto* forward = buf.copy(std::vector<double>(n * K, -1.e6));
  auto* work = buf.copy(std::vector<double>(n * K, 1.e6));

  solveLUSGSJacobi<K>(v, n, sweeps, x, z, forward, work, threads, nullptr);
  gpuErrChk(cudaPeekAtLastError());
  gpuErrChk(cudaDeviceSynchronize());

  auto product = [&](unsigned i, unsigned a, const std::vector<double>& source, double* part) {
    const int e = m.incident[a];
    for (int r = 0; r < K; ++r) {
      part[r] = 0;
      for (int c = 0; c < K; ++c) {
        const size_t at = (std::abs(e) - 1) * B + r * K + c;
        const double block = flow ? (e > 0 ? right[at] : -left[at]) : left[a * B + r * K + c];
        const unsigned j = e > 0 ? m.edges[std::abs(e) - 1].right : m.edges[std::abs(e) - 1].left;
        part[r] += block * source[j * K + c];
      }
    }
    if constexpr (flow) {
      if (i == 3) std::fill(part + 1, part + D + 1, 0.);
      if (i == 4) {
        const double normal = .6 * part[1] + .8 * part[2];
        part[1] -= .6 * normal;
        part[2] -= .8 * normal;
      }
    }
  };
  auto inverseProduct = [&](unsigned i, const double* source, double* result) {
    for (int r = 0; r < K; ++r) {
      result[r] = 0;
      for (int c = 0; c < K; ++c) result[r] += inv[i * B + r * K + c] * source[c];
    }
  };

  std::vector<double> previous(n * K, 0.), next(n * K);
  for (unsigned sweep = 0; sweep < sweeps; ++sweep) {
    for (unsigned i = 0; i < n; ++i) {
      double b[K], transformed[K];
      for (int r = 0; r < K; ++r) b[r] = rhs[i * K + r];
      if (sweep) {
        for (unsigned a = m.row[i]; a < m.row[i + 1]; ++a) {
          const int e = m.incident[a];
          const auto& edge = m.edges[std::abs(e) - 1];
          const unsigned j = e > 0 ? edge.right : edge.left;
          if (j >= n || j >= i || i == 2) continue;
          double part[K];
          product(i, a, previous, part);
          for (int r = 0; r < K; ++r) b[r] -= part[r];
        }
      }
      inverseProduct(i, b, transformed);
      for (int r = 0; r < K; ++r) next[i * K + r] = transformed[r];
    }
    previous.swap(next);
  }
  const std::vector<double> forwardRef = previous;

  for (unsigned sweep = 0; sweep < sweeps; ++sweep) {
    for (unsigned i = 0; i < n; ++i) {
      double b[K]{}, transformed[K];
      if (i != 2) {
        for (unsigned a = m.row[i]; a < m.row[i + 1]; ++a) {
          const int e = m.incident[a];
          const auto& edge = m.edges[std::abs(e) - 1];
          const unsigned j = e > 0 ? edge.right : edge.left;
          if (j >= n || j <= i) continue;
          double part[K];
          product(i, a, previous, part);
          for (int r = 0; r < K; ++r) b[r] += part[r];
        }
      }
      inverseProduct(i, b, transformed);
      for (int r = 0; r < K; ++r) next[i * K + r] = forwardRef[i * K + r] - transformed[r];
    }
    previous.swap(next);
  }

  double worst = 0;
  for (unsigned i = 0; i < n * K; ++i) {
    if (!std::isfinite(z[i]) || !std::isfinite(forward[i])) throw std::runtime_error("Nonfinite Jacobi output");
    worst = std::max(worst, std::abs(z[i] - previous[i]));
    worst = std::max(worst, std::abs(forward[i] - forwardRef[i]));
  }
  for (unsigned i = n * K; i < (n + 2) * K; ++i)
    if (z[i] != 1.e6) throw std::runtime_error("Jacobi modified ghost output");
  if (worst > 1.e-13) throw std::runtime_error("Jacobi solve or forward-retention mismatch");
  return worst;
}
}  // namespace su2gpu

int main() {
  for (unsigned sweeps : {1u, 2u, 3u, 4u}) {
    for (unsigned graph = 0; graph < 3; ++graph) {
      const bool wide = graph == 2;
      const unsigned n = graph == 0 ? 17 : 389;
      const double worst = std::max({su2gpu::verifyJacobi<2, 4>(n, sweeps, wide),
                                     su2gpu::verifyJacobi<3, 5>(n, sweeps, wide),
                                     su2gpu::verifyJacobi<2, 1>(n, sweeps, wide),
                                     su2gpu::verifyJacobi<3, 1>(n, sweeps, wide),
                                     su2gpu::verifyJacobi<2, 2>(n, sweeps, wide),
                                     su2gpu::verifyJacobi<3, 2>(n, sweeps, wide)});
      std::cout << "JACOBI " << sweeps << "+" << sweeps << (wide ? " wide" : " chain") << " rows=" << n
                << " 6 systems, max solution/forward-retention error " << worst << std::endl;
    }
  }
}
