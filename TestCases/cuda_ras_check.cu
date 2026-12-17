/*!
 * \file cuda_ras_check.cu
 * \brief Check one-ring RAS LU-SGS against the identically ordered serial subdomain solves.
 * Build from TestCases with nvcc -std=c++17 -O1 -arch=sm_120 cuda_ras_check.cu -o cuda_ras_check
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "../SU2_CFD/src/solvers/CEulerGPU.cu"
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace su2gpu {
struct RasBuffers {
  std::vector<void*> allocations;
  template <class T> T* copy(const std::vector<T>& a) {
    T* p = nullptr;
    gpuErrChk(cudaMallocManaged(&p, a.size() * sizeof(T)));
    allocations.push_back(p);
    std::copy(a.begin(), a.end(), p);
    return p;
  }
  ~RasBuffers() {
    for (void* p : allocations) gpuErrChk(cudaFree(p));
  }
};

struct RasCheck {
  double error;
  size_t repeated;
  unsigned domains;
};

template <int D, int K>
RasCheck verifyRas(unsigned n, unsigned requested, bool wide = false) {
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
    int e = 0;
    for (const auto& edge : m.edges) {
      ++e;
      if (edge.left == i) m.incident.push_back(e);
      if (edge.right == i) m.incident.push_back(-e);
    }
    m.row.push_back(m.incident.size());
    Face face{};
    face.passive = i == 2;
    face.noSlip = i == 3;
    face.wall = i == 4;
    face.unit[0] = 0.6;
    face.unit[1] = 0.8;
    m.faces.push_back(face);
    m.boundary.push_back(m.faces.size());
  }

  LuSgsRasPattern p(m, n, requested);
  if (p.domains != std::min(n, requested) || p.coreOffsets.size() != p.domains + 1 ||
      p.domainOffsets.size() != p.domains + 1 || LuSgsRasPattern::overlapLayers != 1)
    throw std::runtime_error("Incorrect RAS domain count or overlap depth");
  size_t repeated = 0;
  for (unsigned d = 0; d < p.domains; ++d) {
    const unsigned base = p.domainOffsets[d], count = p.domainOffsets[d + 1] - base;
    const unsigned coreBegin = p.coreOffsets[d], core = p.coreOffsets[d + 1] - coreBegin;
    if (!core || count < core || p.colors[d].back() != count) throw std::runtime_error("Empty or inconsistent RAS core");
    repeated += count - core;
    // Compute the exact one-ring set independently, including high-fanout cores.
    std::vector<bool> expected(n, false);
    for (unsigned i = coreBegin; i < coreBegin + core; ++i) {
      expected[i] = true;
      for (unsigned a = m.row[i]; a < m.row[i + 1]; ++a) {
        const int idx = m.incident[a];
        const auto& edge = m.edges[std::abs(idx) - 1];
        const unsigned j = idx > 0 ? edge.right : edge.left;
        if (j < n) expected[j] = true;
      }
    }
    if (std::count(expected.begin(), expected.end(), true) != count)
      throw std::runtime_error("RAS did not include the complete one-ring subdomain");
    std::vector<unsigned> color(count);
    for (unsigned c = 1; c < p.colors[d].size(); ++c)
      for (unsigned t = p.colors[d][c - 1]; t < p.colors[d][c]; ++t) color[p.order[base + t]] = c - 1;
    for (unsigned local = 0; local < count; ++local) {
      const unsigned i = p.points[base + local];
      if (i >= n || !expected[i] || (local < core && i != coreBegin + local))
        throw std::runtime_error("RAS contains a duplicate, out-of-range or incorrectly ordered point");
      expected[i] = false;
      for (unsigned a = p.row[base + local]; a < p.row[base + local + 1]; ++a)
        if (color[local] == color[p.entry[a].column]) throw std::runtime_error("Invalid RAS subdomain coloring");
    }
  }
  if (repeated != p.repeatedPoints || (!repeated && n > 1)) throw std::runtime_error("Incorrect RAS repetition count");

  RasBuffers buf;
  View<D> v{};
  v.edges = buf.copy(m.edges);
  v.incident = buf.copy(m.incident);
  v.row = buf.copy(m.row);
  v.boundary = buf.copy(m.boundary);
  v.faces = buf.copy(m.faces);
  v.krylov = buf.copy(std::vector<KrylovData>(1));
  std::vector<double> rhs(n * K), left(m.incident.size() * B), right(m.edges.size() * B), inv(n * B);
  for (size_t i = 0; i < rhs.size(); ++i) rhs[i] = std::sin(i + 0.43);
  for (size_t i = 0; i < left.size(); ++i) left[i] = 0.06 * std::cos(0.21 * i);
  for (size_t i = 0; i < right.size(); ++i) right[i] = 0.08 * std::sin(0.17 * i);
  for (unsigned i = 0; i < n; ++i)
    for (int c = 0; c < K; ++c)
      for (int r = 0; r < K; ++r)
        inv[i * B + r * K + c] =
            ((r == c ? 1.0 : 0.0) - (r ? 0.2 * inv[i * B + (r - 1) * K + c] : 0.0)) / (2.0 + 0.01 * i + 0.1 * r);
  v.left = buf.copy(left);
  v.right = buf.copy(right);
  v.inverse = buf.copy(inv);
  auto* x = buf.copy(rhs);
  auto* z = buf.copy(std::vector<double>((n + 2) * K, 1.e6));
  auto* work = buf.copy(std::vector<double>(size_t(p.scratchPoints) * K, 1.e6));
  LuSgsRasView f{buf.copy(p.domainOffsets), buf.copy(p.points), buf.copy(p.order),
                 buf.copy(p.row), buf.copy(p.split), buf.copy(p.entry)};
  for (unsigned d = 0; d < p.domains; ++d) {
    const unsigned base = p.domainOffsets[d];
    const auto& schedule = p.colors[d];
    for (size_t c = 1; c < schedule.size(); ++c)
      solveLUSGS<K, true><<<blocks(schedule[c] - schedule[c - 1]), threads>>>(
          v, f, d, base + schedule[c - 1], base + schedule[c], x, work);
    for (size_t c = schedule.size() - 1; c > 0; --c)
      solveLUSGS<K, false><<<blocks(schedule[c] - schedule[c - 1]), threads>>>(
          v, f, d, base + schedule[c - 1], base + schedule[c], x, work);
    const unsigned core = p.coreOffsets[d + 1] - p.coreOffsets[d];
    restrictLUSGS<K><<<blocks(core), threads>>>(v, f, d, core, work, z);
  }
  gpuErrChk(cudaDeviceSynchronize());

  std::vector<double> reference(n * K, 1.e6), localReference(p.scratchPoints * K);
  for (unsigned d = 0; d < p.domains; ++d) {
    const unsigned base = p.domainOffsets[d], count = p.domainOffsets[d + 1] - base;
    const unsigned core = p.coreOffsets[d + 1] - p.coreOffsets[d];
    std::vector<unsigned> rank(count);
    for (unsigned t = 0; t < count; ++t) rank[p.order[base + t]] = t;
    for (bool forward : {true, false}) {
      for (unsigned t = 0; t < count; ++t) {
        const unsigned local = p.order[base + (forward ? t : count - 1 - t)];
        const unsigned i = p.points[base + local];
        double b[K]{};
        for (int r = 0; r < K; ++r)
          b[r] = forward ? rhs[i * K + r] :
                 (2.0 + 0.01 * i + 0.1 * r) * localReference[local * K + r] +
                 (r ? 0.2 * localReference[local * K + r - 1] : 0.0);
        for (unsigned a = p.row[base + local]; a < p.row[base + local + 1]; ++a) {
          const unsigned j = p.entry[a].column;
          if ((rank[j] < rank[local]) != forward) continue;
          const int idx = m.incident[p.entry[a].incident];
          double part[K]{};
          for (int r = 0; r < K; ++r)
            for (int c = 0; c < K; ++c) {
              const size_t at = (std::abs(idx) - 1) * B + r * K + c;
              const double block = flow ? (idx > 0 ? right[at] : -left[at]) : left[p.entry[a].incident * B + r * K + c];
              part[r] += block * localReference[j * K + c];
            }
          if (i == 2) std::fill(part, part + K, 0.0);
          if constexpr (flow) {
            if (i == 3) std::fill(part + 1, part + D + 1, 0.0);
            if (i == 4) {
              const double normal = 0.6 * part[1] + 0.8 * part[2];
              part[1] -= 0.6 * normal;
              part[2] -= 0.8 * normal;
            }
          }
          for (int r = 0; r < K; ++r) b[r] -= part[r];
        }
        for (int r = 0; r < K; ++r)
          localReference[local * K + r] = (b[r] - (r ? 0.2 * localReference[local * K + r - 1] : 0.0)) /
                                          (2.0 + 0.01 * i + 0.1 * r);
      }
    }
    for (unsigned local = 0; local < core; ++local) {
      const unsigned i = p.points[base + local];
      for (int k = 0; k < K; ++k) reference[i * K + k] = localReference[local * K + k];
    }
  }
  double worst = 0;
  for (unsigned i = 0; i < n * K; ++i) {
    if (!std::isfinite(z[i])) throw std::runtime_error("Nonfinite RAS output");
    worst = std::max(worst, std::abs(z[i] - reference[i]));
  }
  for (unsigned i = n * K; i < (n + 2) * K; ++i)
    if (z[i] != 1.e6) throw std::runtime_error("RAS wrote outside the partition's owned output");
  if (worst > 1.e-12) throw std::runtime_error("RAS LU-SGS mismatch");
  return {worst, p.repeatedPoints, p.domains};
}
}  // namespace su2gpu

int main() {
  for (unsigned graph = 0; graph < 3; ++graph) {
    const bool wide = graph == 2;
    const unsigned n = graph == 0 ? 17 : 389;
    const auto a = su2gpu::verifyRas<2, 4>(n, 4, wide);
    const auto b = su2gpu::verifyRas<3, 5>(n, 4, wide);
    const auto c = su2gpu::verifyRas<2, 1>(n, 4, wide);
    const auto d = su2gpu::verifyRas<3, 1>(n, 4, wide);
    const auto e = su2gpu::verifyRas<2, 2>(n, 4, wide);
    const auto f = su2gpu::verifyRas<3, 2>(n, 4, wide);
    std::cout << "RAS " << (wide ? "wide" : "chain") << " rows=" << n << ", domains=" << a.domains
              << ", overlap=1, repeated=" << a.repeated << ", 6 systems, max error "
              << std::max({a.error, b.error, c.error, d.error, e.error, f.error}) << std::endl;
  }
  const auto small = su2gpu::verifyRas<3, 5>(3, 4);
  std::cout << "RAS nonempty-domain clamp rows=3, domains=" << small.domains << ", repeated=" << small.repeated
            << ", max error " << small.error << std::endl;
}
