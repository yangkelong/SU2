/*!
 * \file cuda_line_check.cu
 * \brief Check CUDA line LU-SGS against an independent serial dense block solve.
 * Build from TestCases with nvcc -std=c++17 -O1 -arch=sm_120 cuda_line_check.cu -o cuda_line_check
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "../SU2_CFD/src/solvers/CEulerGPU.cu"
#include <cmath>
#include <stdexcept>

namespace su2gpu {
namespace {

struct Buffers {
  std::vector<void*> allocations;
  template <class T>
  T* copy(const std::vector<T>& values) {
    T* p = nullptr;
    gpuErrChk(cudaMallocManaged(&p, values.size() * sizeof(T)));
    allocations.push_back(p);
    std::copy(values.begin(), values.end(), p);
    return p;
  }
  ~Buffers() {
    for (void* p : allocations) gpuErrChk(cudaFree(p));
  }
};

template <int D, int K>
void hostBlock(const Mesh& m, const std::vector<double>& left, const std::vector<double>& right,
               unsigned i, unsigned a, double* block) {
  constexpr int B = K * K;
  constexpr bool flow = K == D + 2;
  const int idx = m.incident[a];
  if constexpr (flow) {
    const double* source = (idx > 0 ? right.data() : left.data()) + size_t(std::abs(idx) - 1) * B;
    for (int k = 0; k < B; ++k) block[k] = idx > 0 ? source[k] : -source[k];
  } else {
    for (int k = 0; k < B; ++k) block[k] = left[a * B + k];
  }
  for (unsigned b = m.boundary[i]; b < m.boundary[i + 1]; ++b) {
    const auto& face = m.faces[b];
    if (face.passive) {
      for (int k = 0; k < B; ++k) block[k] = 0;
    } else if constexpr (flow) {
      if (face.noSlip) {
        for (int k = K; k < K * (D + 1); ++k) block[k] = 0;
      } else if (face.wall) {
        for (int k = 0; k < K; ++k) {
          double normal = 0;
          for (int d = 0; d < D; ++d) normal += face.unit[d] * block[(d + 1) * K + k];
          for (int d = 0; d < D; ++d) block[(d + 1) * K + k] -= face.unit[d] * normal;
        }
      }
    }
  }
}

std::vector<double> denseSolve(std::vector<double> a, std::vector<double> b, unsigned n) {
  for (unsigned k = 0; k < n; ++k) {
    unsigned pivot = k;
    for (unsigned r = k + 1; r < n; ++r)
      if (std::abs(a[r * n + k]) > std::abs(a[pivot * n + k])) pivot = r;
    if (!(std::abs(a[pivot * n + k]) > 1.e-14)) throw std::runtime_error("Singular CPU reference line");
    if (pivot != k) {
      for (unsigned c = k; c < n; ++c) std::swap(a[k * n + c], a[pivot * n + c]);
      std::swap(b[k], b[pivot]);
    }
    for (unsigned r = k + 1; r < n; ++r) {
      const double factor = a[r * n + k] / a[k * n + k];
      for (unsigned c = k; c < n; ++c) a[r * n + c] -= factor * a[k * n + c];
      b[r] -= factor * b[k];
    }
  }
  for (unsigned r = n; r-- > 0;) {
    for (unsigned c = r + 1; c < n; ++c) b[r] -= a[r * n + c] * b[c];
    b[r] /= a[r * n + r];
  }
  return b;
}

template <int D, int K>
double verify() {
  constexpr int B = K * K;
  constexpr unsigned n = 23;
  Mesh m;
  m.coord.resize(n * D);
  for (unsigned i = 0; i < n; ++i) {
    const unsigned group = i < 8 ? 0 : i < 16 ? 1 : 2;
    m.coord[i * D] = i - group * 8;
    if constexpr (D > 1) m.coord[i * D + 1] = 4.0 * group;
    if constexpr (D > 2) m.coord[i * D + 2] = 0.1 * (i - group * 8);
  }
  auto strongEdge = [&](unsigned i) {
    Edge e{};
    e.left = i % 2 ? i : i + 1;
    e.right = i % 2 ? i + 1 : i;
    e.normal[0] = 4.0;
    m.edges.push_back(e);
  };
  for (unsigned base : {0u, 8u, 16u}) {
    const unsigned end = base == 16 ? 22 : base + 8;
    for (unsigned i = base; i + 1 < end; ++i) strongEdge(i);
  }
  for (unsigned i : {2u, 4u}) {
    Edge e{};
    e.left = i;
    e.right = i + 8;
    e.normal[1] = 0.03;
    m.edges.push_back(e);
  }
  for (unsigned i : {10u, 12u}) {
    Edge e{};
    e.left = i + 8;
    e.right = i;
    e.normal[1] = 0.03;
    m.edges.push_back(e);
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

  LuSgsLinePattern<D> p(m, n);
  if (p.lines() != 4 || p.singletonLines != 1 || p.maxLength != 8 || p.minLength != 1)
    throw std::runtime_error("Geometry-guided line construction did not make three lines and one singleton");
  std::vector<unsigned char> seen(n);
  for (unsigned i : p.rows) {
    if (i >= n || seen[i]) throw std::runtime_error("Invalid line path cover");
    seen[i] = 1;
  }
  for (unsigned i = 0; i < n; ++i)
    if (!seen[i] || p.rowLine[i] >= p.lines()) throw std::runtime_error("Incomplete line path cover");

  std::vector<double> rhs(n * K), diagonal(n * B, 0.0), inverse(n * B, 0.0);
  std::vector<double> left(m.incident.size() * B), right(m.edges.size() * B);
  for (size_t i = 0; i < rhs.size(); ++i) rhs[i] = std::sin(i + 0.43);
  for (size_t i = 0; i < left.size(); ++i) left[i] = 0.06 * std::cos(0.21 * i);
  for (size_t i = 0; i < right.size(); ++i) right[i] = 0.08 * std::sin(0.17 * i);
  for (unsigned i = 0; i < n; ++i) {
    for (int c = 0; c < K; ++c) {
      for (int r = 0; r < K; ++r) {
        diagonal[i * B + r * K + c] = r == c ? 2.0 + 0.01 * i + 0.1 * r : r == c + 1 ? 0.2 : 0.0;
        inverse[i * B + r * K + c] =
            ((r == c ? 1.0 : 0.0) - (r ? 0.2 * inverse[i * B + (r - 1) * K + c] : 0.0)) /
            (2.0 + 0.01 * i + 0.1 * r);
      }
    }
  }

  Buffers buffers;
  View<D> v{};
  v.edges = buffers.copy(m.edges);
  v.incident = buffers.copy(m.incident);
  v.row = buffers.copy(m.row);
  v.boundary = buffers.copy(m.boundary);
  v.faces = buffers.copy(m.faces);
  v.diagonal = buffers.copy(diagonal);
  v.inverse = buffers.copy(inverse);
  v.left = buffers.copy(left);
  v.right = buffers.copy(right);
  v.krylov = buffers.copy(std::vector<KrylovData>(1));
  v.report = buffers.copy(std::vector<Report>(1));
  double* x = buffers.copy(rhs);
  double* z = buffers.copy(std::vector<double>((n + 2) * K, 1.e6));
  double* work = buffers.copy(std::vector<double>(n * K, 0.0));
  LuSgsLineView f{buffers.copy(p.offsets), buffers.copy(p.rows), buffers.copy(p.rowLine),
                  buffers.copy(p.forward), buffers.copy(p.backward), n};
  buildLUSGSLine<K><<<blocks(p.lines()), threads>>>(v, f, p.lines());
  for (size_t level = 1; level < p.forwardOffsets.size(); ++level)
    solveLUSGSLine<K, true><<<blocks(p.forwardOffsets[level] - p.forwardOffsets[level - 1]), threads>>>(
        v, f, p.forwardOffsets[level - 1], p.forwardOffsets[level], x, z, work);
  for (size_t level = 1; level < p.backwardOffsets.size(); ++level)
    solveLUSGSLine<K, false><<<blocks(p.backwardOffsets[level] - p.backwardOffsets[level - 1]), threads>>>(
        v, f, p.backwardOffsets[level - 1], p.backwardOffsets[level], x, z, work);
  gpuErrChk(cudaGetLastError());
  gpuErrChk(cudaDeviceSynchronize());

  std::vector<double> expected = rhs;
  for (bool forward : {true, false}) {
    const auto& order = forward ? p.forward : p.backward;
    for (const unsigned line : order) {
      const unsigned first = p.offsets[line], last = p.offsets[line + 1], length = last - first;
      const unsigned size = length * K;
      std::vector<unsigned> position(n, std::numeric_limits<unsigned>::max());
      for (unsigned r = 0; r < length; ++r) position[p.rows[first + r]] = r;
      std::vector<double> matrix(size_t(size) * size, 0.0), b(size, 0.0), block(B);
      for (unsigned r = 0; r < length; ++r) {
        const unsigned i = p.rows[first + r];
        if (forward)
          for (int k = 0; k < K; ++k) b[r * K + k] = rhs[size_t(i) * K + k];
        for (int row = 0; row < K; ++row)
          for (int col = 0; col < K; ++col)
            matrix[size_t(r * K + row) * size + r * K + col] = diagonal[size_t(i) * B + row * K + col];
        for (unsigned a = m.row[i]; a < m.row[i + 1]; ++a) {
          const int idx = m.incident[a];
          const auto& edge = m.edges[std::abs(idx) - 1];
          const unsigned j = idx > 0 ? edge.right : edge.left;
          if (j >= n) continue;
          hostBlock<D, K>(m, left, right, i, a, block.data());
          const unsigned other = p.rowLine[j];
          if (other == line) {
            const unsigned c = position[j];
            for (int row = 0; row < K; ++row)
              for (int col = 0; col < K; ++col)
                matrix[size_t(r * K + row) * size + c * K + col] = block[row * K + col];
          } else if (forward ? other < line : other > line) {
            for (int row = 0; row < K; ++row)
              for (int col = 0; col < K; ++col)
                b[r * K + row] -= block[row * K + col] * expected[size_t(j) * K + col];
          }
        }
      }
      b = denseSolve(std::move(matrix), std::move(b), size);
      for (unsigned r = 0; r < length; ++r) {
        const unsigned i = p.rows[first + r];
        for (int k = 0; k < K; ++k) {
          if (forward) expected[size_t(i) * K + k] = b[r * K + k];
          else expected[size_t(i) * K + k] += b[r * K + k];
        }
      }
    }
  }

  double worst = 0;
  for (unsigned i = 0; i < n * K; ++i) {
    if (!std::isfinite(z[i])) throw std::runtime_error("Nonfinite line LU-SGS output");
    worst = std::max(worst, std::abs(z[i] - expected[i]));
  }
  for (unsigned i = n * K; i < (n + 2) * K; ++i)
    if (z[i] != 1.e6) throw std::runtime_error("Line solve modified ghost output");
  if (worst > 1.e-11) throw std::runtime_error("Line LU-SGS mismatch");
  if (v.report->failed) throw std::runtime_error("Line LU-SGS reported a factorization failure");
  return worst;
}

/// Force two long runs separated by a weak edge. Adjacent lines must receive different colors.
void checkLongLines() {
  Mesh mesh;
  constexpr unsigned n = 134;
  mesh.row.push_back(0);
  for (unsigned i = 0; i < n; ++i) {
    mesh.coord.push_back(i);
    mesh.coord.push_back(0.0);
    if (i) mesh.incident.push_back(-static_cast<int>(i));
    if (i + 1 < n) {
      mesh.edges.push_back({i, i + 1, {i == 66 ? 0.01 : 1.0, 0.0, 0.0}});
      mesh.incident.push_back(i + 1);
    }
    mesh.row.push_back(mesh.incident.size());
  }
  LuSgsLinePattern<2> pattern(mesh, n);
  if (pattern.maxLength != 32 || pattern.lines() != 6 || pattern.rowLine[66] == pattern.rowLine[67])
    throw std::runtime_error("Invalid length bound or weak edge crossed");
  std::vector<unsigned> color(pattern.lines());
  for (unsigned c = 1; c < pattern.forwardOffsets.size(); ++c)
    for (unsigned i = pattern.forwardOffsets[c - 1]; i < pattern.forwardOffsets[c]; ++i)
      color[pattern.forward[i]] = c;
  for (const auto& e : mesh.edges) {
    const unsigned a = pattern.rowLine[e.left], b = pattern.rowLine[e.right];
    if (a != b && color[a] == color[b]) throw std::runtime_error("Dependent lines share a color");
  }
}

}  // namespace
}  // namespace su2gpu

int main() {
  su2gpu::checkLongLines();
  const double worst = std::max({su2gpu::verify<2, 4>(), su2gpu::verify<3, 5>(),
                                 su2gpu::verify<2, 1>(), su2gpu::verify<3, 1>(),
                                 su2gpu::verify<2, 2>(), su2gpu::verify<3, 2>()});
  std::cout << "LINE: three anisotropic block-tridiagonal lines plus one singleton, "
            << "2D/3D flow, SA and SST, max error " << worst << std::endl;
}
