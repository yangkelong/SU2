/*!
 * \file su2_flow_rows.cuh
 * \brief Cooperative five-variable flow matrix products and block triangular solves.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

namespace flow_rows {
constexpr unsigned variables = 5;
constexpr unsigned coefficients = variables * variables;
constexpr unsigned rowsPerWarp = 32 / variables;
constexpr unsigned blockSize = 128;
constexpr unsigned rowsPerBlock = blockSize / 32 * rowsPerWarp;
constexpr unsigned grid(unsigned rows) { return (rows + size_t(rowsPerBlock) - 1) / rowsPerBlock; }

/// All lanes of a row follow the same incidence list and projection sequence.
/// No shuffle crosses a row, including on partially populated final warps.
struct Group {
  unsigned component, base, mask;

  __device__ double get(double value, unsigned c) const {
    return __shfl_sync(mask, value, base + c);
  }

  __device__ double constrained(const Face& face, double value) const {
    const bool momentum = component >= 1 && component <= 3;
    if (face.passive) return 0.0;
    if (face.noSlip) return momentum ? 0.0 : value;
    if (face.wall) {
      double normal = 0;
      for (int d = 0; d < 3; ++d) normal += face.unit[d] * get(value, d + 1);
      if (momentum) value -= face.unit[component - 1] * normal;
    }
    return value;
  }

  __device__ double product(const double* block, const double* vector) const {
    double result = 0;
    for (unsigned c = 0; c < variables; ++c) result += block[component * variables + c] * vector[c];
    return result;
  }
};

/// One additional column per directed incidence. The signed edge ID stays in
/// v.incident. Both operators use the original CSR order, including halo columns.
struct Index {
  const unsigned *column, *split;
};

/// Construct once on the solver stream, outside the iteration graph. An
/// interleaved row has no single triangle boundary. Mark it for full scans
/// instead of permuting entries and changing the order of SpMV additions.
__global__ void buildIndex(View<3> v, unsigned owned, unsigned* column, unsigned* split) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= owned) return;
  const unsigned end = v.row[i + 1];
  unsigned cut = end;
  for (unsigned a = v.row[i]; a < end; ++a) {
    const int idx = v.incident[a];
    const auto& edge = v.edges[abs(idx) - 1];
    const unsigned j = idx > 0 ? edge.right : edge.left;
    column[a] = j;
    if (j >= i && cut == end) cut = a;
    if (j < i && cut != end) cut = ~0u;
  }
  split[i] = cut;
}

enum class Operation { Multiply, Forward, Backward };

/// Keep the scalar path's order of block products. SpMV projects the sum,
/// whereas LU-SGS projects each signed block before applying it to z.
template <Operation Op, bool Indexed>
__global__ void apply(View<3> v, Index index, const unsigned* rows, unsigned begin, unsigned end, unsigned owned,
                      const double* x, double* z) {
  constexpr bool multiply = Op == Operation::Multiply, forward = Op == Operation::Forward;
  const unsigned lane = threadIdx.x % 32, base = lane / variables * variables;
  const unsigned localRow = threadIdx.x / 32 * rowsPerWarp + lane / variables;
  const size_t id = size_t(begin) + size_t(blockIdx.x) * rowsPerBlock + localRow;
  if (lane >= rowsPerWarp * variables || id >= end || v.krylov->done) return;
  const Group g{lane - base, base, ((1u << variables) - 1) << base};
  const size_t i = rows ? rows[id] : id;
  const size_t out = i * variables + g.component;
  // Uniform within this five-lane group. An identity row gives Ax=x and
  // y=x in the forward sweep. The backward sweep leaves y unchanged.
  if (v.overset && v.overset[i]) {
    if constexpr (multiply || forward) z[out] = x[out];
    return;
  }
  const unsigned start = v.boundary[i], stop = v.boundary[i + 1];
  double value = forward ? x[out] : 0.0;
  unsigned first = v.row[i], last = v.row[i + 1];
  if constexpr (Indexed && !multiply) {
    const unsigned cut = index.split[i];
    if (cut != ~0u) {
      if (forward) last = cut;
      else first = cut;
    }
  }
  for (unsigned a = first; a < last; ++a) {
    const int idx = v.incident[a];
    const size_t e = abs(idx) - 1;
    const size_t j = Indexed ? index.column[a] : (idx > 0 ? v.edges[e].right : v.edges[e].left);
    // Halo and diagonal entries are never dependencies of the local solve.
    if constexpr (!multiply)
      if (j >= owned || (forward ? j >= i : j <= i)) continue;
    const double* block = (idx > 0 ? v.right : v.left) + e * coefficients;
    const double* u = (multiply ? x : z) + j * variables;
    const double sign = idx > 0 ? 1.0 : -1.0;
    if constexpr (!multiply) {
      if (start != stop) {
        double row[variables];
        for (unsigned c = 0; c < variables; ++c) row[c] = sign * block[g.component * variables + c];
        for (unsigned f = start; f < stop; ++f)
          for (unsigned c = 0; c < variables; ++c) row[c] = g.constrained(v.faces[f], row[c]);
        double sum = 0;
        for (unsigned c = 0; c < variables; ++c) sum += row[c] * u[c];
        value += forward ? -sum : sum;
        continue;
      }
    }
    value += (forward ? -sign : sign) * g.product(block, u);
  }
  if constexpr (multiply) {
    for (unsigned f = start; f < stop; ++f) value = g.constrained(v.faces[f], value);
    z[out] = value + g.product(v.diagonal + i * coefficients, x + i * variables);
  } else {
    double result = 0;
    for (unsigned c = 0; c < variables; ++c) result += v.inverse[out * variables + c] * g.get(value, c);
    z[out] = forward ? result : z[out] - result;
  }
}

/// Dispatch before graph capture records the kernel, with no cache branch in the edge loop.
template <Operation Op>
void launch(View<3> v, Index index, const unsigned* rows, unsigned begin, unsigned end, unsigned owned,
            const double* x, double* z, cudaStream_t stream) {
  const auto n = grid(end - begin);
  if (index.column)
    apply<Op, true><<<n, blockSize, 0, stream>>>(v, index, rows, begin, end, owned, x, z);
  else
    apply<Op, false><<<n, blockSize, 0, stream>>>(v, index, rows, begin, end, owned, x, z);
}
}  // namespace flow_rows
