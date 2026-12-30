/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

// Evaluate the same pair of face states for the flux and the implicit
// blocks. Only the vibrational-electronic modes are recomputed by NEMO.
template <unsigned ns, unsigned dim, bool positive>
__global__ void MusclFaces(size_t count, const Edge* edges, const Gas* g, Reconstruction<ns, dim, positive> rec,
                           const double* eve, double* flux, double* jac, bool faceJac) {
  constexpr unsigned nv = ns + 2 + dim, np = nv + 6;
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const Edge& edge = edges[i];
  const size_t l = edge.left, r = edge.right;
  const double factor = rec.Factor(l, r);
  double vl[np], vr[np], el[ns], er[ns];
  const bool firstL = rec.fallback[2 * i], firstR = rec.fallback[2 * i + 1];
  rec.Extrapolate(l, r, firstL ? 0 : factor, vl);
  rec.Extrapolate(r, l, firstR ? 0 : factor, vr);
  for (int s = 0; s < ns; ++s) {
    el[s] = firstL ? eve[ns * l + s] : VibElectronic(*g, g->species[s], vl[ns + 1]).energy;
    er[s] = firstR ? eve[ns * r + s] : VibElectronic(*g, g->species[s], vr[ns + 1]).energy;
  }
  AusmFlux<ns, dim>(edge.normal, vl, vr, el, er, flux + i * nv);
  if (!jac) return;
  const AusmInterface<ns, dim> face(edge.normal, vl, vr);
  auto* block = jac + 2 * i * nv * nv;
  Derivatives<ns, dim> d;
  if (firstL || faceJac) d.Set(*g, vl, el);
  else d.SetExtrapolated(*g, vl);
  FaceJacobian<ns, dim, true>(*g, face, vl, vr, el, er, d, block);
  if (firstR || faceJac) d.Set(*g, vr, er);
  else d.SetExtrapolated(*g, vr);
  FaceJacobian<ns, dim, false>(*g, face, vl, vr, el, er, d, block + nv * nv);
}

// The two edge blocks are dF/dU_left and dF/dU_right. The right row
// negates both of them. No duplicate block CSR or host matrix is needed.
template <unsigned nv>
struct Matrix {
  static constexpr size_t block = nv * nv;
  Connectivity conn;
  const Edge* edges;
  double *edgeJac, *diag, *lu;
  size_t owned;
  const double* remote;

  __device__ void Product(size_t i, const double* x, double* y, int triangle) const {
    if (triangle == 0) {
      const auto* a = diag + i * block;
      for (unsigned k = 0; k < nv; ++k)
        for (unsigned j = 0; j < nv; ++j) y[k] += a[k * nv + j] * x[i * nv + j];
    }
    for (size_t p = conn.offsets[i]; p < conn.offsets[i + 1]; ++p) {
      const int id = conn.incidence[p];
      const size_t e = abs(id) - 1;
      const size_t col = id > 0 ? edges[e].right : edges[e].left;
      if ((triangle < 0 && col >= i) || (triangle > 0 && col <= i)) continue;
      const auto* column = col < owned ? x + col * nv : remote + (col - owned) * nv;
      const double* a = edgeJac + (2 * e + (id > 0)) * block;
      for (unsigned k = 0; k < nv; ++k) {
        double value = 0;
        for (unsigned j = 0; j < nv; ++j) value += a[k * nv + j] * column[j];
        y[k] += id > 0 ? value : -value;
      }
    }
  }
};

template <unsigned ns, unsigned dim>
__global__ void EdgeBlocks(size_t count, const Edge* edges, double* jac, const Gas* g, const double* prim,
                           const double* eve) {
  constexpr unsigned nv = ns + 2 + dim, np = nv + 6;
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const Edge& edge = edges[i];
  const size_t l = edge.left, r = edge.right;
  const double *vl = prim + np * l, *vr = prim + np * r, *el = eve + ns * l, *er = eve + ns * r;
  const AusmInterface<ns, dim> face(edge.normal, vl, vr);
  double* block = jac + 2 * i * nv * nv;
  Derivatives<ns, dim> d;
  d.Set(*g, vl, el);
  FaceJacobian<ns, dim, true>(*g, face, vl, vr, el, er, d, block);
  d.Set(*g, vr, er);
  FaceJacobian<ns, dim, false>(*g, face, vl, vr, el, er, d, block + nv * nv);
}

template <unsigned nv>
__device__ inline void FactorDiagonal(Matrix<nv> mat, size_t i, Options opts, double* diag, int* invalid) {
  constexpr unsigned block = nv * nv;
  if (opts.prec == Prec::ILU || opts.prec == Prec::Identity) return;  // Factored together with the off-diagonal blocks.
  // Reuse the unpivoted dense diagonal factors for all Krylov vectors.
  for (unsigned k = 0; k < nv; ++k) {
    const double pivot = diag[k * nv + k];
    if (pivot == 0 || !isfinite(pivot)) {
      // The error flag is consumed at the end of this step. Leave a defined
      // factor for already queued kernels, never reuse a previous step's LU.
      for (unsigned j = 0; j < block; ++j) mat.lu[i * block + j] = (j % (nv + 1) == 0);
      atomicExch(invalid, 2);
      return;
    }
    for (unsigned r = k + 1; r < nv; ++r) {
      const double mult = diag[r * nv + k] /= pivot;
      for (unsigned j = k + 1; j < nv; ++j) diag[r * nv + j] -= mult * diag[k * nv + j];
    }
  }
  for (unsigned j = 0; j < block; ++j) mat.lu[i * block + j] = diag[j];
}

// Periodic nodes finish their block only after summing both physical
// residual Jacobians. Do not add the artificial mass term twice.
template <unsigned ns, unsigned dim, unsigned nv>
__global__ void FinishPeriodicRows(size_t count, const unsigned* points, const unsigned char* frozen,
                                   Matrix<nv> mat, Options opt, const double* volume, const double* dt,
                                   double* edgeJac, int* invalid, const Gas* gas, const double* prim,
                                   const double* u, const double* eve) {
  const size_t r = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= count) return;
  constexpr unsigned block = nv*nv;
  const size_t i = points[r];
  if (frozen[i]) {
    for (size_t j = mat.conn.offsets[i]; j < mat.conn.offsets[i+1]; ++j) {
      const int id = mat.conn.incidence[j];
      double* a = edgeJac + (size_t(abs(id) - 1)*2 + (id > 0))*block;
      for (unsigned k = 0; k < block; ++k) a[k] = 0.;
    }
  }
  auto* row = mat.diag + i*block;
  for (size_t j = mat.conn.boundaryOffsets[i]; j < mat.conn.boundaryOffsets[i+1]; ++j) {
    const auto& b = mat.conn.boundaries[j];
    if (b.exterior != Boundary::wall) continue;
    const auto* v = prim + i*(nv+6);
    Derivatives<ns,dim> d;
    d.Set(*gas, v, eve+i*ns);
    AddWall<ns,dim>(b.normal, v, u+i*nv, d, gas->mutation || gas->thermal.enabled, row);
  }
  const double delta = volume[i] / (dt ? dt[i] : opt.dt);
  for (unsigned k = 0; k < nv; ++k) row[k*(nv+1)] += delta;
  double diag[block];
  for (unsigned k = 0; k < block; ++k) diag[k] = row[k];
  FactorDiagonal<nv>(mat, i, opt, diag, invalid);
}

template <unsigned ns, unsigned dim>
__global__ void Diagonal(size_t n, Matrix<ns + 2 + dim> mat, const Gas* g, Options opts, const double* volume,
                         const double* dt, const double* u, const double* prim, const double* eve, int* invalid, const int* periodic) {
  constexpr unsigned nv = ns + 2 + dim, block = nv * nv;
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const auto& mesh = mat.conn;
  const auto* v = prim + i * (nv + 6);
  const auto* ev = eve + i * ns;
  Derivatives<ns, dim> d;
  d.Set(*g, v, ev);
  double diag[block]{}, scratch[block]{};
  for (size_t p = mesh.offsets[i]; p < mesh.offsets[i + 1]; ++p) {
    const int id = mesh.incidence[p];
    const auto* a = mat.edgeJac + (size_t(abs(id) - 1) * 2 + (id < 0)) * block;
    for (unsigned j = 0; j < block; ++j) diag[j] += id > 0 ? a[j] : -a[j];
  }
  // Native single-species ARGON has fixed Tve. A single Mutation++
  // molecule can still relax. The VT cap applies to the integrated source.
  if (ns > 1 || g->mutation)
    SourceJacobian<ns, dim>(*g, v, ev, d, opts.frozen, scratch,
                            opts.limitVT && (g->mutation || g->thermal.enabled) ? 1.e6 / volume[i] : -1.);
  for (unsigned j = 0; j < block; ++j) diag[j] -= volume[i] * scratch[j];
  if (opts.axisymmetric) AxisJacobian(ns, mesh.xyz[i * dim + 1], volume[i], u + i * nv, v, d.dp, diag);
  // Physical time belongs to the residual. A strong wall replaces its
  // constrained rows, including this contribution. The pseudo-time term
  // is different: PrepareImplicitIteration adds that one after the BCs.
  if (opts.dualOrder) {
    const double physical = volume[i] * ((opts.dualOrder == 1 ? 1. : 1.5) * (1. / opts.dt));
    for (unsigned k = 0; k < nv; ++k) diag[k * nv + k] += physical;
  }
  for (size_t p = mesh.boundaryOffsets[i]; p < mesh.boundaryOffsets[i + 1]; ++p) {
    const auto& b = mesh.boundaries[p];
    if (b.thermal() || ((opts.viscous || (periodic && periodic[i] >= 0)) && b.exterior == Boundary::wall)) continue;
    if (b.exterior == Boundary::wall) {
      AddWall<ns, dim>(b.normal, v, u + i * nv, d, g->mutation || g->thermal.enabled, diag);
    } else if (mesh.boundaryJac) {
      for (unsigned j = 0; j < block; ++j) diag[j] += mesh.boundaryJac[p * block + j];
    } else {
      Exterior outside;
      const auto* ghost = ExteriorAt<ns, dim>(b, mesh, *g, v, outside);
      const auto* right = ghost ? ghost->prim : v;
      const AusmInterface<ns, dim> face(b.normal, v, right);
      FaceJacobian<ns, dim, true>(*g, face, v, right, ev, ghost ? ghost->eve : ev, d, scratch);
      for (unsigned j = 0; j < block; ++j) diag[j] += scratch[j];
    }
  }
  if (opts.viscous) {
    // Surface diffusion precedes the strongly imposed boundary equations.
    for (int thermal = 0; thermal < 2; ++thermal) {
      for (size_t p = mesh.boundaryOffsets[i]; p < mesh.boundaryOffsets[i + 1]; ++p) {
        const auto& b = mesh.boundaries[p];
        if (b.thermal() != thermal) continue;
        const int start = b.constrained(ns);
        if (start >= 0)
          for (int row = start; row < start + int(dim); ++row)
            for (unsigned j = 0; j < nv; ++j) diag[row * nv + j] = (int(j) == row);
        for (unsigned j = 0; j < block; ++j) diag[j] += mesh.viscBoundaryJac[p * block + j];
      }
    }
    for (size_t p = mesh.boundaryOffsets[i]; p < mesh.boundaryOffsets[i + 1]; ++p) {
      const auto& b = mesh.boundaries[p];
      if (b.exterior == Boundary::wall && (!periodic || periodic[i] < 0)) AddWall<ns, dim>(b.normal, v, u + i * nv, d, g->mutation || g->thermal.enabled, diag);
    }
  }
  if (!periodic || periodic[i] < 0)
    for (unsigned k = 0; k < nv; ++k) diag[k * nv + k] += volume[i] / (dt ? dt[i] : opts.dt);
  for (unsigned j = 0; j < block; ++j) mat.diag[i * block + j] = diag[j];
  if (!periodic || periodic[i] < 0) FactorDiagonal<nv>(mat, i, opts, diag, invalid);
}

template <unsigned nv>
__global__ void Multiply(size_t n, Matrix<nv> mat, const double* x, double* y, const KrylovData* data) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n || data->done) return;
  double result[nv]{};
  mat.Product(i, x, result, 0);
  for (unsigned j = 0; j < nv; ++j) y[i * nv + j] = result[j];
}

// Adjacent threads read adjacent rows of the same dense Jacobian block.
// Each component keeps the scalar product and incident-edge order of Product.
template <unsigned nv>
__global__ void MultiplyRows(size_t size, Matrix<nv> mat, const double* x, double* y, const KrylovData* data) {
  const size_t row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= size || data->done) return;
  const size_t i = row / nv;
  const unsigned k = row % nv;
  const auto* diag = mat.diag + row * nv;
  double result = 0.;
  for (unsigned j = 0; j < nv; ++j) result += diag[j] * x[i * nv + j];
  for (size_t p = mat.conn.offsets[i]; p < mat.conn.offsets[i+1]; ++p) {
    const int id = mat.conn.incidence[p];
    const size_t e = abs(id) - 1;
    const size_t col = id > 0 ? mat.edges[e].right : mat.edges[e].left;
    const auto* column = col < mat.owned ? x + col * nv : mat.remote + (col - mat.owned) * nv;
    const auto* a = mat.edgeJac + ((2 * e + (id > 0)) * nv + k) * nv;
    double value = 0.;
    for (unsigned j = 0; j < nv; ++j) value += a[j] * column[j];
    result += id > 0 ? value : -value;
  }
  y[row] = result;
}

// Natural local numbering. For every edge i < j, level(i) < level(j).
// Traversing the same levels in reverse satisfies all upper dependencies.
struct Levels {
  std::vector<unsigned> offsets, rows;
  explicit Levels(const Mesh& mesh) : rows(mesh.owned) {
    std::vector<unsigned> level(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
      if (!mesh.fillOffsets.empty()) {
        for (size_t p = mesh.fillOffsets[i]; p < mesh.fillOffsets[i + 1]; ++p) {
          const unsigned j = mesh.fillColumns[p];
          if (j < i) level[i] = std::max(level[i], level[j] + 1);
        }
        continue;
      }
      for (size_t p = mesh.offsets[i]; p < mesh.offsets[i + 1]; ++p) {
        const int id = mesh.incidence[p];
        const auto& edge = mesh.edges[abs(id) - 1];
        const unsigned j = id > 0 ? edge.right : edge.left;
        if (j < i) level[i] = std::max(level[i], level[j] + 1);
      }
    }
    offsets.resize(2 + *std::max_element(level.begin(), level.end()));
    for (auto l : level) ++offsets[l + 1];
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    auto cursor = offsets;
    for (unsigned i = 0; i < rows.size(); ++i) rows[cursor[level[i]]++] = i;
  }
};

template <unsigned nv, bool forward>
__global__ void Sweep(Matrix<nv> mat, const unsigned* offsets, const unsigned* rows, unsigned start,
                      unsigned stop, const double* rhs, double* z, const KrylovData* data) {
  if (data->done) return;
  // A series of narrow levels fits in one CTA. Wide levels use a kernel
  // boundary for the grid-wide dependency, never a spin wait.
  for (unsigned iter = start; iter < stop; ++iter) {
    const unsigned l = forward ? iter : stop - 1 - (iter - start);
    const size_t p = size_t(offsets[l]) + blockIdx.x * blockDim.x + threadIdx.x;
    if (p < offsets[l + 1]) {
      const size_t i = rows[p];
      const auto* lu = mat.lu + i * nv * nv;
      double off[nv]{}, b[nv]{};
      mat.Product(i, z, off, forward ? -1 : 1);
      for (unsigned k = 0; k < nv; ++k) {
        if constexpr (forward) {
          b[k] = rhs[i * nv + k];
        } else {
          const auto* diag = mat.diag + i * nv * nv;
          for (unsigned j = 0; j < nv; ++j) b[k] += diag[k * nv + j] * z[i * nv + j];
        }
        b[k] -= off[k];
        for (unsigned j = 0; j < k; ++j) b[k] -= lu[k * nv + j] * b[j];
      }
      for (int k = int(nv) - 1; k >= 0; --k) {
        for (unsigned j = k + 1; j < nv; ++j) b[k] -= lu[k * nv + j] * b[j];
        b[k] /= lu[k * nv + k];
        z[i * nv + k] = b[k];
      }
    }
    __syncthreads();
  }
}

template <unsigned ns, unsigned nv>
__global__ void Update(size_t n, double limit, const KrylovData* data, const double* dx, double* u, Stats* stats,
                       const double* base, double* relaxation, bool coarse) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i == 0) {
    stats->iterations = data->iterations;
    stats->estimated = data->relative;
    stats->checked = data->checkedRelative;
    if (data->failed) stats->invalid = 3;
  }
  if (i >= n || data->failed) return;
  u += i * nv;
  dx += i * nv;
  double mass = 0, delta = 0;
  for (int s = 0; s < ns; ++s) {
    mass += fabs(u[s]);
    delta += fabs(dx[s]);
  }
  const double ratio = fmax(delta / (mass + 1.e-16), fabs(dx[nv - 2]) / (fabs(u[nv - 2]) + 1.e-16));
  double alpha = ratio > limit ? limit / ratio : 1.;
  if (alpha < 1.e-10) alpha = 0;
  if (relaxation) relaxation[i] = alpha;
  if (alpha < 1) atomicAdd(&stats->relaxed, 1u);
  for (unsigned k = 0; k < nv; ++k) u[k] = base[i * nv + k] + alpha * dx[k];
  if (coarse) return;
  for (int s = 0; s < ns; ++s) {
    if (u[s] < 0) {
      u[s] = 1.e-20;  // CNEMOEulerVariable::Cons2PrimVar
      atomicAdd(&stats->clipped, 1u);
    }
  }
}

#include "nemo_ilu.cuh"
#include "nemo_block_solve.cuh"
#include "nemo_linelet.cuh"
#include "nemo_bicgstab.cuh"
#include "nemo_short.cuh"
#include "nemo_gcrodr.cuh"
#include "nemo_newton.cuh"

// Select once at construction, outside the linear solve. Avoid allocating a
// second buffer for the legacy path, and reject typos in comparison runs.
inline bool DeterministicFGMRES() {
  const auto* value = std::getenv("SU2_CUDA_FGMRES_REDUCTION");
  if (!value || std::string(value) == "DETERMINISTIC") return true;
  if (std::string(value) == "ATOMIC") return false;
  throw std::runtime_error("SU2_CUDA_FGMRES_REDUCTION must be DETERMINISTIC or ATOMIC.");
}

template <unsigned ns, unsigned dim>
class Implicit {
  static constexpr unsigned nv = ns + 2 + dim, block = nv * nv;
  const size_t n, ne, size;
  const unsigned krylovGrid;
  Buffer<unsigned> offsets, rows;
  struct Group { unsigned begin, end, grid; };
  std::vector<Group> groups;
  blocksolve::Plan<nv> parallel;
  Buffer<double> jac, diag, lu, basis, directions, increment, h, partials;
  Buffer<KrylovData> data;
  Buffer<BiCGData> bicg;
  Buffer<ShortData> shortData;
  Buffer<KrylovData> innerData;
  Buffer<double> innerWork;
  Buffer<FactorEntry> pattern;
  Buffer<size_t> fillOffsets;
  Buffer<unsigned> lineOffsets, linePoints;
  Buffer<int> lineEdges;
  Buffer<unsigned char> onLine;
  Buffer<double> factors, ghosts;
  std::unique_ptr<Newton> newton;
#ifdef SU2_NEMO_CUSOLVER
  std::unique_ptr<GCRODR> gcrodr;
#endif

  Implicit(const Mesh& mesh, const Options& opt, const Levels& levels)
      : n(mesh.owned), ne(mesh.edges.size()), size(n * nv),
        krylovGrid((size + fgmres::threads - 1) / fgmres::threads),
        offsets(levels.offsets), rows(levels.rows),
        jac(opt.newton.enabled && !opt.newton.assembled ? 0 : ne * 2 * block),
        diag(opt.newton.enabled && !opt.newton.assembled ? 0 : n * block), lu(opt.prec == Prec::Identity ? 0 : n * block),
        basis(size * (opt.linear == Linear::BiCGSTAB ? 4 : opt.window + 1)),
        directions(size * (opt.linear == Linear::BiCGSTAB || opt.linear == Linear::CG ? 2 : opt.window)), increment(size),
        h(opt.window * (opt.window + 1)), partials(DeterministicFGMRES() ? size_t(krylovGrid) * (opt.window + (opt.linear == Linear::GCRODR)) : 0),
        data(1), bicg(opt.linear == Linear::BiCGSTAB || opt.inner == Inner::BiCGSTAB),
        shortData(opt.linear == Linear::CG || opt.linear == Linear::Smoother || opt.inner == Inner::Smoother),
        innerData(!opt.newton.enabled && opt.inner != Inner::None),
        innerWork(opt.newton.enabled ? 0 : size * (opt.inner == Inner::BiCGSTAB ? 7 : opt.inner == Inner::Smoother ? 4 : 0)),
        pattern(FactorPattern(mesh, opt.prec == Prec::ILU)),
        fillOffsets(mesh.fillOffsets), lineOffsets(mesh.lineOffsets), linePoints(mesh.linePoints),
        lineEdges(mesh.lineEdges), onLine(mesh.onLine),
        factors(pattern.bytes / sizeof(FactorEntry) * block), ghosts((mesh.volume.size() - n) * nv) {
    if (opt.newton.enabled) newton = std::make_unique<Newton>(opt,size,nv,krylovGrid,partials.data != nullptr);
    unsigned maxWidth = 0;
    for (unsigned i = 0; i + 1 < levels.offsets.size(); ++i) {
      const auto width = levels.offsets[i + 1] - levels.offsets[i];
      maxWidth = std::max(maxWidth, width);
      const auto grid = (width + threads - 1) / threads;
      if (grid == 1 && !groups.empty() && groups.back().grid == 1)
        groups.back().end = i + 1;
      else
        groups.push_back({i, i + 1, grid});
    }
    if (opt.linear == Linear::GCRODR) {
#ifdef SU2_NEMO_CUSOLVER
      gcrodr = std::make_unique<GCRODR>(size, opt);
#else
      throw std::runtime_error("CUDA NEMO FGCRODR requires CUDA >= 12.8 and cuSOLVER at build time.");
#endif
    }
    parallel.Setup(opt.prec, levels.offsets.size() - 1, maxWidth);
    if (opt.prec == Prec::LUSGS || opt.prec == Prec::ILU)
      std::printf("[CUDA_NEMO] block_solve=%s\n", parallel.Enabled() ? "COOPERATIVE" : "SERIAL");
    const char* method = opt.linear == Linear::GCRODR ? "FGCRODR" : opt.linear == Linear::CG ? "CONJUGATE_GRADIENT" :
                         opt.linear == Linear::Smoother ? "SMOOTHER" : opt.linear == Linear::BiCGSTAB ? "BCGSTAB" :
                         opt.linear == Linear::Restarted ? "RESTARTED_FGMRES" : "FGMRES";
    const char* inner = opt.inner == Inner::BiCGSTAB ? "BCGSTAB" : opt.inner == Inner::Smoother ? "SMOOTHER" : "NONE";
    const auto ilu = "ILU(" + std::to_string(opt.fill) + ") LEVEL";
    const char* prec = opt.prec == Prec::Identity ? "IDENTITY" : opt.prec == Prec::Jacobi ? "JACOBI" :
                       opt.prec == Prec::Linelet ? "LINELET" : opt.prec == Prec::ILU ? ilu.c_str() : "LU_SGS LEVEL";
    if (opt.prec == Prec::Linelet)
      std::printf("[CUDA_NEMO] linelets=%zu points=%zu off_line=%zu\n",
                  mesh.lineOffsets.size() - 1, mesh.linePoints.size(), n - mesh.linePoints.size());
    std::printf("[CUDA_NEMO] %s %s block=%u levels=%zu max_width=%u max_iter=%u true_residual=YES "
                "reduction=%s scratch_bytes=%zu window=%u inner=%s\n", method, prec, nv, levels.offsets.size() - 1,
                maxWidth, opt.steps, partials.data ? "DETERMINISTIC" : "ATOMIC", partials.bytes, opt.window, inner);
  }

 public:
  Implicit(const Mesh& mesh, const Options& opt) : Implicit(mesh, opt, Levels(mesh)) {}

  double* FaceBlocks() { return jac.data; }
  bool ResetAfterStartup() const { return newton && newton->resetCfl; }

  template <class Trial>
  void Solve(Halo& halo, const Periodic& periodic, Connectivity mesh, const Edge* edges, const Gas* g, Options opt, const double* volume, const double* dt,
             double* u, const double* v, const double* eve, const double* rhs, Stats* stats, int* invalid, const double* base,
             double* relaxation, Trial trial) {
    Matrix<nv> mat{mesh, edges, jac.data, diag.data, lu.data, n, ghosts.data};
    const unsigned grid = (n + threads - 1) / threads;
    if (diag.data) {
      Diagonal<ns, dim><<<grid, threads>>>(n, mat, g, opt, volume, dt, u, v, eve, invalid, periodic.index.data);
      if (opt.viscous) WallRows<ns, dim><<<grid, threads>>>(n, mesh, jac.data);
      if (periodic.count) {
        periodic.Apply(halo, diag.data, block, PeriodicMerge::Diagonal);
        FinishPeriodicRows<ns,dim,nv><<<(periodic.count + threads - 1) / threads, threads>>>(
            periodic.count, periodic.points.data, periodic.frozen.data, mat, opt, periodic.volume.data, dt, jac.data, invalid, g, v, u, eve);
      }
      Check(cudaPeekAtLastError(), "implicit assembly");
    }
    KrylovSystem sys{size, basis.data, directions.data, increment.data, h.data, rhs, data.data, nullptr,
                     krylovGrid, opt.window + 1, partials.data};
    FactorView ilu{pattern.data, fillOffsets.data ? fillOffsets.data : mesh.offsets, factors.data};
    LineView line{lineOffsets.data, linePoints.data, lineEdges.data, onLine.data,
                  lineOffsets.data ? lineOffsets.bytes / sizeof(unsigned) - 1 : 0};
    const unsigned lineGrid = (line.count + threads - 1) / threads;
    if (line.count) LineFactor<nv><<<lineGrid, threads>>>(mat, line, invalid);
    if (opt.prec == Prec::ILU) {
      if (parallel.Enabled())
        parallel.Build(mat, ilu, offsets.data, rows.data, invalid);
      else
        for (const auto& group : groups)
          BuildFactors<nv><<<group.grid, threads>>>(mat, ilu, offsets.data, rows.data, group.begin, group.end, invalid);
    }
    // The launch argument is copied by value. Nested solves have
    // independent stop flags but use the same matrix and local factors.
    auto* active = sys.data;
    auto rawPrec = [&](const double* b, double* z) {
      if (opt.prec == Prec::Identity) {
        Check(cudaMemcpyAsync(z, b, size * sizeof(double), cudaMemcpyDeviceToDevice), "identity preconditioner");
      } else if (opt.prec == Prec::Jacobi || opt.prec == Prec::Linelet) {
        Jacobi<nv><<<grid, threads>>>(n, lu.data, b, z, active, line.member);
        if (line.count) ApplyLinelet<nv><<<lineGrid, threads>>>(mat, line, b, z, active);
      } else if (parallel.Enabled()) {
        parallel.Solve(mat, ilu, offsets.data, rows.data, b, z, active,
                       [&]() { halo.Columns(z, ghosts.data, nv, n); });
      } else if (opt.prec == Prec::ILU) {
        for (const auto& group : groups)
          ApplyFactors<nv, true><<<group.grid, threads>>>(mat, ilu, offsets.data, rows.data, group.begin, group.end,
                                                         b, z, active);
        for (auto it = groups.rbegin(); it != groups.rend(); ++it)
          ApplyFactors<nv, false><<<it->grid, threads>>>(mat, ilu, offsets.data, rows.data, it->begin, it->end,
                                                        b, z, active);
      } else {
        for (const auto& group : groups)
          Sweep<nv, true><<<group.grid, threads>>>(mat, offsets.data, rows.data, group.begin, group.end, b, z, active);
        // Like CSysMatrix::ComputeLU_SGSPreconditioner, apply off-rank
        // upper blocks to the neighboring partition's *forward* result.
        halo.Columns(z, ghosts.data, nv, n);
        for (auto it = groups.rbegin(); it != groups.rend(); ++it)
          Sweep<nv, false><<<it->grid, threads>>>(mat, offsets.data, rows.data, it->begin, it->end, b, z, active);
      }
    };
    // The Krylov product always refreshes the halo (including the backward
    // result of LU-SGS). ILU factors and linelets remain partition-local.
    auto product = [&](const double* x, double* y) {
      halo.Columns(x, ghosts.data, nv, n);
      MultiplyRows<nv><<<(size + threads - 1) / threads, threads>>>(size, mat, x, y, active);
    };
    auto prec = [&](const double* b, double* z) {
      if (opt.inner == Inner::None) return rawPrec(b, z);
      auto* buf = innerWork.data;
      auto* work = buf + size;
      const bool bi = opt.inner == Inner::BiCGSTAB;
      active = innerData.data;
      KrylovSystem nested{size, work, work + (bi ? 4 : 2) * size, z, nullptr, buf, active, sys.stream,
                           sys.grid, 2, sys.partials};
      InnerRhs<<<sys.grid, fgmres::threads>>>(size, sys.data, b, buf);
      if (bi)
        SolveBiCG(halo, nested, bicg.data, opt.steps, std::sqrt(opt.tolerance), rawPrec, product);
      else
        SolveShort(halo, nested, shortData.data, std::lround(std::max(2., std::sqrt(double(opt.steps)))),
                   0., opt.omega, false, rawPrec, product, true);
      InnerStatus<<<1,1>>>(active, sys.data);
      active = sys.data;
    };
    if (newton) {
      auto solve = [&](double tol, auto approximate, auto difference) {
#ifdef SU2_NEMO_CUSOLVER
        if (gcrodr) {
          auto outer = opt;
          outer.tolerance = tol;
          gcrodr->Solve(halo,sys,outer,approximate,difference);
          return;
        }
#endif
        SolveFlexible(halo,sys,opt.steps,opt.window,tol,true,approximate,difference);
      };
      newton->Solve(halo,sys,opt,nv,base,u,periodic.Volumes(volume),dt,active,rawPrec,product,trial,solve);
    } else if (opt.linear == Linear::GCRODR) {
#ifdef SU2_NEMO_CUSOLVER
      gcrodr->Solve(halo, sys, opt, prec, product);
#endif
    } else if (opt.linear == Linear::CG || opt.linear == Linear::Smoother) {
      SolveShort(halo, sys, shortData.data, opt.steps, opt.tolerance, opt.omega, opt.linear == Linear::CG, prec, product);
    } else if (opt.linear == Linear::BiCGSTAB) {
      SolveBiCG(halo, sys, bicg.data, opt.steps, opt.tolerance, prec, product);
    } else {
      SolveFlexible(halo,sys,opt.steps,opt.window,opt.tolerance,true,prec,product);
    }
    Update<ns, nv><<<grid, threads>>>(n, opt.maxUpdate, sys.data, sys.increment, u, stats, base, relaxation, opt.coarse);
    Check(cudaGetLastError(), "implicit update");
  }
};
