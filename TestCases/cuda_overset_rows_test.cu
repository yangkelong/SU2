/*!
 * \file cuda_overset_rows_test.cu
 * \brief Overset constraints on the actual device operators, including the AmgX CSR adapter.
 * Build from TestCases with nvcc -std=c++17 -O1 -arch=sm_120 cuda_overset_rows_test.cu -o check_overset
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "../SU2_CFD/src/solvers/CEulerGPU.cu"

namespace su2gpu {
namespace {
// Exercise the adapter even when the external AmgX library is unavailable.
#include "../SU2_CFD/src/solvers/su2_amgx_rows.cuh"

struct Storage {
  std::vector<void*> allocations;
  template <class T>
  T* make(size_t n, T value = {}) {
    T* result = nullptr;
    gpuErrChk(cudaMallocManaged(&result, n * sizeof(T)));
    allocations.push_back(result);
    std::fill_n(result, n, value);
    return result;
  }
  template <class T>
  T* copy(const std::vector<T>& values) {
    auto* result = make<T>(values.size());
    std::copy(values.begin(), values.end(), result);
    return result;
  }
  ~Storage() {
    for (auto* ptr : allocations) gpuErrChk(cudaFree(ptr));
  }
};

void syncRows() {
  gpuErrChk(cudaPeekAtLastError());
  gpuErrChk(cudaDeviceSynchronize());
}

void expect(double actual, double expected, const char* stage) {
  if (!std::isfinite(actual) || std::abs(actual - expected) > 1.e-12)
    throw std::runtime_error(std::string(stage) + ": got " + std::to_string(actual) +
                             ", expected " + std::to_string(expected));
}

// Both orientations of an active/receiver edge and a hole separated by two
// receiver layers. Every surviving off-diagonal maps a receiver column to a
// solve row, so A=I+N with N^2=0. Every triangular scheme below should deliver
// (I-N)x exactly, even with permutations. Nonzero test values on frozen rows
// distinguish row constraints from accidentally zeroing the opposite column.
template <int D, int K>
void checkOperators() {
  constexpr unsigned n = 6, B = K * K, size = n * K;
  constexpr bool flow = K == D + 2;
  Mesh m;
  m.edges = {{0, 1, {1}}, {4, 5, {1}}, {1, 3, {1}}, {3, 2, {1}}, {4, 3, {1}}};
  m.coord.resize(n * D);
  m.row.push_back(0);
  for (unsigned i = 0; i < n; ++i) {
    m.coord[i * D] = i;
    for (int a = 0; a < int(m.edges.size()); ++a) {
      if (m.edges[a].left == i) m.incident.push_back(a + 1);
      if (m.edges[a].right == i) m.incident.push_back(-a - 1);
    }
    m.row.push_back(m.incident.size());
  }
  Storage b;
  View<D> v{};
  v.overset = b.copy<unsigned char>({0, 2, 1, 2, 3, 0});
  v.edges = b.copy(m.edges);
  v.incident = b.copy(m.incident);
  v.row = b.copy(m.row);
  v.boundary = b.make<unsigned>(n + 1);
  v.report = b.make<Report>(1);
  v.krylov = b.make<KrylovData>(1);
  v.diagonal = b.make<double>(n * B);
  v.inverse = b.make<double>(n * B);
  v.left = b.make<double>(m.incident.size() * B);
  v.right = b.make<double>(m.edges.size() * B);
  auto* x = b.make<double>(size);
  auto* z = b.make<double>(size, -1.);
  auto* work = b.make<double>(size);
  auto* forward = b.make<double>(size);
  for (unsigned j = 0; j < size; ++j) {
    x[j] = j + 1;
    v.inverse[j * K + j % K] = v.diagonal[j * K + j % K] = 1.;
  }
  for (unsigned a = 0; a < m.incident.size(); ++a)
    for (int k = 0; k < K; ++k) {
      v.left[a * B + k * K + k] = .25;
      if (a < m.edges.size()) v.right[a * B + k * K + k] = .5;
    }

  auto coupling = [](unsigned i) {
    if (i == 0) return flow ? .5 : .25;
    if (i == 5) return flow ? -.25 : .25;
    return 0.;
  };
  auto check = [&](const char* name, double sign = -1.) {
    syncRows();
    expect(v.report->failed, 0, name);
    for (unsigned i = 0; i < n; ++i)
      for (int k = 0; k < K; ++k) {
        const unsigned j = i == 0 ? 1 : 4;
        expect(z[i * K + k], x[i * K + k] + sign * coupling(i) * x[j * K + k], name);
      }
    std::fill_n(z, size, -1.);
  };

  const auto* rows = b.copy<unsigned>({2, 5, 1, 4, 3, 0});
  if constexpr (flow)
    applyMatrix<<<1, threads>>>(n, v, x, z, rows);
  else
    applyTurbulence<K><<<1, threads>>>(n, v, x, z, rows);
  check("SpMV", 1.);

  precondition<K><<<1, threads>>>(n, v, x, z);
  check("block Jacobi", 0.);
  const auto* initialMask = v.overset;
  v.overset = nullptr;
  if constexpr (flow)
    multiplyFlow(n, v, x, z, nullptr);
  else
    applyTurbulence<K><<<1, threads>>>(n, v, x, z);
  syncRows();
  // 2 is now an ordinary row with one edge directed from 3 to 2.
  for (int k = 0; k < K; ++k)
    expect(z[2 * K + k], x[2 * K + k] + (flow ? -.25 : .25) * x[3 * K + k], "ordinary mesh");
  v.overset = initialMask;

  LuSgsLevelPattern levels(m, n);
  LuSgsLevelView lv{b.copy(levels.forward), b.copy(levels.backward), n};
  auto sweep = [&](const std::vector<unsigned>& offsets, auto launch) {
    for (size_t l = 1; l < offsets.size(); ++l) launch(offsets[l - 1], offsets[l]);
  };
  sweep(levels.forwardOffsets, [&](unsigned p, unsigned q) {
    solveLUSGS<K, true><<<1, threads>>>(v, lv, p, q, x, z);
  });
  sweep(levels.backwardOffsets, [&](unsigned p, unsigned q) {
    solveLUSGS<K, false><<<1, threads>>>(v, lv, p, q, x, z);
  });
  check("level");
  if constexpr (K == 5) {
    using namespace flow_rows;
    auto* col = b.make<unsigned>(m.incident.size());
    auto* split = b.make<unsigned>(n);
    buildIndex<<<1, threads>>>(v, n, col, split);
    for (const Index index : {Index{}, Index{col, split}}) {
      multiplyFlow(n, v, x, z, nullptr, rows, index);
      check("cooperative SpMV", 1.);
      sweep(levels.forwardOffsets, [&](unsigned p, unsigned q) {
        launch<Operation::Forward>(v, index, lv.forward, p, q, n, x, z, nullptr);
      });
      sweep(levels.backwardOffsets, [&](unsigned p, unsigned q) {
        launch<Operation::Backward>(v, index, lv.backward, p, q, n, x, z, nullptr);
      });
      check("cooperative level");
    }
  }

  IluPattern colors(m, n);
  LuSgsColorView cv{b.copy(colors.order), b.copy(colors.row), b.copy(colors.split), b.copy(colors.entry)};
  sweep(colors.offsets, [&](unsigned p, unsigned q) { solveLUSGS<K, true><<<1, threads>>>(v, cv, p, q, x, z); });
  for (size_t l = colors.offsets.size() - 1; l > 0; --l)
    solveLUSGS<K, false><<<1, threads>>>(v, cv, colors.offsets[l - 1], colors.offsets[l], x, z);
  check("multicolor");

  solveLUSGSJacobi<K>(v, n, 3, x, z, forward, work, threads, nullptr);
  check("Jacobi triangles");
  LuSgsRasPattern ras(m, n, 4);
  LuSgsRasView rv{b.copy(ras.domainOffsets), b.copy(ras.points), b.copy(ras.order),
                  b.copy(ras.row), b.copy(ras.split), b.copy(ras.entry)};
  for (unsigned d = 0; d < ras.domains; ++d) {
    const auto& offsets = ras.colors[d];
    const auto base = ras.domainOffsets[d];
    sweep(offsets, [&](unsigned p, unsigned q) {
      solveLUSGS<K, true><<<1, threads>>>(v, rv, d, base + p, base + q, x, work);
    });
    for (size_t l = offsets.size() - 1; l > 0; --l)
      solveLUSGS<K, false><<<1, threads>>>(v, rv, d, base + offsets[l - 1], base + offsets[l], x, work);
    restrictLUSGS<K><<<1, threads>>>(v, rv, d, ras.coreOffsets[d + 1] - ras.coreOffsets[d], work, z);
  }
  check("RAS");
  LuSgsLinePattern<D> lines(m, n);
  LuSgsLineView line{b.copy(lines.offsets), b.copy(lines.rows), b.copy(lines.rowLine),
                     b.copy(lines.forward), b.copy(lines.backward), n};
  buildLUSGSLine<K><<<1, threads>>>(v, line, lines.lines());
  sweep(lines.forwardOffsets, [&](unsigned p, unsigned q) {
    solveLUSGSLine<K, true><<<1, threads>>>(v, line, p, q, x, z, work);
  });
  sweep(lines.backwardOffsets, [&](unsigned p, unsigned q) {
    solveLUSGSLine<K, false><<<1, threads>>>(v, line, p, q, x, z, work);
  });
  check("line");
  IluView ilu{cv.order, cv.row, cv.split, cv.entry, b.make<double>(colors.entry.size() * B)};
  sweep(colors.offsets, [&](unsigned p, unsigned q) { factorILU<K><<<1, threads>>>(v, ilu, p, q); });
  sweep(colors.offsets, [&](unsigned p, unsigned q) { solveILU<K, true><<<1, threads>>>(v, ilu, p, q, x, z); });
  for (size_t l = colors.offsets.size() - 1; l > 0; --l)
    solveILU<K, false><<<1, threads>>>(v, ilu, colors.offsets[l - 1], colors.offsets[l], x, z);
  check("ILU(0)");

  auto* packed = b.make<double>((n + m.incident.size()) * B, -1.);
  std::copy_n(x, size, z);
  packAmgx<K><<<1, threads>>>(n, v, packed);
  constrainAmgxIncrement<K><<<1, threads>>>(n, v.overset, z);
  syncRows();
  for (unsigned i = 0; i < n; ++i) {
    for (int k = 0; k < K; ++k) expect(z[i*K+k], v.overset[i] ? 0. : x[i*K+k], "AmgX projection");
    for (unsigned a = i + m.row[i]; a <= i + m.row[i + 1]; ++a) {
      const double scale = a == i + m.row[i] ? 1. : coupling(i);
      for (unsigned j = 0; j < B; ++j)
        expect(packed[a * B + j], j % (K + 1) ? 0. : scale, "AmgX block CSR");
    }
  }
  std::cout << "Checked D=" << D << ", K=" << K << " operator, preconditioners and AmgX adapter\n";
}

// Exercise the cold-start fields on a hole, an interior receptor and an
// adiabatic receptor. Each has one local face. A physical-flux call on an
// artificial face would write v.far, while Green-Gauss must see its normal.
template <int D, bool Implicit>
void checkFrozenState() {
  constexpr int N = D + 2, n = 3;
  Storage b;
  View<D> v{};
  Options o{};
  o.overset = o.sst = true;
  o.nodes = o.stencil = o.points = o.faces = n;
  o.scalars = 2;
  o.cfl = 1.;
  o.dtMax = 10.;
  o.steps = Implicit ? 1 : 0;
  o.gamma = 1.4;
  o.gas = 1.;
  o.epsilon = 1.e-14;
  o.mu = .075;
  v.overset = b.copy<unsigned char>({1, 2, 3});
  v.row = b.make<unsigned>(n + 1);
  v.boundary = b.copy<unsigned>({0, 1, 2, 3});
  auto* faces = b.make<Face>(n);
  v.faces = faces;
  for (int i = 0; i < n; ++i) {
    faces[i].kind = i == 2 ? Boundary::HeatFlux : Boundary::Overset;
    faces[i].wall = faces[i].noSlip = i == 2;
    faces[i].node = i;
    faces[i].oversetSpacing = 2.;
    faces[i].normal[0] = 1.;
  }
  v.report = b.make<Report>(1);
  v.volume = v.fullVolume = b.make<double>(n, 3.);
  v.state = b.make<State<D>>(n);
  v.far = b.make<State<D>>(n);
  v.solution = b.make<double>(n * N);
  v.scalar = b.make<double>(n * 2);
  v.flowTurb = b.make<double>(n * 2);
  v.residual = b.make<double>(n * N, -1.);
  v.scalarRes = b.make<double>(n * 2, -1.);
  v.increment = b.make<double>(n * N, -1.);
  v.diagonal = b.make<double>(n * N * N, -1.);
  v.inverse = b.make<double>(n * N * N, -1.);
  v.dt = b.make<double>(n);
  v.rawDt = b.make<double>(n);
  v.eddy = b.make<double>(n);
  v.distance = b.make<double>(n, 1.);
  v.grad = b.make<double>(n * D * (D + 3));
  v.blend = b.make<double>(n);
  InitialState initial{};
  initial.flow[0] = initial.flow[1] = 1.;
  initial.flow[N - 1] = 5.;
  initial.scalar[0] = .25;
  initial.scalar[1] = 4.;
  initializeUniform<<<1, threads>>>(o, v, initial);
  initialize<<<1, threads>>>(o, v);
  initializeWallSpacing<<<1, threads>>>(o, v, faces);
  gradients<<<1, threads>>>(o, v, D + 3);
  assemble<D, Implicit, FluxScheme::Roe><<<1, threads>>>(o, v);
  syncRows();

  auto checkRow = [&](int width, double* rhs) {
    for (int i = 0; i < n * width; ++i) {
      expect(rhs[i], 0., "frozen RHS");
      if constexpr (Implicit) {
        expect(v.increment[i], 0., "frozen initial guess");
        for (int k = 0; k < width; ++k) {
          expect(v.diagonal[i * width + k], i % width == k, "identity row");
          expect(v.inverse[i * width + k], i % width == k, "identity inverse");
        }
      }
    }
    // A spurious algebraic correction must never advance a frozen point.
    std::fill_n(Implicit ? v.increment : rhs, n * width, 1.);
  };
  checkRow(N, v.residual);
  for (int i = 0; i < n; ++i) {
    expect(v.far[i].rho, 0., "artificial face flux");
    expect(v.grad[i * D * (D + 3)], -1. / 3., "boundary closure");
    expect(v.rawDt[i], 3. / (1. + v.state[i].a), "time step");
  }
  advance<D, Implicit><<<1, threads>>>(o, v);
  assembleTurbulence<2><<<1, threads>>>(o, v);
  syncRows();
  checkRow(2, v.scalarRes);
  updateTurbulence<2><<<1, threads>>>(o, v);
  blendSST<<<1, threads>>>(o, v);
  syncRows();
  expect(v.report->failed, 0., "admissible startup");
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < N; ++k) expect(v.solution[i*N+k], initial.flow[k], "frozen flow");
    expect(v.scalar[2*i], i == 2 ? 0. : .25, "frozen k");
    expect(v.scalar[2*i + 1], i == 2 ? 15. : 4., "local omega");
  }
  expect(v.blend[2], 1., "wall F1");
  // With no off-wall neighbor, geometric Y+ uses 2V/area = 6. The local
  // overset edge used for omega above must not change this length.
  expect(faces[2].spacing, 6., "geometric wall spacing");
  auto* units = b.make<double>(1, 2.);
  faces[2].oversetSpacing = 0.;
  scaleWallUnits<<<1, threads>>>(faces, n, n, units);
  updateTurbulence<2><<<1, threads>>>(o, v);
  syncRows();
  expect(units[0], 12., "geometric Y+");
  expect(v.scalar[5], 60. / 36., "omega spacing fallback");
}

// Fixed inflow, exact cut plane, hole, receptor, wall and unowned halo.
// Only point 0 accepts the freestream value. Its edge to the ghost must
// disappear from the implicit row while that ghost remains read-only.
template <int D, int K, bool Implicit>
void checkFixedTurbulence() {
  constexpr int n = 6;
  Storage b;
  View<D> v{};
  Options o{};
  o.overset = o.fixedTurb = true;
  o.fixedTurbDirection[1] = 1.;
  o.fixedTurbThreshold = .5;
  o.nodes = o.stencil = n;
  o.points = n - 1;
  o.sa = K == 1;
  o.sst = K == 2;
  o.steps = Implicit;
  o.scalars = K;
  o.scalarCfl = o.maxTurb = 1.;
  o.mu = .075;
  o.epsilon = 1.e-14;
  o.scalarInf[0] = 4.;
  o.scalarInf[1] = 5.;
  v.overset = b.copy<unsigned char>({0, 0, 1, 2, 0, 0});
  v.coord = b.make<double>(n * D);
  v.coord[D + 1] = .5;
  v.coord[5 * D] = 1.;
  v.row = b.copy<unsigned>({0, 1, 1, 1, 1, 1, 2});
  v.incident = b.copy<int>({1, -1});
  v.edges = b.copy<Edge>({{0, 5, {1}}});
  v.left = b.make<double>(2 * K * K, -1.);
  v.boundary = b.copy<unsigned>({0, 0, 1, 1, 1, 2, 2});
  auto* faces = b.make<Face>(2);
  v.faces = faces;
  faces[0].kind = Boundary::Far;
  faces[0].normal[0] = 1.;
  faces[1].kind = Boundary::HeatFlux;
  faces[1].wall = faces[1].noSlip = true;
  faces[1].spacing = 2.;
  State<D> state{};
  state.rho = 1.;
  state.vel[0] = -1.;
  v.state = b.make<State<D>>(n, state);
  v.far = b.make<State<D>>(2, state);
  v.report = b.make<Report>(1);
  v.scalar = b.make<double>(n * K, 2.);
  v.flowTurb = b.make<double>(n * K);
  v.scalarRes = b.make<double>(n * K, -1.);
  v.increment = b.make<double>(n * K);
  v.diagonal = b.make<double>(n * K * K);
  v.inverse = b.make<double>(n * K * K);
  v.eddy = b.make<double>(n);
  v.blend = b.make<double>(n);
  v.grad = b.make<double>(n * D * (D + 1 + K));
  v.distance = b.make<double>(n);
  v.volume = v.fullVolume = b.make<double>(n, 3.);
  v.dt = b.make<double>(n, 1.);
  assembleTurbulence<K><<<1, threads>>>(o, v);
  syncRows();
  for (int k = 0; k < K; ++k) {
    expect(v.scalarRes[k], 0., "fixed RHS");
    expect(v.scalarRes[K + k], Implicit ? -2. : 2., "strict cut plane");
    expect(v.scalarRes[5 * K + k], -1., "ghost RHS");
    if constexpr (Implicit) {
      expect(v.diagonal[k * K + k], 4., "fixed identity plus pseudo-time");
      for (int j = 0; j < K; ++j) expect(v.left[k * K + j], 0., "fixed off-diagonal");
    }
    v.scalarRes[K + k] = 0.;
    (Implicit ? v.increment : v.scalarRes)[k] = 1.;
  }
  updateTurbulence<K><<<1, threads>>>(o, v);
  syncRows();
  expect(v.report->failed, 0., "fixed state");
  for (int k = 0; k < K; ++k) {
    expect(v.scalar[k], o.scalarInf[k], "fixed solution");
    for (int i : {1, 2, 3, 5}) expect(v.scalar[i * K + k], 2., "unmodified solution");
    expect(v.scalar[4 * K + k], k ? 15. : (K == 1 ? o.epsilon : 1.e-10), "strong wall precedence");
  }
}

void runRows() {
  checkOperators<2, 4>();
  checkOperators<3, 5>();
  checkOperators<2, 1>();
  checkOperators<3, 1>();
  checkOperators<2, 2>();
  checkOperators<3, 2>();
  checkFrozenState<2, false>();
  checkFrozenState<2, true>();
  checkFrozenState<3, false>();
  checkFrozenState<3, true>();
  checkFixedTurbulence<2, 1, false>();
  checkFixedTurbulence<2, 2, true>();
  checkFixedTurbulence<3, 1, true>();
  checkFixedTurbulence<3, 2, false>();
}
}  // namespace
}  // namespace su2gpu

int main() {
  su2gpu::runRows();
  std::cout << "Overset matrix rows, frozen states and wall receivers passed.\n";
}
