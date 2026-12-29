/*!
 * \file cuda_overset_mpi_test.cu
 * \brief MPI snapshot regression through the production CUDA Euler device interface.
 * Link with the MPI-enabled solvers_CEulerGPU.cu.o, CUDA runtime and its MPI/optional libraries.
 * Use SU2_CUDA_COMM=HOST or MPI_DIRECT, two or three local ranks and a single visible GPU.
 * This checks the MPI protocol, not inter-device performance or device placement.
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "../SU2_CFD/include/solvers/CEulerGPU.hpp"
#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace su2gpu;
constexpr unsigned nodes = 7, width = 5;
using Field = std::vector<double>;

// Build the reference independently of the local slot mapping and exchange.
// Read every term from the same previous snapshot, including local receiver 2.
Field reference(const Field& old, unsigned size, unsigned stride) {
  Field result = old;
  for (unsigned rank = 0; rank < size; ++rank) {
    const auto* local = old.data() + rank * nodes * stride;
    const auto* next = old.data() + ((rank + 1) % size) * nodes * stride;
    double* out = result.data() + rank * nodes * stride;
    for (unsigned k = 0; k < stride; ++k) {
      out[2 * stride + k] = .75 * next[3 * stride + k] + .25 * local[k];
      out[3 * stride + k] = .50 * local[2 * stride + k] + .50 * next[stride + k];
      out[4 * stride + k] = .50 * local[2 * stride + k] + .50 * local[stride + k];
      out[5 * stride + k] = 1.25 * next[stride + k] - .25 * next[3 * stride + k];
      if (stride == 2)
        for (unsigned i = 2; i <= 5; ++i)
          out[i * stride + k] = std::clamp(out[i * stride + k], k ? 1.e-4 : 1.e-10, k ? 1.e15 : 1.e10);
    }
  }
  return result;
}

void check(unsigned rank, unsigned size, unsigned scalars) {
  Options o{};
  o.mpiComm = MPI_Comm_c2f(MPI_COMM_WORLD);
  o.mpiRank = rank;
  o.devices = size;
  o.overset = o.viscous = true;
  o.points = o.nodes = o.stencil = nodes;
  o.solvePoints = 2;
  o.sa = scalars == 1;
  o.sst = o.sst2003 = scalars == 2;
  o.scalars = scalars;
  o.gamma = 1.4;
  o.mu = .001;
  o.gas = o.cfl = o.pr = o.prt = o.scalarCfl = o.maxTurb = o.forceRef = o.lengthRef = 1.;
  o.kappa = .41;
  o.epsilon = 1.e-16;
  o.dtMax = 0.;  // Explicit solves with frozen SOLVE rows isolate the DCI operator.
  o.residualPerVolume = true;

  Mesh m;
  m.peers.resize(size);
  for (auto& peer : m.peers) peer.sendEnd = peer.recvEnd = {0,0};
  for (unsigned p = 0; p <= size; ++p) m.offsets.push_back(nodes * p);
  m.row.push_back(0);
  m.boundary.resize(nodes + 1);
  for (unsigned i = 0; i < nodes; ++i) {
    m.coord.insert(m.coord.end(), {double(i), 0., 0.});
    if (i) m.incident.push_back(-int(i));
    if (i + 1 < nodes) {
      m.edges.push_back({i, i + 1, {1., 0., 0.}});
      m.incident.push_back(int(i + 1));
    }
    m.row.push_back(m.incident.size());
  }
  o.edges = m.edges.size();
  m.volume.assign(nodes, 1.);
  m.distance.assign(nodes, 1.);
  m.eddy.assign(nodes, .001);
  if (o.sst) m.blend.assign(nodes, 0.);
  auto& plan = m.overset;
  plan.kind = {0,0,2,2,2,2,1};
  plan.receivers = {2,3,4,5};
  plan.offsets = {0,2,4,6,8};
  // The two remote slots are reused across four terms. Deliberately send
  // donor 3 (itself a receptor) first, unrelated to the owned point order.
  plan.sources = {nodes,0, 2,nodes+1, 2,1, nodes+1,nodes};
  plan.weights = {.75,.25, .5,.5, .5,.5, 1.25,-.25};
  plan.remote = 2;
  plan.peers.resize(size);
  plan.peers[(rank + size - 1) % size].send = {3,1};
  plan.peers[(rank + 1) % size].recv = {0,1};

  Field u, t;
  for (unsigned p = 0; p < size; ++p) {
    for (unsigned i = 0; i < nodes; ++i) {
      const double q = double(p * nodes + i + 1) / 128.;
      u.insert(u.end(), {1. + q, .1 - q, q / 3., .02 * q, 4. + q});
      t.push_back(o.sst && i == 3 ? .08 : .01 + .001 * q);
      if (o.sst) t.push_back(i == 3 ? 9. : 1. + q);
    }
  }
  const unsigned start = rank * nodes;
  m.scalar.assign(t.begin() + start * scalars, t.begin() + (start + nodes) * scalars);
  auto solver = MakeEuler(3, m, o, u.data() + start * width);
  if (!solver) throw std::runtime_error("MPI CUDA solver unavailable");

  double error = 0;
  for (unsigned epoch = 0; epoch < 4; ++epoch) {
    Report r{};
    ScalarReport s{};
    Loads loads[3]{};
    double buffet = 0.;
    solver->Step(r, loads, &s, &buffet, false);
    if (r.failed || r.solvePoints != size * o.solvePoints) throw std::runtime_error("Invalid solver report");
    Field flow(nodes * width), residual(flow.size()), dt(nodes), turb(nodes * scalars), rhs(turb.size()),
          eddy(nodes), old(turb.size());
    solver->Download(flow.data(), residual.data(), dt.data(), turb.data(), rhs.data(), eddy.data(),
                     nullptr, nullptr, old.data());
    u = reference(u, size, width);
    t = reference(t, size, scalars);
    const auto compare = [&](const Field& actual, const Field& expected, unsigned stride) {
      for (size_t i = 0; i < actual.size(); ++i) {
        double delta = std::abs(actual[i] - expected[start * stride + i]);
        if (!std::isfinite(delta)) throw std::runtime_error("Non-finite solution");
        error = std::max(error, delta);
      }
    };
    compare(flow, u, width);
    compare(turb, t, scalars);
  }
  MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  if (!rank) std::cout << "MPI overset shared-device unit test " << (o.sa ? "SA" : "SST")
                       << " ranks=" << size << " epochs=4 max_error=" << error
                       << (error <= 1.e-12 ? " PASS" : " FAIL") << std::endl;
  if (error > 1.e-12) throw std::runtime_error("Snapshot mismatch");
}
}  // namespace

int main(int argc, char** argv) {
  const std::string visible = std::getenv("CUDA_VISIBLE_DEVICES") ? std::getenv("CUDA_VISIBLE_DEVICES") : "";
  const std::string mode = std::getenv("SU2_CUDA_COMM") ? std::getenv("SU2_CUDA_COMM") : "";
  if (visible.empty() || visible.find(',') != std::string::npos || (mode != "HOST" && mode != "MPI_DIRECT")) {
    std::cerr << "Set one CUDA_VISIBLE_DEVICES entry and SU2_CUDA_COMM=HOST or MPI_DIRECT\n";
    return 2;
  }
  MPI_Init(&argc, &argv);
  int rank = 0, size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  try {
    if (size != 2 && size != 3) throw std::runtime_error("Use 2 or 3 MPI ranks");
    check(rank, size, 1);
    check(rank, size, 2);
  } catch (const std::exception& e) {
    std::cerr << "rank " << rank << ": " << e.what() << std::endl;
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Finalize();
}
