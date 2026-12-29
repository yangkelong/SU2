/*!
 * \file su2_partition.cuh
 * \brief Single-process and MPI multi-device domain decomposition for compressible flow.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

/*--- K = 0 transfers the conservative state, K = -1 transfers turbulence
 * variables and eddy viscosity, K > 0 transfers a block Krylov direction.
 * Periodic faces exchange flow rows (-2), solved states (-3), turbulence
 * rows (-4) and solved turbulence variables (-5) only for paired points.
 * K = -6 sends only the Ducros maximum to immediate neighbors.
 * K = -7/-8 exchange flow/turbulence overset snapshots on a separate graph. ---*/
template <int K, bool Pack, int D>
__global__ void exchangeFields(unsigned count, const unsigned* indices, View<D> v, double* buffer, Options o) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const size_t j = indices[i];
  if constexpr (K == -7 || K == -8) {
    const unsigned width = K == -7 ? D+2 : o.scalars;
    auto* field = K == -7 ? v.solution : v.scalar;
    for (unsigned k = 0; k < width; ++k) {
      if constexpr (Pack) buffer[i*width+k] = field[j*width+k];
      else v.remoteDonors[j*width+k] = buffer[i*width+k];
    }
  } else if constexpr (K > 0) {
    auto* values = buffer;
    for (int k = 0; k < K; ++k) {
      if constexpr (Pack) values[i * K + k] = v.localZ[j * K + k];
      else v.localZ[j * K + k] = values[i * K + k];
    }
  } else if constexpr (K == -6) {
    if constexpr (Pack) buffer[i] = v.sensor[j];
    else v.sensor[j] = buffer[i];
  } else if constexpr (K == -4) {
    const auto n = o.scalars;
    auto* values = buffer + i * (n + (o.steps ? n * n : 0));
    for (unsigned k = 0; k < n; ++k) {
      if constexpr (Pack) values[k] = v.scalarRes[j * n + k];
      else v.scalarRes[j * n + k] = values[k];
    }
    if (o.steps) {
      for (unsigned k = 0; k < n * n; ++k) {
        if constexpr (Pack) values[n + k] = v.diagonal[j * n * n + k];
        else v.diagonal[j * n * n + k] = values[n + k];
      }
    }
  } else if constexpr (K == -2 || K == -3) {
    constexpr int N = D + 2;
    const unsigned width = K == -3 ? N : N + 1 + (v.diagonal ? N * N : 0);
    auto* values = buffer + i * width;
    double* field = K == -3 ? v.solution : v.residual;
    for (int k = 0; k < N; ++k) {
      if constexpr (Pack) values[k] = field[j * N + k];
      else field[j * N + k] = values[k];
    }
    if constexpr (K == -2) {
      if constexpr (Pack) values[N] = v.dt[j];
      else v.dt[j] = values[N];
      if (v.diagonal) {
        for (int k = 0; k < N * N; ++k) {
          if constexpr (Pack) values[N + 1 + k] = v.diagonal[j * N * N + k];
          else v.diagonal[j * N * N + k] = values[N + 1 + k];
        }
      }
    }
  } else {
    // Both rings already have storage for the conservative state. Rebuild
    // primitives at the receiver, including the new k after an SST update.
    constexpr int N = D + 2;
    double* field = K == 0 ? v.solution + j * N : v.scalar + j * o.scalars;
    const unsigned count = K == 0 ? N : o.scalars;
    auto* values = buffer + i * (K == 0 ? N : count + 1);
    for (unsigned k = 0; k < count; ++k) {
      if constexpr (Pack) values[k] = field[k];
      else field[k] = values[k];
    }
    if constexpr (K == -1 || K == -5) {
      if constexpr (Pack) values[count] = v.eddy[j];
      else v.eddy[j] = values[count];
    }
    if constexpr (!Pack) {
      if (K == 0 || (K == -1 && o.sst))
        primitive(v.solution + j * N, o, v.state[j], v.report, o.sst ? v.scalar[2 * j] : 0);
    }
  }
}

/*--- The first device combines extensive quantities. Finish aerodynamic
 * ratios only once, after summing all wall and pressure contributions. ---*/
template <int D>
__global__ void combinePartitions(Options o, const Report* reports, const Loads* parts, const double* sensors,
                                  Report* report, Loads* loads, double* buffet, const ScalarReport* stats, ScalarReport* extra,
                                  const unsigned* offsets = nullptr) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned width = o.monitors + 1, count = width * (o.viscous ? 3 : 1);
  if (i >= count) return;
  Loads total{};
  double sensor = 0;
  for (unsigned p = 0; p < o.devices; ++p) {
    const auto& a = parts[p * count + i];
    for (int d = 0; d < 3; ++d) {
      total.force[d] += a.force[d];
      total.moment[d] += a.moment[d];
      total.center[d] += a.center[d];
    }
    if (o.viscous && i < width) sensor += sensors[p * width + i];
  }
  loads[i] = total;
  if (o.viscous && i < width) buffet[i] = sensor;
  if (i) return;
  Report r{};
  r.dtMin = 1e30;
  r.linearSteps = reports[0].linearSteps;
  r.linearResidual = reports[0].linearResidual;
  r.cflLinearResidual = reports[0].cflLinearResidual;
  ScalarReport scalar{};
  for (unsigned p = 0; p < o.devices; ++p) {
    const auto& a = reports[p];
    const unsigned begin = offsets ? offsets[p] : size_t(o.points) * p / o.devices;
    r.dtMin = fmin(r.dtMin, a.dtMin);
    r.dtMax = fmax(r.dtMax, a.dtMax);
    r.failed |= a.failed;
    // The report carries the count of owned SOLVE points. A partition made
    // entirely of holes and receptors participates in communication only.
    if (!a.solvePoints) continue;
    const bool first = !r.solvePoints;
    r.solvePoints += a.solvePoints;
    for (unsigned k = 0; k < o.scalars; ++k) {
      const auto& b = stats[p];
      if (o.residualPerVolume && (o.sa || o.sst)) scalar.volumeSquares[k] += b.volumeSquares[k];
      scalar.rms[k] += a.solvePoints * b.rms[k] * b.rms[k];
      if (first || b.maximum[k] > scalar.maximum[k]) {
        scalar.maximum[k] = b.maximum[k];
        scalar.location[k] = begin + b.location[k];
      }
    }
    for (int k = 0; k < D + 2; ++k) {
      if (o.residualPerVolume) r.volumeSquares[k] += a.volumeSquares[k];
      r.rms[k] += a.solvePoints * a.rms[k] * a.rms[k];
      if (first || a.maximum[k] > r.maximum[k]) {
        r.maximum[k] = a.maximum[k];
        r.location[k] = begin + a.location[k];
      }
    }
  }
  if (!r.solvePoints) r.failed = 1;
  const double floor = o.overset ? o.epsilon * o.epsilon : 0.0;
  for (int k = 0; k < D + 2; ++k) {
    r.rms[k] = fmax(floor, sqrt(r.rms[k] / r.solvePoints));
    r.maximum[k] = fmax(floor, r.maximum[k]);
  }
  *report = r;
  if (o.scalars) {
    for (unsigned k = 0; k < o.scalars; ++k) {
      scalar.rms[k] = fmax(floor, sqrt(scalar.rms[k] / r.solvePoints));
      scalar.maximum[k] = fmax(floor, scalar.maximum[k]);
    }
    scalar.linearSteps = stats[0].linearSteps;
    scalar.linearResidual = stats[0].linearResidual;
    scalar.cflLinearResidual = stats[0].cflLinearResidual;
    *extra = scalar;
  }
}

/*--- Sum in the same order on all devices, even for non-associative
 * floating-point addition. This keeps all termination decisions identical. ---*/
template <bool Ranges>
__global__ void reducePeerScalars(unsigned count, unsigned devices, unsigned self, const double* inbox, double* field,
                                   unsigned stride = KrylovData::maxSteps) {
  const unsigned k = threadIdx.x;
  if (k >= count) return;
  double value = Ranges ? field[k] : 0.0;
  for (unsigned q = 0; q < devices; ++q) {
    const double x = q == self ? field[k] : inbox[q * stride + k];
    if constexpr (Ranges)
      value = k % 2 ? fmax(value, x) : fmin(value, x);
    else
      value += x;
  }
  field[k] = value;
}

#ifdef SU2_CUDA_MPI
#include "su2_mpi_transport.cuh"
#ifdef SU2_CUDA_AMGX
#include "su2_amgx.cuh"
#endif
#endif

template <int D>
class PartitionedEuler final : public DeviceEuler {
  static constexpr int N = D + 2;
  using Solver = ResidentEuler<D>;
  Options global;
#ifdef SU2_CUDA_MPI
  std::unique_ptr<MpiTransport> mpi;
#ifdef SU2_CUDA_AMGX
  std::unique_ptr<AmgxResources> amgx;
  std::unique_ptr<AmgxMatrix> flowMatrix, turbMatrix;
  double* norms = nullptr;
#endif
#endif
  std::vector<unsigned> order;  // partition position -> original SU2 point
  std::vector<std::unique_ptr<Solver>> partitions;
  struct Exchange {
    unsigned source, dest, count, adjacent, paired;
    std::vector<unsigned> pairBegin;
    unsigned *send, *receive;
    double *outgoing, *incoming;
  };
  std::vector<Exchange> transfers, donorTransfers;
  Report* reports;
  ScalarReport* stats = nullptr;
  static constexpr unsigned pitch = KrylovData::maxSteps;
  struct Link {
    cudaStream_t comm{};
    cudaEvent_t ready{}, sent{}, consumed{}, reduced{};
    std::vector<unsigned> enabled;
    double* inbox = nullptr;
    unsigned* rows = nullptr;
    unsigned inner = 0, firstRing = 0;
  };
  std::vector<Link> links;
  unsigned phase = 0;
  Loads* loads;
  double* sensors = nullptr;
  int originalDevice = 0;

  unsigned begin(unsigned p) const { return size_t(global.points) * p / global.devices; }

  /*--- Gather owned nodes before appending ghosts. Only the
   * owner advances a node. A cut edge is evaluated by each incident owner.
   * Second-ring ghosts provide the first-ring gradient and limiter stencil. ---*/
  void partition(unsigned p, const Mesh& mesh, const double* solution, std::vector<unsigned>& ids, OversetPlan* plan) {
    gpuErrChk(cudaSetDevice(p));
    Options o = global;
    o.points = begin(p + 1) - begin(p);
    Mesh local;
    local.deviceWall = mesh.deviceWall;
    const size_t reserve = size_t(global.edges) / global.devices * 11 / 10;
    local.edges.reserve(reserve);
    local.incident.reserve(2 * reserve);
    local.row.reserve(o.points + 1);
    local.boundary.reserve(o.points + 1);
    ids.reserve(o.points + o.points / 8);
    std::vector<int> edgeMap(global.edges, -1);
    std::vector<unsigned> pointMap(global.points, std::numeric_limits<unsigned>::max());
    auto index = [&](unsigned i) {
      if (pointMap[i] == std::numeric_limits<unsigned>::max()) {
        pointMap[i] = ids.size();
        ids.push_back(i);
      }
      return pointMap[i];
    };
    for (unsigned i = begin(p); i < begin(p + 1); ++i) index(order[i]);
    local.row.push_back(0);
    local.boundary.push_back(0);
    o.stencil = o.points;
    for (unsigned i = 0; i < o.stencil; ++i) {
      const auto node = ids[i];
      for (unsigned a = mesh.row[node]; a < mesh.row[node + 1]; ++a) {
        const int signedEdge = mesh.incident[a];
        const unsigned e = abs(signedEdge) - 1;
        if (edgeMap[e] < 0) {
          Edge edge = mesh.edges[e];
          edge.left = index(edge.left);
          edge.right = index(edge.right);
          edgeMap[e] = local.edges.size();
          local.edges.push_back(edge);
        }
        local.incident.push_back((signedEdge > 0 ? 1 : -1) * (edgeMap[e] + 1));
      }
      local.row.push_back(local.incident.size());
      for (unsigned a = mesh.boundary[node]; a < mesh.boundary[node + 1]; ++a) {
        Face face = mesh.faces[a];
        face.node = i;
        if (i >= o.points) face.monitor = -1;
        if ((i < o.points && face.kind == Boundary::Temperature) || face.kind == Boundary::Periodic)
          face.neighbor = index(face.neighbor);
        local.faces.push_back(face);
        if (!mesh.mixsur.empty()) local.mixsur.push_back(mesh.mixsur[a]);
      }
      local.boundary.push_back(local.faces.size());
      if (i + 1 == o.points) {
        o.edges = local.edges.size();
        links[p].firstRing = ids.size();
        // Periodic gradients and dissipation need both half volumes and both
        // edge neighborhoods. Add reciprocal donors before ring two.
        if ((o.viscous || o.muscl || !mesh.physical.empty()) && o.periodic) {
          for (unsigned g = o.points; g < ids.size(); ++g) {
            const auto j = ids[g];
            for (unsigned a = mesh.boundary[j]; a < mesh.boundary[j + 1]; ++a)
              if (mesh.faces[a].kind == Boundary::Periodic) index(mesh.faces[a].neighbor);
          }
        }
        if (o.viscous || o.muscl || !mesh.physical.empty()) o.stencil = ids.size();
      }
    }
    o.nodes = ids.size();
    o.faces = local.faces.size();
    std::vector<double> state(size_t(o.nodes) * N);
    for (size_t i = 0; i < ids.size(); ++i) {
      const size_t j = ids[i];
      local.volume.push_back(mesh.volume[j]);
      if (o.periodic) local.fullVolume.push_back(mesh.fullVolume[j]);
      if (!mesh.physical.empty()) local.physical.push_back(mesh.physical[j]);
      if (o.periodic) local.periodicNode.push_back(mesh.periodicNode[j]);
      if (!mesh.distance.empty()) local.distance.push_back(mesh.distance[j]);
      if (!mesh.sharp.empty()) local.sharp.push_back(mesh.sharp[j]);
      if (!mesh.maxLength.empty()) local.maxLength.push_back(mesh.maxLength[j]);
      if (o.scalars) {
        if (!mesh.eddy.empty()) local.eddy.push_back(mesh.eddy[j]);
        if (!mesh.blend.empty()) local.blend.push_back(mesh.blend[j]);
        for (unsigned k = 0; k < o.scalars; ++k) local.scalar.push_back(mesh.scalar[j * o.scalars + k]);
      }
      if (mesh.deviceWall || o.viscous || o.muscl || o.luSgs == LuSgs::Line)
        local.coord.insert(local.coord.end(), &mesh.coord[j * D], &mesh.coord[j * D] + D);
      std::copy_n(solution + j * N, N, state.data() + i * N);
    }
    if (plan) {
      auto& out = local.overset;
      out.offsets = std::move(plan->offsets);
      out.receivers = std::move(plan->receivers);
      out.sources = std::move(plan->sources);
      out.weights = std::move(plan->weights);
      out.remote = plan->remote;
      out.kind.reserve(o.nodes);
      for (const auto id : ids) out.kind.push_back(mesh.overset.kind[id]);
      o.solvePoints = std::count(out.kind.begin(), out.kind.begin() + o.points, 0);
      if (!mesh.overset.probe.empty()) {
        for (unsigned i = 0; i < o.points; ++i) {
          const size_t start = size_t(ids[i]) * N;
          for (int k = 0; k < N; ++k) {
            out.probe.push_back(mesh.overset.probe[start + k]);
            out.expected.push_back(mesh.overset.expected[start + k]);
          }
        }
      }
    }
    partitions.emplace_back(std::make_unique<Solver>(local, o, state.data()));
    auto& link = links[p];
    auto& part = *partitions.back();
    gpuErrChk(cudaStreamCreateWithFlags(&link.comm, cudaStreamNonBlocking));
    for (auto* e : {&link.ready, &link.sent, &link.consumed, &link.reduced})
      gpuErrChk(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
    if (o.steps) {
      std::vector<unsigned> interior, boundary;
      for (unsigned i = 0; i < o.points; ++i) {
        bool remote = false;
        for (unsigned a = local.row[i]; a < local.row[i + 1]; ++a) {
          const auto& e = local.edges[abs(local.incident[a]) - 1];
          remote |= e.left >= o.points || e.right >= o.points;
        }
        (remote ? boundary : interior).push_back(i);
      }
      link.inner = interior.size();
      interior.insert(interior.end(), boundary.begin(), boundary.end());
      link.rows = part.upload(interior);
    }
    if (o.steps || o.wang()) link.inbox = part.template allocate<double>(2 * o.devices * pitch);
  }

  void combine() {
#ifdef SU2_CUDA_MPI
    if (mpi) {
      auto& part = *partitions.front();
      auto& v = part.v;
      auto stream = part.stream;
      mpi->gather(v.report,reports,1,stream);
      mpi->gather(part.loads,loads,part.loadCount,stream);
      if (global.scalars) mpi->gather(v.stats,stats,1,stream);
      if (global.viscous) mpi->gather(v.buffet,sensors,global.monitors+1,stream);
      combinePartitions<D><<<blocks(part.loadCount),threads,0,stream>>>(
          global,reports,loads,sensors,v.report,part.loads,v.buffet,stats,v.stats,mpi->offsets);
      finishLoads<D><<<blocks(part.loadCount),threads,0,stream>>>(global,part.loads);
      if (global.adaptive) {
        decideCfl<D><<<1,1,0,stream>>>(global,v.report,v.stats,v.adapt);
        part.updateCfl();
        mpi->gather(v.report,reports,1,stream);
        combineCfl<<<1,1,0,stream>>>(global.devices,reports,v.report);
      }
      return;
    }
#endif
    each([&](unsigned p, Solver& part) { gpuErrChk(cudaEventRecord(links[p].ready, part.stream)); });
    gpuErrChk(cudaSetDevice(0));
    auto& root = *partitions[0];
    const auto stream = root.stream;
    for (unsigned p = 0; p < global.devices; ++p) {
      const auto& part = *partitions[p];
      if (p) gpuErrChk(cudaStreamWaitEvent(stream, links[p].ready, 0));
      const size_t width = global.monitors + 1;
      gpuErrChk(cudaMemcpyPeerAsync(reports + p, 0, part.v.report, p, sizeof(Report), stream));
      gpuErrChk(cudaMemcpyPeerAsync(loads + p * root.loadCount, 0, part.loads, p, root.loadCount * sizeof(Loads), stream));
      if (global.scalars)
        gpuErrChk(cudaMemcpyPeerAsync(stats + p, 0, part.v.stats, p, sizeof(ScalarReport), stream));
      if (global.viscous)
        gpuErrChk(cudaMemcpyPeerAsync(sensors + p * width, 0, part.v.buffet, p, width * sizeof(double), stream));
    }
    combinePartitions<D><<<blocks(root.loadCount), threads, 0, stream>>>(
        global, reports, loads, sensors, root.v.report, root.loads, root.v.buffet, stats, root.v.stats);
    finishLoads<D><<<blocks(root.loadCount), threads, 0, stream>>>(global, root.loads);
    if (global.adaptive) {
      decideCfl<D><<<1, 1, 0, stream>>>(global, root.v.report, root.v.stats, root.v.adapt);
      gpuErrChk(cudaEventRecord(links[0].ready, stream));
      each([&](unsigned p, Solver& part) {
        if (p) {
          gpuErrChk(cudaStreamWaitEvent(part.stream, links[0].ready, 0));
          gpuErrChk(cudaMemcpyPeerAsync(&part.v.adapt->decision, p, &root.v.adapt->decision, 0,
                                        sizeof(CflDecision), part.stream));
        }
        part.updateCfl();
        if (p) {
          gpuErrChk(cudaMemcpyPeerAsync(&reports[p].cfl, 0, &part.v.report->cfl, p, sizeof(CflStats), part.stream));
          gpuErrChk(cudaEventRecord(links[p].ready, part.stream));
        }
      });
      gpuErrChk(cudaSetDevice(0));
      for (unsigned p = 1; p < global.devices; ++p) gpuErrChk(cudaStreamWaitEvent(stream, links[p].ready, 0));
      combineCfl<<<1, 1, 0, stream>>>(global.devices, reports, root.v.report);
    }
    gpuErrChk(cudaPeekAtLastError());
  }

 public:
  PartitionedEuler(const Mesh& mesh, Options o, const double* solution) : global(o), links(o.devices) {
    gpuErrChk(cudaGetDevice(&originalDevice));
#ifdef SU2_CUDA_MPI
    if (!mesh.peers.empty()) {
      global.points = mesh.offsets.back();
      partitions.emplace_back(std::make_unique<Solver>(mesh, o, solution));
      auto& part = *partitions.front();
      mpi = std::make_unique<MpiTransport>(o,mesh,part,N);
#ifdef SU2_CUDA_AMGX
      if (o.amgx) {
        amgx = std::make_unique<AmgxResources>(o, mesh);
        flowMatrix = std::make_unique<AmgxMatrix>(*amgx, N);
        if (o.amgxTurb && (o.sa || o.sst)) turbMatrix = std::make_unique<AmgxMatrix>(*amgx, o.scalars);
        norms = part.template allocate<double>(2);
      }
#endif
      reports = part.template allocate<Report>(o.devices);
      if (o.scalars) stats = part.template allocate<ScalarReport>(o.devices);
      loads = part.template allocate<Loads>(o.devices * part.loadCount);
      if (o.viscous) sensors = part.template allocate<double>(size_t(o.devices) * (o.monitors+1));
      if (!mesh.overset.probe.empty()) verifyOverset();
      return;
    }
#endif
    /*--- Enable direct copies when available. CUDA can still stage copies
     * between devices that do not support peer mappings. ---*/
    for (unsigned p = 0; p < o.devices; ++p) {
      gpuErrChk(cudaSetDevice(p));
      for (unsigned q = 0; q < o.devices; ++q) {
        if (p == q) continue;
        int accessible = 0;
        gpuErrChk(cudaDeviceCanAccessPeer(&accessible, p, q));
        if (!accessible) continue;
        const auto result = cudaDeviceEnablePeerAccess(q, 0);
        if (result == cudaSuccess) {
          links[p].enabled.push_back(q);
        } else if (result == cudaErrorPeerAccessAlreadyEnabled || result == cudaErrorTooManyPeers) {
          cudaGetLastError();
        } else {
          gpuErrChk(result);
        }
      }
    }
    const auto* mode = std::getenv("SU2_CUDA_PARTITION");
    const bool useGraph = !mode || std::string(mode) == "GRAPH";
    graph::Cost before, after;
    order = graph::Bisection<D>(mesh, o.devices).run(useGraph, before, after);
    std::vector<unsigned> position(o.points);
    for (unsigned i = 0; i < o.points; ++i) position[order[i]] = i;
    std::vector<std::vector<unsigned>> ids(o.devices);
    std::vector<OversetPlan> plans;
    if (o.overset) plans = partitionOverset(mesh.overset, position, o.devices);
    for (unsigned p = 0; p < o.devices; ++p) partition(p, mesh, solution, ids[p], o.overset ? &plans[p] : nullptr);
    if (o.overset) {
      for (unsigned src = 0; src < o.devices; ++src) {
        for (unsigned dst = 0; dst < o.devices; ++dst) {
          const auto& send = plans[src].peers[dst].send;
          if (send.empty()) continue;
          Exchange x{};
          x.source = src;
          x.dest = dst;
          x.count = send.size();
          gpuErrChk(cudaSetDevice(src));
          x.send = partitions[src]->upload(send);
          x.outgoing = partitions[src]->template allocate<double>(size_t(N) * x.count);
          gpuErrChk(cudaSetDevice(dst));
          x.receive = partitions[dst]->upload(plans[dst].peers[src].recv);
          x.incoming = partitions[dst]->template allocate<double>(size_t(N) * x.count);
          donorTransfers.push_back(x);
        }
      }
      std::cout << "CUDA overset partition donors " << before.donors << " -> " << after.donors
                << ", solve range " << before.minSolve << "-" << before.maxSolve << " -> "
                << after.minSolve << "-" << after.maxSolve << std::endl;
    }
    for (unsigned dest = 0; dest < o.devices; ++dest) {
      auto& dst = *partitions[dest];
      std::vector<std::vector<unsigned>> send(o.devices), receive(o.devices);
      std::vector<std::vector<std::vector<unsigned>>> pairSend(
          o.devices, std::vector<std::vector<unsigned>>(o.periodicPairs));
      std::vector<std::vector<std::vector<unsigned>>> pairReceive(
          o.devices, std::vector<std::vector<unsigned>>(o.periodicPairs));
      for (unsigned j = dst.o.points; j < ids[dest].size(); ++j) {
        const size_t i = position[ids[dest][j]];
        const unsigned src = ((i + 1) * o.devices - 1) / o.points;
        send[src].push_back(i - begin(src));
        receive[src].push_back(j);
        if (o.periodic && j < links[dest].firstRing) {
          const auto node = ids[dest][j];
          for (unsigned a = mesh.boundary[node]; a < mesh.boundary[node + 1]; ++a) {
            const auto& face = mesh.faces[a];
            if (face.kind != Boundary::Periodic) continue;
            const auto donor = position[face.neighbor];
            if (donor < begin(dest) || donor >= begin(dest + 1)) continue;
            pairSend[src][face.pair].push_back(i - begin(src));
            pairReceive[src][face.pair].push_back(j);
          }
        }
      }
      for (unsigned src = 0; src < o.devices; ++src) {
        std::vector<unsigned> pairBegin{0}, pairedSend, pairedReceive;
        for (unsigned pair = 0; pair < o.periodicPairs; ++pair) {
          pairedSend.insert(pairedSend.end(), pairSend[src][pair].begin(), pairSend[src][pair].end());
          pairedReceive.insert(pairedReceive.end(), pairReceive[src][pair].begin(), pairReceive[src][pair].end());
          pairBegin.push_back(pairedSend.size());
        }
        const unsigned paired = pairedSend.size();
        // Append separate per-pair lists. Keep each ordinary halo index unique.
        const unsigned regular = send[src].size();
        send[src].insert(send[src].end(), pairedSend.begin(), pairedSend.end());
        receive[src].insert(receive[src].end(), pairedReceive.begin(), pairedReceive.end());
        if (send[src].empty()) continue;
        auto& sender = *partitions[src];
        Exchange x{};
        x.source = src;
        x.dest = dest;
        x.count = regular;
        x.paired = paired;
        x.pairBegin = pairBegin;
        const auto& recv = receive[src];
        x.adjacent = std::partition_point(recv.begin(), recv.begin() + regular, [&](unsigned j) {
          return j < links[dest].firstRing;
        }) - recv.begin();
        gpuErrChk(cudaSetDevice(src));
        const size_t width = N + 1 + (o.steps ? N * N : 0);
        const size_t capacity = std::max(width * x.paired, size_t(N) * x.count);
        x.send = sender.upload(send[src]);
        x.outgoing = sender.template allocate<double>(capacity);
        gpuErrChk(cudaSetDevice(dest));
        x.receive = dst.upload(receive[src]);
        x.incoming = dst.template allocate<double>(capacity);
        transfers.push_back(x);
      }
    }
    size_t ghosts = 0, adjacent = 0;
    for (const auto& x : transfers) {
      ghosts += x.count;
      adjacent += x.adjacent;
    }
    std::cout << "CUDA partition " << (after < before ? "GRAPH" : "LINEAR")
              << ", cut edges " << before.cuts << " -> " << after.cuts
              << ", first-ring ghosts " << before.ghosts << " -> " << adjacent
              << ", total ghosts " << ghosts << ", directed links " << transfers.size() << std::endl;
    gpuErrChk(cudaSetDevice(0));
    auto& root = *partitions[0];
    reports = root.template allocate<Report>(o.devices);
    if (o.scalars) stats = root.template allocate<ScalarReport>(o.devices);
    loads = root.template allocate<Loads>(o.devices * root.loadCount);
    if (o.viscous) sensors = root.template allocate<double>(size_t(o.devices) * (o.monitors + 1));
    if (!mesh.overset.probe.empty()) verifyOverset();
    gpuErrChk(cudaSetDevice(originalDevice));
  }

  ~PartitionedEuler() override {
#ifdef SU2_CUDA_MPI
    if (mpi) {
#ifdef SU2_CUDA_AMGX
      turbMatrix.reset();
      flowMatrix.reset();
      amgx.reset();
#endif
      mpi.reset();
      return;
    }
#endif
    for (unsigned p = 0; p < global.devices; ++p) {
      gpuErrChk(cudaSetDevice(p));
      auto& link = links[p];
      gpuErrChk(cudaStreamDestroy(link.comm));
      for (auto e : {link.ready, link.sent, link.consumed, link.reduced}) gpuErrChk(cudaEventDestroy(e));
      for (auto peer : link.enabled) gpuErrChk(cudaDeviceDisablePeerAccess(peer));
      partitions[p].reset();
    }
    gpuErrChk(cudaSetDevice(originalDevice));
  }

 private:
  template <class Action>
  void each(Action action) const {
#ifdef SU2_CUDA_MPI
    if (mpi) {
      action(0,*partitions.front());
      return;
    }
#endif
    for (unsigned p = 0; p < global.devices; ++p) {
      gpuErrChk(cudaSetDevice(p));
      action(p, *partitions[p]);
    }
  }

  /*--- All streams contributing to a reduction are recorded before any
   * waits are submitted. Alternating mailboxes prevent a fast sender from
   * overwriting a slot until every peer has consumed its previous values. ---*/
  template <bool Ranges, class Field>
  void reducePeers(unsigned count, Field field) {
#ifdef SU2_CUDA_MPI
    if (mpi) {
      auto& part = *partitions.front();
      double* data = field(part);
      if constexpr (Ranges) {
        mpi->gather(data,mpi->ranges,count,part.stream);
        reducePeerScalars<true><<<1,count,0,part.stream>>>(count,global.devices,global.mpiRank,mpi->ranges,data,count);
      } else {
        mpi->sum(data,count,part.stream);
      }
      return;
    }
#endif
    const unsigned slot = phase++ % 2;
    each([&](unsigned p, Solver& local) {
      auto* data = field(local);
      for (unsigned q = 0; q < global.devices; ++q) {
        if (q == p) continue;
        double* inbox = links[q].inbox + (slot * global.devices + p) * pitch;
        gpuErrChk(cudaMemcpyPeerAsync(inbox, q, data, p, count * sizeof(double), local.stream));
      }
      gpuErrChk(cudaEventRecord(links[p].reduced, local.stream));
    });
    each([&](unsigned p, Solver& local) {
      for (unsigned q = 0; q < global.devices; ++q) {
        if (q != p) gpuErrChk(cudaStreamWaitEvent(local.stream, links[q].reduced, 0));
      }
      const double* inbox = links[p].inbox + slot * global.devices * pitch;
      reducePeerScalars<Ranges><<<1, count, 0, local.stream>>>(count, global.devices, p, inbox, field(local));
    });
  }

  template <int K>
  void multiply(Solver& local, unsigned count, const unsigned* rows, unsigned column) {
    if (!count) return;
    auto& v = local.v;
    double* w = local.basis + size_t(column) * local.o.points * K;
    if constexpr (K == N) {
      multiplyFlow(count, v, v.localZ, w, local.stream, rows, local.flowIndex);
    } else {
      applyTurbulence<K><<<blocks(count), threads, 0, local.stream>>>(count, v, v.localZ, w, rows);
    }
  }

  /*--- Krylov directions only need immediate neighbors. Pack and send
   * on a separate stream while the compute stream processes interior rows.
   * The receiver releases its buffer as soon as unpacking completes. ---*/
  template <int K>
  void exchange(unsigned column = 0, int pair = -1) {
    constexpr bool donor = K == -7 || K == -8;
    const auto& exchanges = donor ? donorTransfers : transfers;
    size_t bytes = (global.scalars + 1) * sizeof(double);
    if constexpr (donor) bytes = (K == -7 ? N : global.scalars) * sizeof(double);
    if constexpr (K > 0) bytes = K * sizeof(double);
    if constexpr (K == 0) bytes = N * sizeof(double);
    if constexpr (K == -2) bytes = (N + 1 + (global.steps ? N * N : 0)) * sizeof(double);
    if constexpr (K == -3) bytes = N * sizeof(double);
    if constexpr (K == -6) bytes = sizeof(double);
    if constexpr (K == -4) bytes = global.scalars * (1 + (global.steps ? global.scalars : 0)) * sizeof(double);
#ifdef SU2_CUDA_MPI
    if (mpi) {
      auto& local = *partitions.front();
      mpi->exchange<K>(local.v, local.o, local.stream, pair, bytes / sizeof(double), [&] {
        if constexpr (K == -7) local.template projectLocal<N>();
        if constexpr (K == -8) {
          if (global.sa) local.template projectLocal<1>();
          else local.template projectLocal<2>();
        }
        if constexpr (K > 0) multiply<K>(local,mpi->inner,mpi->rows,column);
      });
      if constexpr (K > 0) multiply<K>(local,local.o.points-mpi->inner,mpi->rows+mpi->inner,column);
      return;
    }
#endif
    each([&](unsigned p, Solver& local) {
      auto& link = links[p];
      gpuErrChk(cudaEventRecord(link.ready, local.stream));
      gpuErrChk(cudaStreamWaitEvent(link.comm, link.ready, 0));
      for (const auto& x : exchanges) {
        if (x.source != p) continue;
        unsigned first = 0;
        unsigned count = donor ? x.count : (K > 0 || K == -6) ? x.adjacent : K <= -2 ? x.paired : x.count;
        if (K <= -2 && K != -6 && pair >= 0) {
          first = x.count + x.pairBegin[pair];
          count = x.pairBegin[pair + 1] - x.pairBegin[pair];
        }
        if (!count) continue;
        exchangeFields<K, true><<<blocks(count), threads, 0, link.comm>>>(count, x.send + first, local.v,
                                                                          x.outgoing, local.o);
        gpuErrChk(cudaStreamWaitEvent(link.comm, links[x.dest].consumed, 0));
        gpuErrChk(cudaMemcpyPeerAsync(x.incoming, x.dest, x.outgoing, p, count * bytes, link.comm));
      }
      gpuErrChk(cudaEventRecord(link.sent, link.comm));
      if constexpr (K == -7) local.template projectLocal<N>();
      if constexpr (K == -8) {
        if (global.sa) local.template projectLocal<1>();
        else local.template projectLocal<2>();
      }
      if constexpr (K > 0) multiply<K>(local, link.inner, link.rows, column);
    });
    each([&](unsigned p, Solver& local) {
      auto& link = links[p];
      for (const auto& x : exchanges) {
        if (x.dest != p) continue;
        unsigned first = 0;
        unsigned count = donor ? x.count : (K > 0 || K == -6) ? x.adjacent : K <= -2 ? x.paired : x.count;
        if (K <= -2 && K != -6 && pair >= 0) {
          first = x.count + x.pairBegin[pair];
          count = x.pairBegin[pair + 1] - x.pairBegin[pair];
        }
        if (!count) continue;
        gpuErrChk(cudaStreamWaitEvent(local.stream, links[x.source].sent, 0));
        exchangeFields<K, false><<<blocks(count), threads, 0, local.stream>>>(count, x.receive + first, local.v,
                                                                              x.incoming, local.o);
      }
      gpuErrChk(cudaEventRecord(link.consumed, local.stream));
      /*--- Incoming data can arrive before this device finishes packing
       * for a different peer. Do not modify owned rows until sends finish. ---*/
      gpuErrChk(cudaStreamWaitEvent(local.stream, link.sent, 0));
      if constexpr (K > 0) multiply<K>(local, local.o.points - link.inner, link.rows + link.inner, column);
    });
  }

  /*--- Column vectors are partition-local. Only the norm and the active
   * projection coefficients are summed, in device order on every rank.
   * The small Hessenberg problem is replicated, including early stopping. ---*/
  template <int K>
  void solve() {
#ifdef SU2_CUDA_AMGX
    AmgxMatrix* selected = K == N ? flowMatrix.get() : global.amgxTurb ? turbMatrix.get() : nullptr;
    if (selected) {
      auto& part = *partitions.front();
      const auto stream = part.stream;
      auto& v = part.v;
      const auto system = part.template system<K>();
      const double* rhs = system.rhs;
      if (selected->refine()) {
        gpuErrChk(cudaMemsetAsync(norms, 0, sizeof(double), stream));
        amgxNorm<<<system.grid, fgmres::threads, 0, stream>>>(system.size, rhs, nullptr, norms);
        mpi->sum(norms, 1, stream);
        scaleAmgx<<<system.grid, fgmres::threads, 0, stream>>>(system.size, rhs, norms, part.basis, false);
        rhs = part.basis;
      }
      const int steps = selected->template solve<K>(v, rhs, stream);
      if (selected->refine())
        scaleAmgx<<<system.grid, fgmres::threads, 0, stream>>>(system.size, v.increment, norms, v.increment, true);
      gpuErrChk(cudaMemsetAsync(v.krylov, 0, sizeof(KrylovData), stream));
      v.localZ = v.increment;
      exchange<K>();
      gpuErrChk(cudaMemsetAsync(norms, 0, 2 * sizeof(double), stream));
      amgxNorm<<<dim3(system.grid, 2), fgmres::threads, 0, stream>>>(system.size, system.rhs, part.basis, norms);
      mpi->sum(norms, 2, stream);
      amgxReport<<<1, 1, 0, stream>>>(norms, steps, v.krylov);
      return;
    }
#endif
    each([](unsigned, Solver& local) { local.template prepareLinear<K>(); });
    auto vectors = [&](auto action) {
      each([&](unsigned, Solver& local) { action(local.template system<K>()); });
    };
    auto apply = [&](unsigned i, bool restart) {
      each([&](unsigned, Solver& local) { local.template direction<K>(i, restart); });
      exchange<K>(restart ? 0 : i + 1);
    };
    auto sum = [&](unsigned count, auto field) {
      reducePeers<false>(count, [&](Solver& local) { return field(local.template system<K>()); });
    };
    solveFGMRES(global.steps, global.window, global.tolerance, global.checkLinearResidual, vectors, apply, sum);
  }

  template <int K>
  void projectOverset(bool probe = false) {
    // This schedules local gathers on the compute streams in parallel
    // with packing and transporting the independent remote donor lists.
    exchange<K == N ? -7 : -8>();
    each([&](unsigned, Solver& part) { part.template projectFinish<K>(probe); });
  }

  void verifyOverset() {
    each([](unsigned, Solver& part) { std::swap(part.v.solution, part.v.residual); });
    projectOverset<N>(true);
    double error = 0.0;
    each([&](unsigned, Solver& part) { error = std::max(error, part.checkOversetProbe()); });
#ifdef SU2_CUDA_MPI
    if (mpi) MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, MPI_Comm_f2c(global.mpiComm));
#endif
    Solver::reportOversetProbe(error);
  }

  template <int K>
  void updateScalars() {
    if (global.periodic) {
      for (unsigned pair = 0; pair < global.periodicPairs; ++pair) {
        exchange<-4>(0, pair);
        each([pair](unsigned, Solver& part) {
          completePeriodicTurbulence<K><<<blocks(part.o.points), threads, 0, part.stream>>>(part.o, part.v, pair);
        });
      }
      if (global.steps) each([](unsigned, Solver& part) {
        preparePeriodicTurbulence<K><<<blocks(part.o.points), threads, 0, part.stream>>>(part.o, part.v);
      });
    }
    if (global.steps) solve<K>();
    each([](unsigned, Solver& part) {
      const auto grid = blocks(part.o.points);
      updateTurbulence<K><<<grid, threads, 0, part.stream>>>(part.o, part.v);
    });
    if (global.periodic && global.steps)
      for (unsigned pair = 0; pair < global.periodicPairs; ++pair) {
        exchange<-5>(0, pair);
        each([pair](unsigned, Solver& part) {
          if (part.o.faces)
            copyPeriodicTurbulence<K><<<blocks(part.o.faces), threads, 0, part.stream>>>(part.o, part.v, pair);
        });
      }
    if (global.overset) projectOverset<K>();
    each([](unsigned, Solver& part) {
      part.reportScalars();
      if constexpr (K == 2) {
        auto owned = part.o;
        owned.nodes = owned.points;
        initialize<<<blocks(owned.points), threads, 0, part.stream>>>(owned, part.v);
      }
    });
    exchange<-1>();
    if constexpr (K == 2) {
      each([](unsigned, Solver& part) {
        const auto grid = blocks(part.o.stencil);
        part.refreshGradients();
        blendSST<<<grid, threads, 0, part.stream>>>(part.o, part.v);
      });
    }
  }

 public:
  void Step(Report& report, Loads* output, ScalarReport* extra, double* buffet, bool pastLimit) override {
    if (global.ducros()) {
      each([](unsigned, Solver& part) { part.prepareDissipation(); });
      exchange<-6>();
    }
    if (global.wang() && !pastLimit) {
      // Flow primitives plus at most two turbulence variables. No halo duplicates.
      static_assert(2 * (D + 6) <= pitch);
      each([](unsigned, Solver& part) { part.localRanges(); });
      reducePeers<true>(2 * partitions[0]->fieldCount(), [](Solver& part) { return part.v.ranges; });
    }
    each([&](unsigned, Solver& part) { part.launchStep(pastLimit); });
    if (global.periodic) {
      for (unsigned pair = 0; pair < global.periodicPairs; ++pair) {
        exchange<-2>(0, pair);
        each([pair](unsigned, Solver& part) {
          if (part.o.steps) part.template periodicPair<true>(pair);
          else part.template periodicPair<false>(pair);
        });
      }
      each([](unsigned, Solver& part) {
        if (part.o.steps) {
          part.template finishPeriodicRows<true>();
        } else {
          part.template finishPeriodicRows<false>();
          part.template advanceFlow<false>();
        }
      });
    }
    if (global.steps) {
      solve<N>();
      each([](unsigned, Solver& part) { part.template advanceFlow<true>(); });
    }
    if (global.periodic && global.steps) {
      for (unsigned pair = 0; pair < global.periodicPairs; ++pair) {
        exchange<-3>(0, pair);
        each([pair](unsigned, Solver& part) {
          if (part.o.faces)
            copyPeriodicState<<<blocks(part.o.faces), threads, 0, part.stream>>>(part.o, part.v, pair);
        });
      }
    }
    if (global.overset) projectOverset<N>();
    exchange<0>();
    each([](unsigned, Solver& part) { part.finishIteration(); });
    if (global.sa) updateScalars<1>();
    if (global.sst) updateScalars<2>();
    combine();
    partitions[0]->readSummary(report, output, extra, buffet);
#ifdef SU2_CUDA_MPI
    if (mpi) return;
#endif
    for (int k = 0; k < N; ++k) report.location[k] = order[report.location[k]];
    if (extra)
      for (unsigned k = 0; k < global.scalars; ++k) extra->location[k] = order[extra->location[k]];
    gpuErrChk(cudaSetDevice(originalDevice));
  }

  void EndTimeStep() override {
#ifdef SU2_CUDA_MPI
    if (mpi) return partitions.front()->EndTimeStep();
#endif
    for (unsigned p = 0; p < global.devices; ++p) {
      gpuErrChk(cudaSetDevice(p));
      partitions[p]->EndTimeStep();
    }
    gpuErrChk(cudaSetDevice(originalDevice));
  }

  void ScaleWallUnits(std::vector<double>& values) const override {
#ifdef HAVE_MPI
    if (mpi) return partitions.front()->ScaleWallUnits(values);
#endif
    // All partitions use the original host indices. Each slot is updated
    // by exactly one owner, never by its halo copies.
    for (unsigned p = 0; p < global.devices; ++p) {
      gpuErrChk(cudaSetDevice(p));
      partitions[p]->ScaleWallUnits(values);
    }
    gpuErrChk(cudaSetDevice(originalDevice));
  }

  void Download(double* solution, double* residual, double* dt, double* scalar, double* scalarRes,
                double* eddy, double* dissipation, double* cfl, double* flowTurb) const override {
#ifdef SU2_CUDA_MPI
    if (mpi) return partitions.front()->Download(solution,residual,dt,scalar,scalarRes,eddy,dissipation,cfl,flowTurb);
#endif
    // Restore SU2 ordering only when output is requested. Reuse a single
    // partition-sized host buffer, with no scatter on the iteration path.
    const size_t stride = (size_t(global.points) + global.devices - 1) / global.devices;
    const auto ns = global.scalars;
    std::vector<double> state(stride * N), res(stride * N), time(stride);
    std::vector<double> turb(stride * ns), turbRes(stride * ns), mu(eddy ? stride : 0);
    std::vector<double> sensor(dissipation ? stride : 0), localCfl(cfl ? stride : 0), lag(flowTurb ? stride * ns : 0);
    for (unsigned p = 0; p < global.devices; ++p) {
      gpuErrChk(cudaSetDevice(p));
      partitions[p]->Download(state.data(), res.data(), time.data(), turb.data(), turbRes.data(), mu.data(),
                              sensor.data(), localCfl.data(), lag.data());
      const size_t first = begin(p);
      for (size_t i = 0; i < partitions[p]->o.points; ++i) {
        const size_t j = order[first + i];
        std::copy_n(state.data() + i * N, N, solution + j * N);
        std::copy_n(res.data() + i * N, N, residual + j * N);
        dt[j] = time[i];
        if (ns) {
          std::copy_n(turb.data() + i * ns, ns, scalar + j * ns);
          std::copy_n(turbRes.data() + i * ns, ns, scalarRes + j * ns);
        }
        if (eddy) eddy[j] = mu[i];
        if (flowTurb) std::copy_n(lag.data() + i * ns, ns, flowTurb + j * ns);
        if (dissipation) dissipation[j] = sensor[i];
        if (cfl) cfl[j] = localCfl[i];
      }
    }
    gpuErrChk(cudaSetDevice(originalDevice));
  }
};
