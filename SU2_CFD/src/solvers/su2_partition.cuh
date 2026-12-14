/*!
 * \file su2_partition.cuh
 * \brief Single-process, multi-device domain decomposition for compressible flow.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

/*--- K = 0 transfers primitives, K = -1 transfers updated turbulence
 * and thermodynamics, K > 0 transfers a block Krylov direction. ---*/
template <int D>
struct Halo {
  State<D> state;
  double scalar[2], eddy;
};

template <int K, bool Pack, int D>
__global__ void exchangeFields(unsigned count, const unsigned* indices, View<D> v, Halo<D>* buffer) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const size_t j = indices[i];
  if constexpr (K > 0) {
    auto* values = reinterpret_cast<double*>(buffer);
    for (int k = 0; k < K; ++k) {
      if constexpr (Pack) values[i * K + k] = v.localZ[j * K + k];
      else v.localZ[j * K + k] = values[i * K + k];
    }
  } else if constexpr (K == 0) {
    auto* states = reinterpret_cast<State<D>*>(buffer);
    if constexpr (Pack) states[i] = v.state[j];
    else v.state[j] = states[i];
  } else {
    const int n = v.blend ? 2 : 1;
    if constexpr (Pack) {
      Halo<D> x{};
      x.state = v.state[j];
      for (int k = 0; k < n; ++k) x.scalar[k] = v.scalar[j * n + k];
      x.eddy = v.eddy[j];
      buffer[i] = x;
    } else {
      v.state[j] = buffer[i].state;
      for (int k = 0; k < n; ++k) v.scalar[j * n + k] = buffer[i].scalar[k];
      v.eddy[j] = buffer[i].eddy;
    }
  }
}

/*--- The first device combines extensive quantities. Finish aerodynamic
 * ratios only once, after summing all wall and pressure contributions. ---*/
template <int D>
__global__ void combinePartitions(Options o, const Report* reports, const Loads* parts, const double* sensors,
                                  Report* report, Loads* loads, double* buffet, const ScalarReport* stats, ScalarReport* extra) {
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
  ScalarReport scalar{};
  for (unsigned p = 0; p < o.devices; ++p) {
    const auto& a = reports[p];
    const unsigned begin = size_t(o.points) * p / o.devices;
    const unsigned end = size_t(o.points) * (p + 1) / o.devices;
    r.dtMin = fmin(r.dtMin, a.dtMin);
    r.dtMax = fmax(r.dtMax, a.dtMax);
    r.failed |= a.failed;
    for (unsigned k = 0; k < o.scalars; ++k) {
      const auto& b = stats[p];
      scalar.rms[k] += (end - begin) * b.rms[k] * b.rms[k];
      if (b.maximum[k] > scalar.maximum[k]) {
        scalar.maximum[k] = b.maximum[k];
        scalar.location[k] = begin + b.location[k];
      }
    }
    for (int k = 0; k < D + 2; ++k) {
      r.rms[k] += (end - begin) * a.rms[k] * a.rms[k];
      if (a.maximum[k] > r.maximum[k]) {
        r.maximum[k] = a.maximum[k];
        r.location[k] = begin + a.location[k];
      }
    }
  }
  for (int k = 0; k < D + 2; ++k) r.rms[k] = sqrt(r.rms[k] / o.points);
  *report = r;
  if (o.scalars) {
    for (unsigned k = 0; k < o.scalars; ++k) scalar.rms[k] = sqrt(scalar.rms[k] / o.points);
    scalar.linearSteps = stats[0].linearSteps;
    scalar.linearResidual = stats[0].linearResidual;
    *extra = scalar;
  }
}

template <int D>
class PartitionedEuler final : public DeviceEuler {
  static constexpr int N = D + 2;
  using Solver = ResidentEuler<D>;
  Options global;
  std::vector<std::unique_ptr<Solver>> partitions;
  struct Exchange {
    unsigned source, dest, count;
    unsigned *send, *receive;
    Halo<D> *outgoing, *incoming;
  };
  std::vector<Exchange> transfers;
  Report* reports;
  ScalarReport* stats = nullptr;
  double *rhs = nullptr, *increment = nullptr;
  Loads* loads;
  double* sensors = nullptr;
  int originalDevice = 0;

  unsigned begin(unsigned p) const { return size_t(global.points) * p / global.devices; }

  /*--- Build contiguous owned ranges in SU2's local ordering. Only the
   * owner advances a node. A cut edge is evaluated by each incident owner.
   * Second-ring ghosts provide the first-ring gradient and limiter stencil. ---*/
  void partition(unsigned p, const Mesh& mesh, const double* solution, std::vector<unsigned>& ids) {
    gpuErrChk(cudaSetDevice(p));
    Options o = global;
    o.points = begin(p + 1) - begin(p);
    Mesh local;
    std::vector<int> edgeMap(global.edges, -1);
    std::vector<unsigned> pointMap(global.points, std::numeric_limits<unsigned>::max());
    auto index = [&](unsigned i) {
      if (pointMap[i] == std::numeric_limits<unsigned>::max()) {
        pointMap[i] = ids.size();
        ids.push_back(i);
      }
      return pointMap[i];
    };
    for (unsigned i = begin(p); i < begin(p + 1); ++i) index(i);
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
        if (face.kind == Boundary::Temperature && i < o.points) face.neighbor = index(face.neighbor);
        local.faces.push_back(face);
      }
      local.boundary.push_back(local.faces.size());
      if (i + 1 == o.points) {
        o.edges = local.edges.size();
        if (o.viscous || o.muscl) o.stencil = ids.size();
      }
    }
    o.nodes = ids.size();
    o.faces = local.faces.size();
    std::vector<double> state(size_t(o.nodes) * N);
    for (size_t i = 0; i < ids.size(); ++i) {
      const size_t j = ids[i];
      local.volume.push_back(mesh.volume[j]);
      if (o.scalars) {
        local.distance.push_back(mesh.distance[j]);
        local.eddy.push_back(mesh.eddy[j]);
        if (o.sst) local.blend.push_back(mesh.blend[j]);
        for (unsigned k = 0; k < o.scalars; ++k) local.scalar.push_back(mesh.scalar[j * o.scalars + k]);
      }
      if (!mesh.coord.empty())
        local.coord.insert(local.coord.end(), &mesh.coord[j * D], &mesh.coord[j * D] + D);
      std::copy_n(solution + j * N, N, state.data() + i * N);
    }
    partitions.emplace_back(std::make_unique<Solver>(local, o, state.data()));
  }

  void synchronize() const {
    for (unsigned p = 0; p < global.devices; ++p) {
      gpuErrChk(cudaSetDevice(p));
      gpuErrChk(cudaStreamSynchronize(partitions[p]->stream));
    }
  }

  void combine() {
    gpuErrChk(cudaSetDevice(0));
    auto& root = *partitions[0];
    const auto stream = root.stream;
    for (unsigned p = 0; p < global.devices; ++p) {
      const auto& part = *partitions[p];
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
    gpuErrChk(cudaPeekAtLastError());
  }

 public:
  PartitionedEuler(const Mesh& mesh, Options o, const double* solution) : global(o) {
    gpuErrChk(cudaGetDevice(&originalDevice));
    std::vector<std::vector<unsigned>> ids(o.devices);
    for (unsigned p = 0; p < o.devices; ++p) partition(p, mesh, solution, ids[p]);
    for (unsigned dest = 0; dest < o.devices; ++dest) {
      auto& dst = *partitions[dest];
      std::vector<std::vector<unsigned>> send(o.devices), receive(o.devices);
      for (unsigned j = dst.o.points; j < ids[dest].size(); ++j) {
        const size_t i = ids[dest][j];
        const unsigned src = ((i + 1) * o.devices - 1) / o.points;
        send[src].push_back(i - begin(src));
        receive[src].push_back(j);
      }
      for (unsigned src = 0; src < o.devices; ++src) {
        if (send[src].empty()) continue;
        auto& sender = *partitions[src];
        Exchange x{};
        x.source = src;
        x.dest = dest;
        x.count = send[src].size();
        gpuErrChk(cudaSetDevice(src));
        x.send = sender.upload(send[src]);
        x.outgoing = sender.template allocate<Halo<D>>(x.count);
        gpuErrChk(cudaSetDevice(dest));
        x.receive = dst.upload(receive[src]);
        x.incoming = dst.template allocate<Halo<D>>(x.count);
        transfers.push_back(x);
      }
    }
    gpuErrChk(cudaSetDevice(0));
    auto& root = *partitions[0];
    reports = root.template allocate<Report>(o.devices);
    if (o.scalars) stats = root.template allocate<ScalarReport>(o.devices);
    if (o.steps) {
      const size_t size = size_t(o.points) * N;
      rhs = root.template allocate<double>(size);
      increment = root.template allocate<double>(size);
      root.basis = root.template allocate<double>(size * (o.steps + 1));
      root.directions = root.template allocate<double>(size * o.steps);
    }
    loads = root.template allocate<Loads>(o.devices * root.loadCount);
    if (o.viscous) sensors = root.template allocate<double>(size_t(o.devices) * (o.monitors + 1));
    gpuErrChk(cudaSetDevice(originalDevice));
  }

  ~PartitionedEuler() override {
    for (unsigned p = 0; p < global.devices; ++p) {
      gpuErrChk(cudaSetDevice(p));
      partitions[p].reset();
    }
    gpuErrChk(cudaSetDevice(originalDevice));
  }

 private:
  template <class Action>
  void each(Action action) const {
    for (unsigned p = 0; p < global.devices; ++p) {
      gpuErrChk(cudaSetDevice(p));
      action(p, *partitions[p]);
    }
  }

  template <int K>
  void exchange() {
    constexpr size_t bytes = K > 0 ? sizeof(double) * static_cast<unsigned>(K) : K == 0 ? sizeof(State<D>) : sizeof(Halo<D>);
    for (const auto& x : transfers) {
      const auto& src = *partitions[x.source];
      gpuErrChk(cudaSetDevice(x.source));
      exchangeFields<K, true><<<blocks(x.count), threads, 0, src.stream>>>(x.count, x.send, src.v, x.outgoing);
    }
    /*--- No partition can overwrite an outgoing buffer before every receiver
     * finishes. Each phase is ordered within the destination's stream. ---*/
    synchronize();
    for (const auto& x : transfers) {
      auto& dst = *partitions[x.dest];
      gpuErrChk(cudaSetDevice(x.dest));
      gpuErrChk(cudaMemcpyPeerAsync(x.incoming, x.dest, x.outgoing, x.source, x.count * bytes, dst.stream));
      exchangeFields<K, false><<<blocks(x.count), threads, 0, dst.stream>>>(x.count, x.receive, dst.v, x.incoming);
    }
  }

  /*--- One global FGMRES recurrence, with distributed diagonal inverses
   * and matrix rows. The first device owns the basis and all dot products.
   * Gathering z and A*z preserves SU2's global stopping criterion. ---*/
  template <int K>
  void solve() {
    auto& root = *partitions[0];
    synchronize();
    gpuErrChk(cudaSetDevice(0));
    for (unsigned p = 0; p < global.devices; ++p) {
      const auto& local = *partitions[p];
      const double* b = K == N ? local.v.residual : local.v.scalarRes;
      gpuErrChk(cudaMemcpyPeerAsync(rhs + size_t(begin(p)) * K, 0, b, p,
                                     size_t(local.o.points) * K * sizeof(double), root.stream));
    }
    auto apply = [&](const double* x, double* z, double* w) {
      gpuErrChk(cudaStreamSynchronize(root.stream));
      each([&](unsigned p, Solver& local) {
        auto& v = local.v;
        const unsigned count = local.o.points;
        if (p) gpuErrChk(cudaMemcpyPeerAsync(v.krylov, p, root.v.krylov, 0, sizeof(KrylovData), local.stream));
        gpuErrChk(cudaMemcpyPeerAsync(v.increment, p, x + size_t(begin(p)) * K, 0,
                                       size_t(count) * K * sizeof(double), local.stream));
        precondition<K><<<blocks(count), threads, 0, local.stream>>>(count, v, v.increment, v.localZ);
      });
      exchange<K>();
      each([&](unsigned p, Solver& local) {
        auto& v = local.v;
        const unsigned count = local.o.points;
        if constexpr (K == N) {
          applyMatrix<<<blocks(count), threads, 0, local.stream>>>(count, v, v.localZ, v.localW);
        } else {
          applyTurbulence<K><<<blocks(count), threads, 0, local.stream>>>(count, v, v.localZ, v.localW);
        }
        const size_t offset = size_t(begin(p)) * K, bytes = size_t(count) * K * sizeof(double);
        gpuErrChk(cudaMemcpyPeerAsync(z + offset, 0, v.localZ, p, bytes, local.stream));
        gpuErrChk(cudaMemcpyPeerAsync(w + offset, 0, v.localW, p, bytes, local.stream));
      });
      synchronize();
      gpuErrChk(cudaSetDevice(0));
    };
    solveFGMRES(size_t(global.points) * K, global.steps, global.tolerance, rhs, increment,
                root.basis, root.directions, root.v.krylov, root.stream, apply);
    gpuErrChk(cudaStreamSynchronize(root.stream));
    each([&](unsigned p, Solver& local) {
      gpuErrChk(cudaMemcpyPeerAsync(local.v.increment, p, increment + size_t(begin(p)) * K, 0,
                                     size_t(local.o.points) * K * sizeof(double), local.stream));
      if (p) gpuErrChk(cudaMemcpyPeerAsync(local.v.krylov, p, root.v.krylov, 0, sizeof(KrylovData), local.stream));
    });
  }

  template <int K>
  void updateScalars() {
    if (global.steps) {
      solve<K>();
    } else {
      synchronize();  // Finish reading the preceding flow halo before reusing its buffers.
    }
    each([](unsigned, Solver& part) {
      const auto grid = blocks(part.o.points);
      updateTurbulence<K><<<grid, threads, 0, part.stream>>>(part.o, part.v);
      scalarStats<<<K, threads, 0, part.stream>>>(part.o, part.v);
      if constexpr (K == 2) {
        auto owned = part.o;
        owned.nodes = owned.points;
        initialize<<<grid, threads, 0, part.stream>>>(owned, part.v);
      }
    });
    exchange<-1>();
    if constexpr (K == 2) {
      each([](unsigned, Solver& part) {
        const auto grid = blocks(part.o.stencil);
        gradients<<<grid, threads, 0, part.stream>>>(part.o, part.v);
        blendSST<<<grid, threads, 0, part.stream>>>(part.o, part.v);
      });
    }
  }

 public:
  void Step(Report& report, Loads* output, ScalarReport* extra, double* buffet) override {
    each([](unsigned, Solver& part) { gpuErrChk(cudaGraphLaunch(part.stepGraph, part.stream)); });
    if (global.steps) {
      solve<N>();
      each([](unsigned, Solver& part) { part.template advanceFlow<true>(); });
    }
    exchange<0>();
    each([](unsigned, Solver& part) { part.finishIteration(); });
    if (global.sa) updateScalars<1>();
    if (global.sst) updateScalars<2>();
    synchronize();
    combine();
    partitions[0]->readSummary(report, output, extra, buffet);
    gpuErrChk(cudaSetDevice(originalDevice));
  }

  void EndTimeStep() override {
    for (unsigned p = 0; p < global.devices; ++p) {
      gpuErrChk(cudaSetDevice(p));
      partitions[p]->EndTimeStep();
    }
    gpuErrChk(cudaSetDevice(originalDevice));
  }

  void Download(double* solution, double* residual, double* dt, double* scalar, double* scalarRes, double* eddy) const override {
    for (unsigned p = 0; p < global.devices; ++p) {
      gpuErrChk(cudaSetDevice(p));
      const size_t first = begin(p);
      partitions[p]->Download(solution + first * N, residual + first * N, dt + first,
                              scalar ? scalar + first * global.scalars : nullptr,
                              scalarRes ? scalarRes + first * global.scalars : nullptr,
                              eddy ? eddy + first : nullptr);
    }
    gpuErrChk(cudaSetDevice(originalDevice));
  }
};
