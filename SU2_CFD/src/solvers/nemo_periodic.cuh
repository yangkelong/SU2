/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

// The periodic DOFs are owned on both sides, unlike ordinary point halos.
// Read all inputs before changing either side. Pairs are applied sequentially
// in SU2 marker order, including at corners of a doubly-periodic mesh.
enum class PeriodicMerge { Add, Minimum, Bounds, Residual, Diagonal, Solution };

__global__ void PackPeriodic(size_t count, unsigned width, const unsigned* points, const int* map,
                             const double* src, double* out) {
  const size_t j = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
  if (j >= count) return;
  const size_t i = points[j / width];
  out[j] = src[(map ? size_t(map[i]) : i) * width + j % width];
}

__global__ void MergePeriodic(size_t count, unsigned width, const unsigned* points, const unsigned char* passive,
                              const int* map, const double* in, double* dest, PeriodicMerge op, unsigned nv) {
  const size_t j = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
  if (j >= count) return;
  const size_t i = points[j / width];
  const unsigned k = j % width;
  auto& x = dest[(map ? size_t(map[i]) : i) * width + k];
  const double y = in[j];
  switch (op) {
    case PeriodicMerge::Add: x += y; break;
    case PeriodicMerge::Minimum: x = fmin(x, y); break;
    case PeriodicMerge::Bounds: x = k % 2 ? fmax(x, y) : fmin(x, y); break;
    case PeriodicMerge::Residual: x = passive[j / width] ? 0. : x+y; break;
    case PeriodicMerge::Diagonal: x = passive[j / width] ? double(k % (nv+1) == 0) : x+y; break;
    case PeriodicMerge::Solution: if (passive[j / width]) x = y; break;
  }
}

class Periodic {
  struct Pair {
    HaloPlan plan;
    Buffer<unsigned> send, recv;
    Buffer<unsigned char> passive;
    explicit Pair(const PeriodicPlan& p)
        : plan(p.nodes), send(plan.send), recv(plan.recv), passive(p.passive) {}
  };
  std::vector<std::unique_ptr<Pair>> pairs;
  Buffer<double> packed, remote;
  const unsigned nv, capacity;

 public:
  const size_t count;
  Buffer<unsigned> points;
  Buffer<int> index;
  Buffer<unsigned char> mask, frozen;
  Buffer<double> volume, local, outgoing;

  Periodic(const Mesh& mesh, unsigned vars)
      : packed(mesh.mpi.periodicSize * std::max(vars*vars, 3*(vars+9))), remote(mesh.mpi.active ? packed.bytes/sizeof(double) : 0),
        nv(vars), capacity(std::max(vars*vars, 3*(vars+9))), count(mesh.periodicNodes.size()), points(mesh.periodicNodes), index(mesh.periodicIndex),
        mask(mesh.periodicMask), frozen(mesh.fullVolume.empty() ? 0 : mesh.owned), volume(mesh.fullVolume),
        local(count*3*(vars+9)), outgoing(count*3*(vars+9)) {
    if (!volume.data) return;
    std::vector<unsigned char> fixed(mesh.owned, 0);
    for (const auto& plan : mesh.mpi.pairs) {
      if (plan.nodes.send.empty()) continue;
      pairs.push_back(std::make_unique<Pair>(plan));
      for (size_t q = 0; q < plan.nodes.recv.size(); ++q)
        if (plan.passive[q]) fixed[plan.nodes.recv[q]] = 1;
    }
    Check(cudaMemcpy(frozen.data, fixed.data(), frozen.bytes, cudaMemcpyHostToDevice), "periodic rows");
    std::printf("[CUDA_NEMO] periodic pairs=%zu local_points=%zu\n", mesh.mpi.pairs.size(), count);
  }

  const double* Volumes(const double* local) const { return volume.data ? volume.data : local; }

  void Apply(Halo& halo, double* dest, unsigned width, PeriodicMerge op, bool compact = false,
             const double* source = nullptr) const {
    if (pairs.empty()) return;
    if (width > capacity) throw std::runtime_error("NEMO periodic record exceeds reserved size.");
    const auto* map = compact ? index.data : nullptr;
    for (const auto& side : pairs) {
      const auto n = side->plan.send.size() * width;
      const auto grid = (n + threads - 1)/threads;
      PackPeriodic<<<grid,threads>>>(n, width, side->send.data, map, source ? source : dest, packed.data);
      auto* in = halo.PeriodicExchange(side->plan, packed.data, remote.data, width);
      MergePeriodic<<<grid,threads>>>(n, width, side->recv.data, side->passive.data, map, in, dest, op, nv);
      Check(cudaGetLastError(), "periodic exchange");
    }
  }
};
