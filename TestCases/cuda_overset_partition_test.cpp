/*!
 * \file cuda_overset_partition_test.cpp
 * \brief CPU-only test of the single-process CUDA overset partitioner.
 * Build from TestCases with g++ -std=c++17 -O2 cuda_overset_partition_test.cpp -o check_partition
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "../SU2_CFD/src/solvers/su2_graph_partition.hpp"
#include "../SU2_CFD/src/solvers/su2_overset_partition.hpp"
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>

using namespace su2gpu;

static void require(bool ok) {
  if (!ok) throw std::runtime_error("Overset partition test failed");
}

// Two disconnected chains. The remote solution for one SOLVE point is
// requested by multiple FRINGE points in a distinct snapshot exchange.
static Mesh chains(unsigned n, unsigned solve) {
  Mesh m;
  m.volume.resize(n, 1.0);
  m.boundary.resize(n + 1);
  std::vector<std::vector<int>> adjacent(n);
  m.overset.kind.resize(n);
  m.overset.offsets.push_back(0);
  for (unsigned i = 0; i < n; ++i) {
    const unsigned x = i < solve ? i : i - solve;
    m.coord.insert(m.coord.end(), {double(x), double(i >= solve)});
    if (x) {
      m.edges.push_back({i - 1, i, {}});
      adjacent[i-1].push_back(int(m.edges.size()));
      adjacent[i].push_back(-int(m.edges.size()));
    }
    if (i >= solve) {
      auto& plan = m.overset;
      plan.kind[i] = 2;
      plan.receivers.push_back(i);
      plan.sources.push_back(x % solve);
      if (solve > 1) plan.sources.push_back((x ^ 1u) % solve == x % solve ? (x + 1) % solve : (x ^ 1u) % solve);
      plan.offsets.push_back(plan.sources.size());
    }
  }
  for (size_t k = 0; k < m.overset.sources.size(); ++k)
    m.overset.weights.push_back((k % 2 ? -1.0 : 1.0) * (k + 1));
  m.row.push_back(0);
  for (const auto& row : adjacent) {
    m.incident.insert(m.incident.end(), row.begin(), row.end());
    m.row.push_back(m.incident.size());
  }
  return m;
}

static void verify(const Mesh& m, unsigned devices, bool expectGain = false) {
  graph::Cost before, after;
  auto order = graph::Bisection<2>(m, devices).run(true, before, after);
  require(!(before < after));
  auto sorted = order;
  std::sort(sorted.begin(), sorted.end());
  const size_t n = order.size();
  std::vector<unsigned> owner(n);
  size_t low = n, high = 0;
  for (unsigned p = 0; p < devices; ++p) {
    size_t active = 0;
    for (size_t j = n * p / devices; j < n * (p + 1) / devices; ++j) {
      require(sorted[j] == j);
      owner[order[j]] = p;
      if (!m.overset.kind.empty()) active += !m.overset.kind[order[j]];
    }
    low = std::min(low, active);
    high = std::max(high, active);
  }
  require(low == after.minSolve && high == after.maxSolve);
  std::set<std::pair<unsigned, unsigned>> halo, donors;
  size_t cuts = 0;
  for (const auto& e : m.edges) {
    if (owner[e.left] == owner[e.right]) continue;
    halo.emplace(owner[e.right], e.left);
    halo.emplace(owner[e.left], e.right);
    ++cuts;
  }
  const auto& plan = m.overset;
  for (size_t i = 0; i < plan.receivers.size(); ++i) {
    const auto dest = owner[plan.receivers[i]];
    for (size_t k = plan.offsets[i]; k < plan.offsets[i+1]; ++k)
      if (dest != owner[plan.sources[k]]) donors.emplace(dest, plan.sources[k]);
  }
  require(cuts == after.cuts && halo.size() == after.ghosts && donors.size() == after.donors);
  // Reconstruct each source ID using only the packed peer indices.
  // This also exercises uneven cuts, empty exchange lists and signed weights.
  std::vector<unsigned> position(n);
  for (size_t j = 0; j < n; ++j) position[order[j]] = j;
  const auto parts = partitionOverset(plan, position, devices);
  size_t nRemote = 0, rows = 0;
  for (unsigned p = 0; p < devices; ++p) {
    const auto& out = parts[p];
    const auto first = n*p/devices, last = n*(p+1)/devices;
    std::vector<unsigned> ids(order.begin()+first, order.begin()+last);
    ids.resize(ids.size() + out.remote, unsigned(n));
    nRemote += out.remote;
    for (unsigned q = 0; q < devices; ++q) {
      const auto& send = parts[q].peers[p].send;
      const auto& recv = out.peers[q].recv;
      require(send.size() == recv.size());
      for (size_t k = 0; k < recv.size(); ++k) {
        auto& id = ids.at(last - first + recv[k]);
        require(id == n && send[k] < n*(q+1)/devices - n*q/devices);
        id = order[n*q/devices + send[k]];
      }
    }
    size_t row = 0;
    for (size_t r = 0; r < plan.receivers.size(); ++r) {
      if (owner[plan.receivers[r]] != p) continue;
      require(ids.at(out.receivers.at(row)) == plan.receivers[r]);
      size_t a = out.offsets.at(row);
      for (unsigned k = plan.offsets[r]; k < plan.offsets[r+1]; ++k, ++a) {
        require(ids.at(out.sources.at(a)) == plan.sources[k]);
        require(out.weights.at(a) == plan.weights[k]);
      }
      require(a == out.offsets.at(++row));
    }
    require(row == out.receivers.size());
    rows += row;
  }
  require(nRemote == donors.size() && rows == plan.receivers.size());
  if (expectGain) {
    require(after < before && high - low <= 1 && after.donors < before.donors);
    std::cout << devices << " partitions: SOLVE [" << before.minSolve << "," << before.maxSolve
              << "] -> [" << low << "," << high << "], unique donors " << before.donors << " -> "
              << after.donors << ", physical ghosts " << before.ghosts << " -> " << after.ghosts << '\n';
  }
  graph::Cost unused, linear;
  require(graph::Bisection<2>(m, devices).run(false, unused, linear) == sorted);
  require(linear.score() == before.score() && linear.cuts == before.cuts);
  require(graph::Bisection<2>(m, devices).run(true, unused, linear) == order);
}

int main() {
  auto m = chains(96, 48);
  for (auto devices : {2u, 3u, 4u, 6u}) verify(m, devices, true);
  m.overset = {};
  verify(m, 3);
  // One SOLVE point is requested repeatedly by two different devices.
  auto repeated = chains(9, 1);
  std::vector<unsigned> ids{0,1,2,3,4,5,6,7,8};
  require(graph::cost(repeated, ids, 3).donors == 2);
  // Exercise non-divisible counts, zero-SOLVE partitions, receptor chains,
  // hole and SST wall flags, isolated points and flat coordinates.
  std::mt19937 rng(27);
  for (unsigned n = 3; n <= 80; ++n) {
    const unsigned solve = 1 + rng() % (n - 2);
    auto test = chains(n, solve);
    auto& plan = test.overset;
    plan.kind.back() = 1;
    plan.receivers.pop_back();
    plan.offsets.pop_back();
    plan.sources.resize(plan.offsets.back());
    plan.kind[solve] = 3;
    if (n - solve > 2) plan.sources.back() = solve;
    if (n % 5 == 0) std::fill(test.coord.begin(), test.coord.end(), 0.0);
    for (unsigned devices = 1; devices <= std::min(n, 8u); ++devices) verify(test, devices);
    if (n >= 64) verify(test, 64);
  }
  std::cout << "Overset partition tests passed\n";
}
