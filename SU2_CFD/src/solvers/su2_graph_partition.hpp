/*!
 * \file su2_graph_partition.hpp
 * \brief Balanced recursive graph bisection for single-process CUDA domains.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

#include "../../include/solvers/CEulerGPU.hpp"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>

namespace su2gpu {
namespace graph {

struct Cost {
  size_t ghosts = 0, cuts = 0;
  size_t donors = 0, minSolve = 0, maxSolve = 0;
  // Count each distinct transfer and each point in the SOLVE imbalance
  // once. For ordinary grids the cost remains (first-ring ghosts, cuts).
  size_t score() const { return ghosts + donors + (maxSolve - minSolve); }
  bool operator<(const Cost& other) const {
    if (score() != other.score()) return score() < other.score();
    if (maxSolve != other.maxSolve) return maxSolve < other.maxSolve;
    return cuts < other.cuts;
  }
};

/*--- The exchange packs a point once per destination, even when it has
 * several cut edges. Include non-edge boundary dependencies as well. ---*/
inline Cost cost(const Mesh& mesh, const std::vector<unsigned>& order, unsigned devices) {
  std::vector<unsigned char> owner(order.size());
  for (size_t p = 0; p < devices; ++p)
    for (size_t i = order.size() * p / devices; i < order.size() * (p + 1) / devices; ++i) owner[order[i]] = p;
  std::vector<uint64_t> destinations(order.size());
  Cost result;
  auto request = [&](unsigned i, unsigned j, size_t& count) {
    const auto mask = uint64_t{1} << owner[i];
    if (owner[i] != owner[j] && !(destinations[j] & mask)) {
      destinations[j] |= mask;
      ++count;
    }
  };
  for (const auto& edge : mesh.edges) {
    if (owner[edge.left] == owner[edge.right]) continue;
    ++result.cuts;
    request(edge.left, edge.right, result.ghosts);
    request(edge.right, edge.left, result.ghosts);
  }
  for (const auto& f : mesh.faces)
    if (f.kind == Boundary::Periodic || f.kind == Boundary::Temperature) request(f.node, f.neighbor, result.ghosts);
  const auto& plan = mesh.overset;
  if (!plan.kind.empty()) {
    // The snapshot exchange is separate from the ordinary flow halo. A
    // donor reused in several stencils has one slot per receiving device.
    std::fill(destinations.begin(), destinations.end(), 0);
    for (size_t r = 0; r < plan.receivers.size(); ++r)
      for (size_t a = plan.offsets[r]; a < plan.offsets[r + 1]; ++a)
        request(plan.receivers[r], plan.sources[a], result.donors);
    result.minSolve = order.size();
    for (size_t p = 0; p < devices; ++p) {
      size_t active = 0;
      for (size_t i = order.size() * p / devices; i < order.size() * (p + 1) / devices; ++i)
        active += plan.kind[order[i]] == 0;
      result.minSolve = std::min(result.minSolve, active);
      result.maxSolve = std::max(result.maxSolve, active);
    }
  }
  return result;
}

/*--- Seed a breadth-first traversal from each lower coordinate extreme.
 * Grow through the induced adjacency graph to the exact target size. Use
 * the cheapest frontier, retaining SU2's local ordering within each half.
 * Restart the queue on disconnected components or isolated vertices. ---*/
template <int D>
class Bisection {
  const Mesh& mesh;
  const unsigned devices;
  std::vector<unsigned> order, queue;
  enum : unsigned char { Outside, Right, Left };
  std::vector<unsigned char> side, best;
  // Only materialized for the additional overset candidate. Keep the
  // forward DCI stencil in Mesh; build the donor-to-receiver transpose.
  std::vector<size_t> reverse, solveOffset;
  std::vector<unsigned> receiverRow, dependent;

  size_t offset(size_t p) const { return order.size() * p / devices; }

  void prepareOverset() {
    const auto& plan = mesh.overset;
    const size_t n = order.size();
    reverse.assign(n + 1, 0);
    for (auto donor : plan.sources) ++reverse[donor];
    std::partial_sum(reverse.begin(), reverse.end(), reverse.begin());
    dependent.resize(plan.sources.size());
    receiverRow.assign(n, ~0u);
    for (size_t r = 0; r < plan.receivers.size(); ++r) {
      const auto receiver = plan.receivers[r];
      receiverRow[receiver] = r;
      for (size_t a = plan.offsets[r]; a < plan.offsets[r + 1]; ++a)
        dependent[--reverse[plan.sources[a]]] = receiver;
    }
    // Preserve the original exact node boundaries, even for uneven
    // partitions. Give an extra active row only to a device that has room.
    const size_t active = std::count(plan.kind.begin(), plan.kind.end(), 0);
    const size_t base = active / devices;
    size_t extra = active % devices;
    solveOffset.assign(devices + 1, 0);
    for (unsigned p = 0; p < devices; ++p) {
      const bool add = extra && offset(p + 1) - offset(p) > base;
      solveOffset[p + 1] = solveOffset[p] + base + add;
      extra -= add;
    }
  }

  void split(unsigned start, unsigned end, bool coupled) {
    if (end - start < 2) return;
    const unsigned mid = (start + end) / 2;
    const auto first = order.begin() + offset(start), last = order.begin() + offset(end);
    const size_t target = offset(mid) - offset(start);
    const auto& plan = mesh.overset;
    Cost minimum{std::numeric_limits<size_t>::max(), 0};
    for (int d = 0; d < D; ++d) {
      auto coord = [&](size_t i) { return mesh.coord[D * i + d]; };
      double low = coord(*first), high = low;
      for (auto it = first; it != last; ++it) {
        side[*it] = Right;
        low = std::min(low, coord(*it));
        high = std::max(high, coord(*it));
      }
      if (low == high && d) continue;
      queue.clear();
      const size_t active = coupled ? solveOffset[mid] - solveOffset[start] : 0;
      size_t left[2] = {active, target - active};
      auto visit = [&](unsigned i) {
        if (side[i] == Right && queue.size() < target) {
          if (coupled) {
            auto& remaining = left[plan.kind[i] != 0];
            if (!remaining) return;
            --remaining;
          }
          side[i] = Left;
          queue.push_back(i);
        }
      };
      for (auto it = first; it != last; ++it)
        if (coord(*it) == low) visit(*it);
      auto next = first;
      for (size_t k = 0; queue.size() < target; ++k) {
        while (k == queue.size()) visit(*next++);
        const auto i = queue[k];
        if (coupled) {
          const auto r = receiverRow[i];
          if (r != ~0u)
            for (size_t a = plan.offsets[r]; a < plan.offsets[r + 1]; ++a) visit(plan.sources[a]);
          for (size_t a = reverse[i]; a < reverse[i + 1]; ++a) visit(dependent[a]);
        }
        for (unsigned j = mesh.row[i]; j < mesh.row[i + 1]; ++j) {
          const int edge = mesh.incident[j];
          visit(edge > 0 ? mesh.edges[edge - 1].right : mesh.edges[-edge - 1].left);
        }
      }
      Cost trial;
      for (auto it = first; it != last; ++it) {
        const auto i = *it;
        bool exposed = false;
        auto inspect = [&](unsigned j) {
          if (side[j] != Outside && side[i] != side[j]) {
            exposed = true;
            ++trial.cuts;
          }
        };
        for (unsigned a = mesh.row[i]; a < mesh.row[i + 1]; ++a) {
          const int e = mesh.incident[a];
          inspect(e > 0 ? mesh.edges[e - 1].right : mesh.edges[-e - 1].left);
        }
        for (unsigned a = mesh.boundary[i]; a < mesh.boundary[i + 1]; ++a) {
          const auto& f = mesh.faces[a];
          if (f.kind == Boundary::Periodic || f.kind == Boundary::Temperature) inspect(f.neighbor);
        }
        trial.ghosts += exposed;
        if (coupled) {
          // In one bisection there is only one other destination.
          for (size_t a = reverse[i]; a < reverse[i + 1]; ++a) {
            const auto dest = side[dependent[a]];
            if (dest != Outside && dest != side[i]) {
              ++trial.donors;
              break;
            }
          }
        }
      }
      if (trial < minimum) {
        minimum = trial;
        for (auto it = first; it != last; ++it) best[*it] = side[*it];
      }
    }
    auto left = first, right = first + target;
    queue.assign(first, last);
    for (auto i : queue) {
      side[i] = Outside;
      if (best[i] == Left) *left++ = i;
      else *right++ = i;
    }
    split(start, mid, coupled);
    split(mid, end, coupled);
  }

 public:
  Bisection(const Mesh& m, unsigned n) : mesh(m), devices(n), order(m.volume.size()), side(order.size()), best(order.size()) {
    std::iota(order.begin(), order.end(), 0u);
  }

  std::vector<unsigned> run(bool graph, Cost& before, Cost& after) {
    before = after = cost(mesh, order, devices);
    if (graph) {
      split(0, devices, false);
      after = cost(mesh, order, devices);
      if (!(after < before)) {
        std::iota(order.begin(), order.end(), 0u);
        after = before;
      }
      if (!mesh.overset.kind.empty() && devices > 1) {
        prepareOverset();
        auto original = order;
        std::iota(order.begin(), order.end(), 0u);
        split(0, devices, true);
        const auto coupled = cost(mesh, order, devices);
        if (coupled < after) after = coupled;
        else order = std::move(original);
      }
    }
    return std::move(order);
  }
};
}  // namespace graph
}  // namespace su2gpu
