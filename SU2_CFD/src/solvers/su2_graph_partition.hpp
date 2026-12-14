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
#include <numeric>
#include <utility>

namespace su2gpu {
namespace graph {

struct Cost {
  size_t ghosts = 0, cuts = 0;
  bool operator<(const Cost& other) const {
    return ghosts < other.ghosts || (ghosts == other.ghosts && cuts < other.cuts);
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
  auto request = [&](unsigned i, unsigned j) {
    const auto mask = uint64_t{1} << owner[i];
    if (owner[i] != owner[j] && !(destinations[j] & mask)) {
      destinations[j] |= mask;
      ++result.ghosts;
    }
  };
  for (const auto& edge : mesh.edges) {
    if (owner[edge.left] == owner[edge.right]) continue;
    ++result.cuts;
    request(edge.left, edge.right);
    request(edge.right, edge.left);
  }
  for (const auto& f : mesh.faces)
    if (f.kind == Boundary::Periodic || f.kind == Boundary::Temperature) request(f.node, f.neighbor);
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

  size_t offset(size_t p) const { return order.size() * p / devices; }

  void split(unsigned start, unsigned end) {
    if (end - start < 2) return;
    const unsigned mid = (start + end) / 2;
    const auto first = order.begin() + offset(start), last = order.begin() + offset(end);
    const size_t target = offset(mid) - offset(start);
    Cost minimum{order.size() + 1, 0};
    for (int d = 0; d < D; ++d) {
      auto coord = [&](size_t i) { return mesh.coord[D * i + d]; };
      double low = coord(*first), high = low;
      for (auto it = first; it != last; ++it) {
        side[*it] = Right;
        low = std::min(low, coord(*it));
        high = std::max(high, coord(*it));
      }
      if (low == high && minimum.ghosts <= order.size()) continue;
      queue.clear();
      auto visit = [&](unsigned i) {
        if (side[i] == Right && queue.size() < target) {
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
    split(start, mid);
    split(mid, end);
  }

 public:
  Bisection(const Mesh& m, unsigned n) : mesh(m), devices(n), order(m.volume.size()), side(order.size()), best(order.size()) {
    std::iota(order.begin(), order.end(), 0u);
  }

  std::vector<unsigned> run(bool graph, Cost& before, Cost& after) {
    before = after = cost(mesh, order, devices);
    if (graph) {
      split(0, devices);
      after = cost(mesh, order, devices);
      if (!(after < before)) {
        std::iota(order.begin(), order.end(), 0u);
        after = before;
      }
    }
    return std::move(order);
  }
};
}  // namespace graph
}  // namespace su2gpu
