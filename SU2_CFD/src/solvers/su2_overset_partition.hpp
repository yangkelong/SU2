/*!
 * \file su2_overset_partition.hpp
 * \brief Project a static point operator onto an arbitrary device ordering.
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once
#include "../../include/solvers/CEulerGPU.hpp"
#include <limits>
#include <unordered_map>

namespace su2gpu {
/* Each destination requests one source only once, even if used by multiple
 * stencils. Slots are independent of SU2 geometric and Krylov halos. */
inline std::vector<OversetPlan> partitionOverset(const OversetPlan& input,
                                                const std::vector<unsigned>& position, unsigned devices) {
  const size_t n = position.size();
  auto owner = [&](size_t i) -> unsigned { return ((i + 1) * devices - 1) / n; };
  auto begin = [&](size_t p) { return n * p / devices; };
  std::vector<OversetPlan> plans(devices);
  std::vector<std::unordered_map<unsigned, unsigned>> slots(devices);
  for (auto& plan : plans) {
    plan.peers.resize(devices);
    plan.offsets.push_back(0);
  }
  for (size_t r = 0; r < input.receivers.size(); ++r) {
    const auto receiver = position[input.receivers[r]], dst = owner(receiver);
    const size_t owned = begin(dst + 1) - begin(dst);
    auto& plan = plans[dst];
    plan.receivers.push_back(receiver - begin(dst));
    for (unsigned a = input.offsets[r]; a < input.offsets[r + 1]; ++a) {
      const auto j = position[input.sources[a]], src = owner(j);
      if (src == dst) {
        plan.sources.push_back(j - begin(src));
      } else {
        const auto slot = slots[dst].emplace(j, plan.remote);
        if (slot.second) {
          plans[src].peers[dst].send.push_back(j - begin(src));
          plan.peers[src].recv.push_back(plan.remote++);
        }
        plan.sources.push_back(owned + slot.first->second);
      }
      plan.weights.push_back(input.weights[a]);
    }
    plan.offsets.push_back(plan.sources.size());
  }
  return plans;
}
}  // namespace su2gpu
