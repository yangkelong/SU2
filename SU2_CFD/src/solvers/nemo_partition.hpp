/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

#include "nemo_device.hpp"

namespace su2gpu::nemo {

// Preserve the initialized geometry's message order. Filter by pair, not by
// rank-local markers: a corner may participate once in each of several pairs.
inline void BuildPeriodic(const CGeometry& g, const CConfig& c, Mesh& mesh) {
  const unsigned count = c.GetnMarker_Periodic()/2;
  if (!count) return;
  auto& part = mesh.mpi;
  part.pairs.resize(count);
  mesh.fullVolume = mesh.volume;
  const auto n = g.GetnPoint();
  mesh.periodicIndex.resize(n, -1);
  mesh.periodicMask.resize(n);
  mesh.degree.resize(n);
  for (unsigned i = 0; i < n; ++i) {
    mesh.fullVolume[i] += g.nodes->GetPeriodicVolume(i);
    mesh.periodicMask[i] = g.nodes->GetPeriodicBoundary(i);
    mesh.degree[i] = g.nodes->GetnNeighbor(i);
  }
  auto map = [&](unsigned pair, bool send) {
    auto& link = part.pairs[pair];
    auto& indices = send ? link.nodes.send : link.nodes.recv;
    auto& transfers = send ? link.nodes.sends : link.nodes.receives;
    const int peers = send ? g.nPeriodicSend : g.nPeriodicRecv;
    const auto* starts = send ? g.nPoint_PeriodicSend : g.nPoint_PeriodicRecv;
    const auto* points = send ? g.Local_Point_PeriodicSend : g.Local_Point_PeriodicRecv;
    std::vector<unsigned> unique;
    for (int p = 0; p < peers; ++p) {
      const auto start = indices.size();
      for (int q = starts[p]; q < starts[p+1]; ++q) {
        const unsigned marker = send ? c.GetMarker_All_PerBound(g.Local_Marker_PeriodicSend[q])
                                     : g.Local_Marker_PeriodicRecv[q];
        if (!marker || marker > 2*count || points[q] >= mesh.owned)
          SU2_MPI::Error("Invalid NEMO periodic marker or point.", CURRENT_FUNCTION);
        if ((marker - 1) % count != pair) continue;
        const unsigned i = points[q];
        indices.push_back(i);
        if (!send) {
          // The receive list identifies the SENDING face. SU2 freezes the
          // receiver of the second half during the implicit solve.
          link.passive.push_back(marker > count);
          if (mesh.periodicIndex[i] < 0) {
            mesh.periodicIndex[i] = mesh.periodicNodes.size();
            mesh.periodicNodes.push_back(i);
          }
        }
      }
      if (indices.size() != start)
        transfers.push_back({send ? g.Neighbors_PeriodicSend[p] : g.Neighbors_PeriodicRecv[p],
                             start, indices.size() - start});
    }
    unique = indices;
    std::sort(unique.begin(), unique.end());
    if (std::adjacent_find(unique.begin(), unique.end()) != unique.end())
      SU2_MPI::Error("NEMO periodic boundaries need one-to-one matches per marker pair.", CURRENT_FUNCTION);
    part.periodicSize = std::max(part.periodicSize, indices.size());
    return unique;
  };
  for (unsigned k = 0; k < count; ++k) {
    const auto sends = map(k, true);
    if (sends != map(k, false))
      SU2_MPI::Error("Non-reciprocal NEMO periodic markers.", CURRENT_FUNCTION);
  }
}

// Global IDs identify the same interface edge on both ranks even if local
// numbering, edge orientation and the order of neighbor visits differ.
inline void BuildPartition(const CGeometry& g, const CConfig& config, Mesh& mesh) {
#ifdef HAVE_MPI
  const int ranks = SU2_MPI::GetSize();
  if (ranks == 1) return;
  auto& part = mesh.mpi;
  part.active = true;
  part.communicator = MPI_Comm_c2f(SU2_MPI::GetComm());
  auto& halo = part.nodes;
  std::vector<int> owners(g.GetnPoint() - mesh.owned, -1);
  for (int k = 0; k < g.nP2PSend; ++k) {
    const size_t begin = halo.send.size();
    for (int i = g.nPoint_P2PSend[k]; i < g.nPoint_P2PSend[k + 1]; ++i) {
      const auto point = g.Local_Point_P2PSend[i];
      if (point >= mesh.owned) SU2_MPI::Error("Nonlocal NEMO send point.", CURRENT_FUNCTION);
      halo.send.push_back(point);
    }
    halo.sends.push_back({g.Neighbors_P2PSend[k], begin, halo.send.size() - begin});
  }
  for (int k = 0; k < g.nP2PRecv; ++k) {
    const size_t begin = halo.recv.size();
    const int peer = g.Neighbors_P2PRecv[k];
    for (int i = g.nPoint_P2PRecv[k]; i < g.nPoint_P2PRecv[k + 1]; ++i) {
      const auto point = g.Local_Point_P2PRecv[i];
      if (point < mesh.owned || point >= g.GetnPoint() || owners[point - mesh.owned] >= 0)
        SU2_MPI::Error("Invalid or duplicate NEMO halo point.", CURRENT_FUNCTION);
      owners[point - mesh.owned] = peer;
      halo.recv.push_back(point);
    }
    halo.receives.push_back({peer, begin, halo.recv.size() - begin});
  }
  if (halo.recv.size() != owners.size()) SU2_MPI::Error("Incomplete NEMO state halo.", CURRENT_FUNCTION);
  if (!config.GetMUSCL_Flow()) return;
  using Key = std::tuple<unsigned long, unsigned long, unsigned>;
  std::vector<std::vector<Key>> cross(ranks);
  for (unsigned e = 0; e < mesh.edges.size(); ++e) {
    const auto& edge = mesh.edges[e];
    const bool right = edge.right < mesh.owned;
    if ((edge.left < mesh.owned) == right) continue;
    const int peer = owners[(right ? edge.left : edge.right) - mesh.owned];
    const auto l = g.nodes->GetGlobalIndex(edge.left), r = g.nodes->GetGlobalIndex(edge.right);
    cross[peer].emplace_back(std::min(l, r), std::max(l, r), 2 * e + unsigned(right));
  }

  auto& sides = part.sides;
  std::vector<unsigned long> counts(ranks), other(ranks);
  for (int p = 0; p < ranks; ++p) counts[p] = cross[p].size();
  MPI_Alltoall(counts.data(), 1, MPI_UNSIGNED_LONG, other.data(), 1, MPI_UNSIGNED_LONG, SU2_MPI::GetComm());
  for (int p = 0; p < ranks; ++p) {
    if (counts[p] != other[p]) SU2_MPI::Error("NEMO interface edge count mismatch.", CURRENT_FUNCTION);
    if (!counts[p]) continue;
    std::sort(cross[p].begin(), cross[p].end());
    sides.sends.push_back({p, sides.send.size(), cross[p].size()});
    sides.receives.push_back({p, sides.recv.size(), cross[p].size()});
    for (const auto& item : cross[p]) {
      const auto local = std::get<2>(item);
      sides.send.push_back(local);
      sides.recv.push_back(local ^ 1u);
    }
  }
#else
  (void)g;
  (void)config;
  (void)mesh;
#endif
}

}  // namespace su2gpu::nemo
