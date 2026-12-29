/*!
 * \file su2_mpi_mesh.hpp
 * \brief Extend SU2's local mesh with the remote rows needed by the CUDA stencil.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once
#include <cstring>
#include <unordered_map>
#include <type_traits>

namespace su2gpu {

/* Communication here is limited to preprocessing. References on the wire are
 * (rank, owned row), never indices into another process's ghost arrays. */
class MpiMesh {
  using Key = uint64_t;
  using Bytes = std::vector<char>;
  MPI_Comm comm = SU2_MPI::GetComm();
  int rank = SU2_MPI::GetRank(), size = SU2_MPI::GetSize();
  unsigned owned;
  std::vector<Key> keys;
  std::unordered_map<Key, unsigned> ghosts;
  struct Match {
    unsigned source, target, pair;
    bool passive;
    double expected[3];
  };
  std::vector<std::vector<Match>> matches;
  static Key key(int p, unsigned i) { return (Key(p) << 32) | i; }
  static void check(bool ok) {
    if (!ok) SU2_MPI::Error("Inconsistent distributed CUDA mesh or halo message.", CURRENT_FUNCTION);
  }
  template <class T>
  static void put(Bytes& b, const T& x) {
    static_assert(std::is_trivially_copyable<T>::value);
    size_t i = b.size();
    b.resize(i + sizeof(T));
    std::memcpy(b.data() + i, &x, sizeof(T));
  }
  template <class T>
  static T take(const Bytes& b, size_t& pos) {
    T x;
    check(pos + sizeof(T) <= b.size());
    std::memcpy(&x, b.data() + pos, sizeof(T));
    pos += sizeof(T);
    return x;
  }
  template <class T>
  std::vector<std::vector<T>> swapLists(const std::vector<std::vector<T>>& out) const {
    std::vector<int> send(size), recv(size);
    for (int p = 0; p < size; ++p) {
      check(out[p].size() <= INT_MAX / sizeof(T));
      send[p] = out[p].size() * sizeof(T);
    }
    MPI_Alltoall(send.data(), 1, MPI_INT, recv.data(), 1, MPI_INT, comm);
    std::vector<std::vector<T>> in(size);
    std::vector<MPI_Request> req(2 * size, MPI_REQUEST_NULL);
    for (int p = 0; p < size; ++p) {
      if (recv[p]) {
        in[p].resize(recv[p] / sizeof(T));
        MPI_Irecv(in[p].data(), recv[p], MPI_BYTE, p, 41, comm, &req[p]);
      }
      if (send[p]) MPI_Isend(out[p].data(), send[p], MPI_BYTE, p, 41, comm, &req[size+p]);
    }
    MPI_Waitall(req.size(), req.data(), MPI_STATUSES_IGNORE);
    return in;
  }
  unsigned index(Key k) {
    if (int(k >> 32) == rank) {
      check(unsigned(k) < owned);
      return unsigned(k);
    }
    check(int(k >> 32) >= 0 && int(k >> 32) < size && keys.size() < UINT_MAX);
    auto result = ghosts.emplace(k, unsigned(keys.size()));
    if (result.second) keys.push_back(k);
    return result.first->second;
  }

 public:
  MpiMesh(CGeometry* g, bool enabled) : owned(g->GetnPointDomain()), matches(size) {
    if (!enabled) return;
    keys.resize(g->GetnPoint(), UINT64_MAX);
    for (unsigned i = 0; i < owned; ++i) keys[i] = key(rank, i);
    if (size == 1) return;
    std::vector<std::vector<unsigned>> ids(size);
    for (int k = 0; k < g->nP2PSend; ++k)
      for (int i = g->nPoint_P2PSend[k]; i < g->nPoint_P2PSend[k+1]; ++i)
        ids[g->Neighbors_P2PSend[k]].push_back(g->Local_Point_P2PSend[i]);
    auto remote = swapLists(ids);
    for (int k = 0; k < g->nP2PRecv; ++k) {
      int p = g->Neighbors_P2PRecv[k], start = g->nPoint_P2PRecv[k];
      check(remote[p].size() == size_t(g->nPoint_P2PRecv[k+1] - start));
      for (unsigned j = 0; j < remote[p].size(); ++j) {
        unsigned i = g->Local_Point_P2PRecv[start+j];
        check(i >= owned && i < keys.size());
        keys[i] = key(p, remote[p][j]);
        ghosts.emplace(keys[i], i);
      }
    }
    check(ghosts.size() == keys.size() - owned);
  }

  unsigned donor(int p, unsigned i, const Face& f, const double* expected) {
    matches[p].push_back({f.node, i, f.pair, f.passive, {expected[0], expected[1], expected[2]}});
    return index(key(p, i));
  }

  void extend(Options& o, Mesh& m, unsigned dim, const double* initial, std::vector<double>& state) {
    if (o.periodic) {
      auto incoming = swapLists(matches);
      for (int p = 0; p < size; ++p) {
        for (const auto& x : incoming[p]) {
          check(x.target < owned);
          double error = 0;
          for (unsigned d = 0; d < dim; ++d) {
            double diff = m.coord[size_t(x.target) * dim + d] - x.expected[d];
            error += diff * diff;
          }
          bool reciprocal = false;
          for (unsigned a = m.boundary[x.target]; a < m.boundary[x.target+1]; ++a) {
            const auto& f = m.faces[a];
            if (f.kind == Boundary::Periodic && f.pair == x.pair && f.passive != x.passive &&
                keys[f.neighbor] == key(p, x.source)) reciprocal = true;
          }
          if (!reciprocal || !(error <= 1e-12))
            SU2_MPI::Error("Invalid remote CUDA periodic pair or transform.", CURRENT_FUNCTION);
        }
      }
    }
    const unsigned n = dim + 2;
    state.assign(initial, initial + size_t(n)*owned);
    o.mpiComm = MPI_Comm_c2f(comm);
    o.mpiRank = rank;
    m.offsets.resize(size+1);
    MPI_Allgather(&owned, 1, MPI_UNSIGNED, m.offsets.data()+1, 1, MPI_UNSIGNED, comm);
    std::partial_sum(m.offsets.begin(), m.offsets.end(), m.offsets.begin());
    const bool stencil = o.viscous || o.muscl || !m.physical.empty();
    const unsigned firstRing = keys.size();
    std::vector<std::vector<unsigned>> ask(size);
    // Fetch the full periodic equivalence class before constructing the second ring.
    if (stencil && o.periodic) {
      for (size_t start = owned;;) {
        size_t end = keys.size();
        int local = end != start, any = 0;
        MPI_Allreduce(&local, &any, 1, MPI_INT, MPI_MAX, comm);
        if (!any) break;
        for (size_t i = start; i < end; ++i) ask[keys[i]>>32].push_back(unsigned(keys[i]));
        auto req = swapLists(ask);
        std::vector<std::vector<Key>> answer(size);
        for (int p = 0; p < size; ++p) {
          for (auto i : req[p]) {
            check(i < owned);
            for (unsigned a = m.boundary[i]; a < m.boundary[i+1]; ++a)
              if (m.faces[a].kind == Boundary::Periodic) answer[p].push_back(keys[m.faces[a].neighbor]);
          }
          ask[p].clear();
        }
        for (auto& list : swapLists(answer)) for (auto k : list) index(k);
        start = end;
      }
    }
    o.stencil = stencil ? keys.size() : owned;
    auto fields = {&m.volume, &m.fullVolume, &m.distance, &m.sharp, &m.maxLength, &m.eddy, &m.blend};
    // Phase zero requests full rows where stencils are needed. Phase one
    // requests only nodal data for the additional outer ring.
    for (unsigned round = 0, start = owned; round < 2; ++round) {
      const unsigned end = keys.size();
      const bool rows = round == 0 && stencil;
      for (unsigned j = start; j < end; ++j) {
        int p = keys[j] >> 32;
        ask[p].push_back(unsigned(keys[j]));
      }
      auto req = swapLists(ask);
      std::vector<Bytes> answer(size);
      for (int p = 0; p < size; ++p) {
        ask[p].clear();
        auto& b = answer[p];
        for (auto i : req[p]) {
          check(i < owned);
          for (auto f : fields) if (!f->empty()) put(b, (*f)[i]);
          if (!m.physical.empty()) put(b, m.physical[i]);
          if (o.overset) put(b, m.overset.kind[i]);
          if (o.periodic) put(b, m.periodicNode[i]);
          for (unsigned k = 0; k < dim; ++k) put(b, m.coord[size_t(i)*dim+k]);
          for (unsigned k = 0; k < n; ++k) put(b, state[size_t(i)*n+k]);
          for (unsigned k = 0; k < o.scalars; ++k) put(b, m.scalar[size_t(i)*o.scalars+k]);
          if (!rows) continue;
          put(b, m.row[i+1] - m.row[i]);
          for (unsigned a = m.row[i]; a < m.row[i+1]; ++a) {
            int id = m.incident[a];
            auto e = m.edges[std::abs(id)-1];
            put(b, keys[id > 0 ? e.right : e.left]);
            for (unsigned d = 0; d < dim; ++d) put(b, id > 0 ? e.normal[d] : -e.normal[d]);
          }
          put(b, m.boundary[i+1] - m.boundary[i]);
          for (unsigned a = m.boundary[i]; a < m.boundary[i+1]; ++a) {
            const auto& face = m.faces[a];
            put(b, face);
            if (face.kind == Boundary::Periodic || face.kind == Boundary::Temperature) put(b, keys[face.neighbor]);
          }
        }
      }
      auto data = swapLists(answer);
      for (auto f : fields) if (!f->empty()) f->resize(end);
      if (!m.physical.empty()) m.physical.resize(end);
      if (o.overset) m.overset.kind.resize(end);
      if (o.periodic) m.periodicNode.resize(end);
      m.coord.resize(size_t(dim)*end);
      state.resize(size_t(n)*end);
      m.scalar.resize(size_t(o.scalars)*end);
      std::vector<size_t> offsets(size);
      for (unsigned j = start; j < end; ++j) {
        int p = keys[j]>>32;
        auto& b = data[p];
        auto& pos = offsets[p];
        for (auto f : fields) if (!f->empty()) (*f)[j] = take<double>(b,pos);
        if (!m.physical.empty()) m.physical[j] = take<unsigned char>(b,pos);
        if (o.overset) m.overset.kind[j] = take<unsigned char>(b,pos);
        if (o.periodic) m.periodicNode[j] = take<unsigned char>(b,pos);
        for (unsigned k = 0; k < dim; ++k) m.coord[size_t(j)*dim+k] = take<double>(b,pos);
        for (unsigned k = 0; k < n; ++k) state[size_t(j)*n+k] = take<double>(b,pos);
        for (unsigned k = 0; k < o.scalars; ++k) m.scalar[size_t(j)*o.scalars+k] = take<double>(b,pos);
        if (!rows) continue;
        unsigned degree = take<unsigned>(b,pos);
        for (unsigned k = 0; k < degree; ++k) {
          Edge e{};
          e.left = j;
          e.right = index(take<Key>(b,pos));
          for (unsigned d = 0; d < dim; ++d) e.normal[d] = take<double>(b,pos);
          check(m.edges.size() < INT_MAX && m.incident.size() < UINT_MAX);
          m.edges.push_back(e);
          m.incident.push_back(m.edges.size());
        }
        m.row.push_back(m.incident.size());
        unsigned faces = take<unsigned>(b,pos);
        for (unsigned k = 0; k < faces; ++k) {
          auto face = take<Face>(b,pos);
          face.node = j;
          face.monitor = -1;
          if (face.kind == Boundary::Periodic || face.kind == Boundary::Temperature)
            face.neighbor = index(take<Key>(b,pos));
          m.faces.push_back(face);
          if (!m.mixsur.empty()) m.mixsur.emplace_back();
        }
        m.boundary.push_back(m.faces.size());
      }
      for (int p = 0; p < size; ++p) check(offsets[p] == data[p].size());
      start = end;
    }
    if (o.amgx) {
      m.globalRows.reserve(keys.size());
      for (Key k : keys) m.globalRows.push_back(m.offsets[k >> 32] + unsigned(k));
    }
    o.nodes = keys.size();
    o.faces = m.faces.size();
    // Each peer has one regular slice (first ring followed by ring two)
    // and a separate slice per periodic direction. Preserve receive order.
    m.peers.resize(size);
    for (unsigned slice = 0; slice <= o.periodicPairs + 1; ++slice) {
      auto add = [&](unsigned j) {
        if (j < owned) return;
        auto p = keys[j]>>32;
        m.peers[p].recv.push_back(j);
        ask[p].push_back(unsigned(keys[j]));
      };
      if (slice < 2) {
        for (unsigned j = slice ? firstRing : owned; j < (slice ? o.nodes : firstRing); ++j) add(j);
      } else {
        for (const auto& f : m.faces) if (f.node < owned && f.kind == Boundary::Periodic && f.pair == slice-2)
          add(f.neighbor);
      }
      auto send = swapLists(ask);
      for (int p = 0; p < size; ++p) {
        auto& peer = m.peers[p];
        peer.send.insert(peer.send.end(), send[p].begin(), send[p].end());
        peer.sendEnd.push_back(peer.send.size());
        peer.recvEnd.push_back(peer.recv.size());
        ask[p].clear();
      }
    }
    int slip = o.slip;
    MPI_Allreduce(MPI_IN_PLACE, &slip, 1, MPI_INT, MPI_MAX, comm);
    o.slip = slip;
  }
};
}  // namespace su2gpu
