/*!
 * \file CStaticOversetAssembly.cpp
 * \brief Assemble stationary overset stencils on disconnected SU2 volume grids.
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "../../include/solvers/CStaticOversetAssembly.hpp"
#include "../../../Common/include/geometry/CGeometry.hpp"

#include <array>
#include <climits>
#include <queue>
#include <tuple>

namespace SU2Overset {
namespace {
using std::vector;
using std::to_string;

void Fail(const std::string& message) {
  SU2_MPI::Error("Automatic overset assembly: " + message, CURRENT_FUNCTION);
}

/* The replicated geometry exists only during assembly. Gather individual
 * arrays instead of sending C++ objects or padding through MPI. */
template <class T>
vector<T> Gather(const vector<T>& local, SU2_MPI::Datatype datatype) {
  const int size = SU2_MPI::GetSize();
  const Index n = local.size();
  vector<Index> lengths(size);
  SU2_MPI::Allgather(&n, 1, MPI_UNSIGNED_LONG, lengths.data(), 1, MPI_UNSIGNED_LONG, SU2_MPI::GetComm());
  vector<int> counts(size), offsets(size);
  Index total = 0;
  for (int rank = 0; rank < size; ++rank) {
    if (lengths[rank] > INT_MAX - total) Fail("mesh exceeds MPI count limits. Use an external DCI file.");
    offsets[rank] = total;
    counts[rank] = lengths[rank];
    total += lengths[rank];
  }
  vector<T> result(total);
  SU2_MPI::Allgatherv(local.data(), n, datatype, result.data(), counts.data(), offsets.data(), datatype,
                      SU2_MPI::GetComm());
  return result;
}

enum Boundary : unsigned char { Artificial = 1, Physical = 2 };

struct Element {
  std::array<Index, 8> points{};
  unsigned short type, count;
};

struct Mesh {
  unsigned short dim;
  Index n;
  vector<su2double> coords;
  vector<unsigned char> boundary;
  vector<vector<Index>> neighbors;
  vector<Element> elements;

  Mesh(const CGeometry& geometry, const CConfig& config)
      : dim(geometry.GetnDim()), n(geometry.GetGlobal_nPointDomain()), coords(n * dim), boundary(n), neighbors(n) {
    if (dim != 2 && dim != 3) Fail("expected a two- or three-dimensional volume mesh.");
    const auto nodes = geometry.nodes;
    const Index nOwned = geometry.GetnPointDomain();
    vector<unsigned char> flags(nOwned);
    for (unsigned short m = 0; m < geometry.GetnMarker(); ++m) {
      const auto bc = config.GetMarker_All_KindBC(m);
      /* Symmetry end caps intersect both grids and must not seed a flood
       * through the inside of an extruded solid. */
      if (bc == SEND_RECEIVE || bc == INTERNAL_BOUNDARY || bc == SYMMETRY_PLANE) continue;
      for (Index v = 0; v < geometry.GetnVertex(m); ++v) {
        const auto p = geometry.vertex[m][v]->GetNode();
        if (p < nOwned) flags[p] |= bc == OVERSET_BOUNDARY ? Artificial : Physical;
      }
    }
    /* Reuse SU2's edge adjacency, including cross-partition neighbors. It
     * defines the flux stencil and avoids treating cell diagonals as edges. */
    vector<Index> graph;
    vector<su2double> xyz;
    for (Index p = 0; p < nOwned; ++p) {
      graph.push_back(nodes->GetGlobalIndex(p));
      graph.push_back(flags[p]);
      graph.push_back(nodes->GetnPoint(p));
      for (const auto q : nodes->GetPoints(p)) graph.push_back(nodes->GetGlobalIndex(q));
      for (unsigned short d = 0; d < dim; ++d) xyz.push_back(nodes->GetCoord(p, d));
    }
    const auto allGraph = Gather(graph, MPI_UNSIGNED_LONG);
    const auto allXYZ = Gather(xyz, MPI_DOUBLE);
    if (allXYZ.size() != n * dim) Fail("inconsistent number of owned mesh points.");
    Index pos = 0, coord = 0;
    while (pos < allGraph.size()) {
      const Index p = allGraph[pos++];
      if (p >= n || !neighbors[p].empty()) Fail("point IDs must be unique and contiguous.");
      boundary[p] = allGraph[pos++];
      const Index count = allGraph[pos++];
      if (!count) Fail("isolated point " + to_string(p));
      neighbors[p].assign(allGraph.begin() + pos, allGraph.begin() + pos + count);
      pos += count;
      for (unsigned short d = 0; d < dim; ++d) coords[p * dim + d] = allXYZ[coord++];
    }
    /* SU2 keeps copies of a volume element on several ranks. Only the
     * owner of its smallest global vertex emits the element. */
    vector<Index> local;
    for (Index i = 0; i < geometry.GetnElem(); ++i) {
      const auto* e = geometry.elem[i];
      const auto type = e->GetVTK_Type();
      const bool supported = dim == 2 ? (type == TRIANGLE || type == QUADRILATERAL)
                                      : (type == TETRAHEDRON || type == HEXAHEDRON || type == PRISM || type == PYRAMID);
      if (!supported || e->GetnNodes() > 8) Fail("unsupported volume element type " + to_string(type));
      Index smallest = e->GetNode(0);
      for (unsigned short j = 1; j < e->GetnNodes(); ++j) {
        if (nodes->GetGlobalIndex(e->GetNode(j)) < nodes->GetGlobalIndex(smallest)) smallest = e->GetNode(j);
      }
      if (smallest >= nOwned) continue;
      local.push_back(type);
      local.push_back(e->GetnNodes());
      for (unsigned short j = 0; j < e->GetnNodes(); ++j) local.push_back(nodes->GetGlobalIndex(e->GetNode(j)));
    }
    const auto all = Gather(local, MPI_UNSIGNED_LONG);
    pos = 0;
    while (pos < all.size()) {
      Element e;
      e.type = all[pos++];
      e.count = all[pos++];
      std::copy_n(all.begin() + pos, e.count, e.points.begin());
      pos += e.count;
      elements.push_back(e);
    }
    /* Do not depend on MPI partition order when ADT encounters shared faces. */
    std::sort(elements.begin(), elements.end(), [](const Element& a, const Element& b) {
      return std::tie(a.type, a.points) < std::tie(b.type, b.points);
    });
  }
};

/* Label each connected component using volume edges, never spatial proximity.
 * Exactly one component has no artificial boundary and acts as the background. */
vector<Index> Components(const Mesh& mesh, Index& background, Index& count) {
  vector<Index> labels(mesh.n, mesh.n);
  count = 0;
  background = mesh.n;
  for (Index p = 0; p < mesh.n; ++p) {
    if (labels[p] != mesh.n) continue;
    std::queue<Index> front;
    labels[p] = count;
    front.push(p);
    bool artificial = false;
    while (!front.empty()) {
      const Index q = front.front();
      front.pop();
      artificial |= (mesh.boundary[q] & Artificial) != 0;
      for (const Index r : mesh.neighbors[q]) {
        if (labels[r] != mesh.n) continue;
        labels[r] = count;
        front.push(r);
      }
    }
    if (!artificial) {
      if (background != mesh.n) Fail("more than one component without MARKER_OVERSET.");
      background = count;
    }
    ++count;
  }
  if (background == mesh.n || count < 2)
    Fail("expected one background grid and at least one disconnected grid with MARKER_OVERSET.");
  return labels;
}

/* Each search uses only elements with an entirely admissible donor stencil.
 * The ADT returns weights in the same order as the supplied element nodes. */
template <class Predicate>
std::unique_ptr<CADTElemClass> SearchTree(Mesh& mesh, Predicate valid) {
  vector<Index> connectivity, ids;
  vector<unsigned short> types;
  for (Index i = 0; i < mesh.elements.size(); ++i) {
    const auto& e = mesh.elements[i];
    const auto end = e.points.begin() + e.count;
    if (!std::all_of(e.points.begin(), end, valid)) continue;
    connectivity.insert(connectivity.end(), e.points.begin(), end);
    ids.push_back(i);
    types.push_back(e.type);
  }
  if (ids.empty()) Fail("no eligible donor elements. Increase the overlap or refine the mesh.");
  vector<unsigned short> markers(ids.size(), 0);
  return std::make_unique<CADTElemClass>(mesh.dim, mesh.coords, connectivity, types, markers, ids, false);
}

bool Locate(const Mesh& mesh, CADTElemClass& tree, Index p, Row* row = nullptr) {
  unsigned short marker;
  Index id;
  int rank;
  su2double param[3], weights[8];
  if (!tree.DetermineContainingElement(&mesh.coords[p * mesh.dim], marker, id, rank, param, weights)) return false;
  if (!row) return true;
  const auto& e = mesh.elements[id];
  row->receiver = p;
  double sum = 0;
  for (unsigned short j = 0; j < e.count; ++j) {
    double w = SU2_TYPE::GetValue(weights[j]);
    if (!std::isfinite(w) || w < -1e-9 || w > 1.0 + 1e-9) Fail("invalid shape function at point " + to_string(p));
    /* The ADT allows roundoff just outside an element on shared faces. */
    if (w <= 0) continue;
    row->donors.emplace_back(e.points[j], w);
    sum += w;
  }
  if (std::abs(sum - 1.0) > 1e-8) Fail("invalid interpolation weight sum at point " + to_string(p));
  for (auto& donor : row->donors) donor.second /= sum;
  return true;
}
}  // namespace

Connectivity Assemble(const CGeometry& geometry, const CConfig& config) {
  Mesh mesh(geometry, config);
  Index background, count;
  const auto component = Components(mesh, background, count);
  const auto isBackground = [&](Index p) { return component[p] == background; };
  Connectivity result;
  vector<bool> fringe(mesh.n), protectedDonor(mesh.n);
  for (Index p = 0; p < mesh.n; ++p) {
    if (!(mesh.boundary[p] & Artificial)) continue;
    fringe[p] = true;
    for (const auto q : mesh.neighbors[p]) fringe[q] = true;
  }
  {
    auto donors = SearchTree(mesh, isBackground);
    for (Index p = 0; p < mesh.n; ++p) {
      if (!fringe[p]) continue;
      if (mesh.boundary[p] & Physical)
        Fail("artificial fringe reaches a physical boundary at point " + to_string(p));
      Row row;
      if (!Locate(mesh, *donors, p, &row)) Fail("no background donor for artificial fringe point " + to_string(p));
      for (const auto& donor : row.donors) protectedDonor[donor.first] = true;
      result.rows.push_back(std::move(row));
    }
  }

  /* The eligible part of the fitted grids forms a barrier. Flood only
   * through uncovered background vertices from the outside. Unreachable
   * regions include solid interiors, where point-in-fluid searches fail. */
  auto donors = SearchTree(mesh, [&](Index p) { return !isBackground(p) && !fringe[p]; });
  enum State : unsigned char { Unvisited, Covered, Exterior, Margin, FirstRing, SecondRing };
  vector<State> state(mesh.n, Unvisited);
  std::queue<Index> front;
  vector<Index> interface;
  for (Index p = 0; p < mesh.n; ++p) {
    if (!isBackground(p)) continue;
    if (!protectedDonor[p] && Locate(mesh, *donors, p)) state[p] = Covered;
    if (mesh.boundary[p] & Physical) {
      if (state[p] == Covered) Fail("fitted grid reaches the background boundary at point " + to_string(p));
      state[p] = Exterior;
      front.push(p);
    }
  }
  if (front.empty()) Fail("background grid has no outer physical boundary for flood filling.");
  while (!front.empty()) {
    const Index p = front.front();
    front.pop();
    for (const auto q : mesh.neighbors[p]) {
      if (state[q] == Unvisited) {
        state[q] = Exterior;
        front.push(q);
      } else if (state[q] == Covered) {
        state[q] = Margin;
        interface.push_back(q);
      }
    }
  }
  /* Reserve two eligible layers before blanking the covered interior. */
  for (const Index p : interface) {
    for (const auto q : mesh.neighbors[p]) {
      if (state[q] == Unvisited) Fail("overlap too thin for a second background fringe at point " + to_string(q));
      if (state[q] == Covered) state[q] = Margin;
    }
  }
  for (Index p = 0; p < mesh.n; ++p) {
    if (!isBackground(p)) continue;
    if (protectedDonor[p] && state[p] != Exterior)
      Fail("a background donor is trapped behind the cut at point " + to_string(p));
    if (state[p] == Covered || state[p] == Unvisited) result.holes.push_back(p);
  }
  /* On jagged fronts some margin points are farther than two edges from
   * every hole. Keep them active by growing the actual fringe outwards. */
  for (const Index p : result.holes) {
    for (const auto q : mesh.neighbors[p]) {
      if (state[q] == Margin) state[q] = FirstRing;
    }
  }
  for (Index p = 0; p < mesh.n; ++p) {
    if (state[p] != FirstRing) continue;
    for (const auto q : mesh.neighbors[p]) {
      if (state[q] == Margin) state[q] = SecondRing;
    }
  }
  vector<Index> first(count), second(count);
  for (Index p = 0; p < mesh.n; ++p) {
    if (state[p] != FirstRing && state[p] != SecondRing) continue;
    Row row;
    if (!Locate(mesh, *donors, p, &row)) Fail("no fitted-grid donor for background point " + to_string(p));
    const auto grid = component[row.donors.front().first];
    ++(state[p] == FirstRing ? first : second)[grid];
    result.rows.push_back(std::move(row));
  }
  for (Index grid = 0; grid < count; ++grid) {
    if (grid != background && (!first[grid] || !second[grid]))
      Fail("insufficient overlap for two background fringe layers on component " + to_string(grid));
  }
  std::sort(result.rows.begin(), result.rows.end(), [](const Row& a, const Row& b) { return a.receiver < b.receiver; });
  return result;
}
}  // namespace SU2Overset
