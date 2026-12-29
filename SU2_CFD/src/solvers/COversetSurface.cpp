/*!
 * \file COversetSurface.cpp
 * \brief Conservative accounting of unique wall panels (not a volume flux correction).
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "../../include/solvers/CStaticOverset.hpp"
#include "../../../Common/include/geometry/CGeometry.hpp"
#include "../../../Common/include/toolboxes/geometry_toolbox.hpp"

#include <climits>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>

namespace {
using Id = unsigned long;
using Vec = std::array<double, 3>;
using Weight = CStaticOverset::WallWeight;
using std::vector;

void Fail(const std::string& msg) { SU2_MPI::Error("Overset surface: " + msg, CURRENT_FUNCTION); }

/* Only solid vertices (or the fallback wall faces) are replicated at startup. */
template <class T>
vector<T> Collect(const vector<T>& src, SU2_MPI::Datatype type) {
  const auto size = SU2_MPI::GetSize();
  const auto comm = SU2_MPI::GetComm();
  const Id n = src.size();
  vector<Id> lengths(size);
  SU2_MPI::Allgather(&n, 1, MPI_UNSIGNED_LONG, lengths.data(), 1, MPI_UNSIGNED_LONG, comm);
  vector<int> counts(size), offsets(size);
  int total = 0;
  for (int i = 0; i < size; ++i) {
    if (lengths[i] > static_cast<Id>(INT_MAX - total)) Fail("surface exceeds MPI count limit");
    offsets[i] = total;
    counts[i] = lengths[i];
    total += counts[i];
  }
  vector<T> data(total);
  if (total) SU2_MPI::Allgatherv(src.data(), n, type, data.data(), counts.data(), offsets.data(), type, comm);
  return data;
}

struct Vertex {
  Vec xyz{};
  bool symmetry = false;
  Weight* local = nullptr;
};

/* A marker can contain several planes and an open edge can be a MIXSUR
 * stitch between grids. Keep the incident face normals at each open end,
 * without averaging across corners or requiring matching marker names. */
void CheckSymmetryEdges(const CGeometry& geo, const CConfig& cfg, const std::unordered_map<Id, Vertex>& vertices,
                        const vector<std::pair<Id, Id>>& open) {
  if (open.empty()) return;
  using namespace GeometryToolbox;
  struct Side {
    Id next;
    Vec normal;
  };
  std::unordered_map<Id, vector<Side>> sides;
  for (const auto& edge : open) {
    sides.try_emplace(edge.first);
    sides.try_emplace(edge.second);
  }
  vector<double> local;
  const auto nodes = geo.nodes;
  for (unsigned short m = 0; m < geo.GetnMarker(); ++m) {
    if (cfg.GetMarker_All_KindBC(m) != SYMMETRY_PLANE) continue;
    for (Id i = 0; i < geo.GetnElem_Bound(m); ++i) {
      const auto* face = geo.bound[m][i];
      const auto n = face->GetnNodes();
      for (unsigned j = 0; j < n; ++j) {
        const auto p = face->GetNode(j);
        if (p >= geo.GetnPointDomain()) continue;
        const auto id = nodes->GetGlobalIndex(p);
        if (!sides.count(id)) continue;
        const auto q = face->GetNode((j+1)%n), r = face->GetNode((j+n-1)%n);
        Vec u, v, normal;
        for (unsigned d = 0; d < 3; ++d) {
          u[d] = SU2_TYPE::GetValue(nodes->GetCoord(q,d) - nodes->GetCoord(p,d));
          v[d] = SU2_TYPE::GetValue(nodes->GetCoord(r,d) - nodes->GetCoord(p,d));
        }
        CrossProduct(u.data(), v.data(), normal.data());
        const auto length = Norm(3, normal.data());
        if (!(length > 0 && std::isfinite(length))) Fail("degenerate symmetry face at " + std::to_string(id));
        local.push_back(id);
        local.push_back(nodes->GetGlobalIndex(q));
        for (auto x : normal) local.push_back(x / length);
      }
    }
  }
  const auto records = Collect(local, MPI_DOUBLE);
  for (Id k = 0; k < records.size(); k += 5)
    sides.at(static_cast<Id>(records[k])).push_back(
        {static_cast<Id>(records[k+1]), {records[k+2], records[k+3], records[k+4]}});

  auto onSymmetry = [&](Id a, Id b) {
    const auto& x = vertices.at(a).xyz;
    const auto& y = vertices.at(b).xyz;
    Vec delta;
    Distance(3, x.data(), y.data(), delta.data());
    const double roundoff = 64 * std::numeric_limits<double>::epsilon() * std::max(Norm(3, x.data()), Norm(3, y.data()));
    const double tolerance = roundoff + 1.e-9 * Norm(3, delta.data());
    for (const auto& u : sides.at(a)) {
      for (const auto& v : sides.at(b)) {
        if (u.next == b || v.next == a) return true;
        if (std::abs(DotProduct(3, u.normal.data(), v.normal.data())) >= 1 - 1.e-12 &&
            std::abs(DotProduct(3, u.normal.data(), delta.data())) <= tolerance &&
            std::abs(DotProduct(3, v.normal.data(), delta.data())) <= tolerance) return true;
      }
    }
    return false;
  };
  for (const auto& edge : open)
    if (!onSymmetry(edge.first, edge.second))
      Fail("open edge away from symmetry " + std::to_string(edge.first) + " " + std::to_string(edge.second));
}

/* Integrate shape functions times dS, n dS and their first moments. Here
 * n points from solid to fluid. Use the same nodes for plotting and loads. */
double Integrate(const std::array<Vertex*, 4>& v, unsigned short n) {
  double area = 0;
  auto sample = [&](const std::array<double, 4>& shape, const std::array<double, 4>& dx,
                    const std::array<double, 4>& dy, double weight) {
    Vec x{}, a{}, b{};
    for (unsigned j = 0; j < n; ++j)
      for (unsigned d = 0; d < 3; ++d) {
        x[d] += shape[j] * v[j]->xyz[d];
        a[d] += dx[j] * v[j]->xyz[d];
        b[d] += dy[j] * v[j]->xyz[d];
      }
    if (n == 2) b[2] = 1;
    Vec normal{};
    for (unsigned d = 0; d < 3; ++d) {
      const unsigned e = (d+1)%3, f = (d+2)%3;
      normal[d] = weight * (a[e]*b[f] - a[f]*b[e]);
    }
    const auto da = std::hypot(normal[0], normal[1], normal[2]);
    if (!(da > 0 && std::isfinite(da))) Fail("degenerate integration panel");
    area += da;
    for (unsigned j = 0; j < n; ++j) {
      auto* p = v[j]->local;
      if (!p) continue;
      p->area += shape[j] * da;
      for (unsigned d = 0; d < 3; ++d) {
        p->normal[d] += shape[j] * normal[d];
        p->first[d] += shape[j] * x[d] * da;
        for (unsigned k = 0; k < 3; ++k) p->tensor[d][k] += shape[j] * x[k] * normal[d];
      }
    }
  };
  const double g = 1/std::sqrt(3.);
  if (n == 2) {
    for (double t : {-g, g}) sample({(1-t)/2,(1+t)/2}, {-.5,.5}, {}, 1);
  } else if (n == 3) {
    for (unsigned i = 0; i < 3; ++i) {
      std::array<double, 4> shape{1./6,1./6,1./6};
      shape[i] += .5;
      sample(shape, {-1,1,0}, {-1,0,1}, 1./6);
    }
  } else {
    constexpr double s[4] = {-1,1,1,-1}, t[4] = {-1,-1,1,1};
    for (double u : {-g, g})
      for (double r : {-g, g}) {
        std::array<double, 4> shape, dx, dy;
        for (unsigned j = 0; j < 4; ++j) {
          shape[j] = (1 + u*s[j]) * (1 + r*t[j]) / 4;
          dx[j] = s[j] * (1 + r*t[j]) / 4;
          dy[j] = t[j] * (1 + u*s[j]) / 4;
        }
        sample(shape, dx, dy, 1);
      }
  }
  return area;
}
}  // namespace

void CStaticOverset::WallWeight::Add(su2double scale, const su2double* shear, const su2double* origin,
                                     su2double length, su2double* force, su2double* moment, su2double* mx,
                                     su2double* my, su2double* mz) const {
  if (!area) return;
  su2double* lever[] = {mx, my, mz};
  for (unsigned d = 0; d < 3; ++d) {
    const auto f = scale * (shear ? shear[d] * area : normal[d]);
    force[d] += f;
    for (unsigned k = 0; k < 3; ++k) {
      if (k == d) continue;
      const unsigned axis = 3 - d - k;
      const int sign = ((k+1)%3 == d) ? 1 : -1;
      const auto product = scale * (shear ? shear[d] * first[k] : tensor[d][k]);
      lever[axis][d] += sign * product;
      moment[axis] += sign * (product - origin[k]*f) / length;
    }
  }
}

void CStaticOverset::InitializeSurface(const CGeometry& geo, const CConfig& cfg) {
  const auto dim = geo.GetnDim();
  const bool master = SU2_MPI::GetRank() == MASTER_NODE;
  const auto& path = cfg.GetOversetMixsurFileName();
  const auto nodes = geo.nodes;
#ifndef HAVE_OVERSET_TECIO
  if (cfg.GetWriteOversetTecplot())
    Fail("OVERSET_TECPLOT=YES requires a build with -Denable-tecio=false -Doverset-tecio-root=/path/to/tecplot");
#endif
  if (cfg.GetWriteOversetTecplot() && cfg.GetSystemMeasurements() != SI) Fail("PLT fields require SI units");
  if (path == "NONE") {
    /* Plain disjoint walls: keep native force integration, export each boundary
     * face only once using the owner of its minimum global vertex. */
    vector<Id> local;
    for (unsigned short m = 0; m < geo.GetnMarker(); ++m) {
      if (!cfg.GetSolid_Wall(m)) continue;
      const auto tag = cfg.GetMarker_CfgFile_TagBound(cfg.GetMarker_All_TagBound(m));
      for (Id i = 0; i < geo.GetnElem_Bound(m); ++i) {
        auto* face = geo.bound[m][i];
        auto p = face->GetNode(0);
        for (unsigned j = 0; j < face->GetnNodes(); ++j) {
          const Id q = face->GetNode(j);
          if (IsConstrained(q)) Fail("overlapping wall receivers require OVERSET_MIXSUR_FILENAME");
          if (nodes->GetGlobalIndex(q) < nodes->GetGlobalIndex(p)) p = q;
        }
        if (p >= nOwned) continue;
        local.push_back(tag);
        local.push_back(face->GetnNodes());
        for (unsigned j = 0; j < face->GetnNodes(); ++j) local.push_back(nodes->GetGlobalIndex(face->GetNode(j)));
      }
    }
    const auto faces = Collect(local, MPI_UNSIGNED_LONG);
    if (faces.empty()) Fail("wall.plt requires at least one solid marker");
    if (!master) return;
    std::map<unsigned short, vector<Panel>> markers;
    for (Id i = 0; i < faces.size();) {
      const auto tag = faces[i++];
      Panel f;
      f.corners = faces[i++];
      if (f.corners < dim || f.corners > (dim == 2 ? 2 : 4)) Fail("unsupported wall face");
      f.patch = tag + 1;
      for (unsigned j = 0; j < f.corners; ++j) f.point[j] = faces[i++];
      markers[tag].push_back(f);
    }
    for (auto& entry : markers) {
      auto& faces = entry.second;
      std::sort(faces.begin(), faces.end(), [](const Panel& a, const Panel& b) { return a.point < b.point; });
      parts.push_back({cfg.GetMarker_CfgFile_TagBound(entry.first), std::move(faces)});
    }
    return;
  }

  if (cfg.GetAxisymmetric()) Fail("planar/3D quadrature does not support axisymmetric loads");
  if (SU2_MPI::GetSize() > 1 && cfg.GetComm_Level() != COMM_FULL)
    Fail("MIXSUR forces require full MPI reductions");
  std::ifstream file(path);
  std::string tag;
  Id version, np, ne, nb, nr, patches;
  if (!(file >> tag >> version >> np >> ne >> nb >> nr >> patches) || tag != "SU2_MIXSUR" || version != 1 ||
      np != geo.GetGlobal_nPointDomain() || ne != geo.GetGlobal_nElemDomain() || !patches ||
      nb > ne || nr > ne || (nb == 0) != (nr == 0))
    Fail("invalid SU2_MIXSUR header or incompatible mesh in " + path);
  std::set<std::string> names;
  for (Id b = 0; b < nb; ++b) {
    if (!(file >> tag) || !names.insert(tag).second) Fail("invalid block name");
    blockNames.push_back(tag);
  }
  Id last = 0;
  for (Id r = 0; r < nr; ++r) {
    Id end, block;
    if (!(file >> end >> block) || end <= last || end > ne || !block || block > nb) Fail("invalid block range");
    blockRanges.emplace_back(end, block-1);
    last = end;
  }
  if (nr && last != ne) Fail("incomplete cell-to-block mapping");
#ifdef HAVE_OVERSET_TECIO
  if (nb && cfg.GetWriteOversetTecplot()) InitializeTecplotZones(geo);
#endif

  /* Match SU2's surface field convention: at shared vertices use the last
   * viscous marker, once. Ownership is independent of the MPI partition. */
  std::unordered_map<Id, WallWeight*> owned;
  std::set<Id> symmetry;
  wallWeights.resize(geo.GetnMarker());
  for (unsigned short m = 0; m < geo.GetnMarker(); ++m) {
    const bool sym = dim == 2 && cfg.GetMarker_All_KindBC(m) == SYMMETRY_PLANE;
    if (!sym && !cfg.GetSolid_Wall(m)) continue;
    if (!sym) {
      if (!cfg.GetMarker_All_Monitoring(m)) Fail("include all solid markers in MARKER_MONITORING for MIXSUR");
      wallWeights[m].resize(geo.GetnVertex(m));
    }
    for (Id i = 0; i < geo.GetnVertex(m); ++i) {
      const auto p = geo.vertex[m][i]->GetNode();
      if (p >= nOwned) continue;
      if (sym) symmetry.insert(p);
      else owned[p] = &wallWeights[m][i];
    }
  }
  vector<double> local;
  for (const auto& point : owned) {
    const auto p = point.first;
    local.push_back(nodes->GetGlobalIndex(p));
    if (dim == 2) local.push_back(symmetry.count(p));
    for (unsigned d = 0; d < dim; ++d) local.push_back(SU2_TYPE::GetValue(nodes->GetCoord(p,d)));
  }
  const auto coords = Collect(local, MPI_DOUBLE);
  std::unordered_map<Id, Vertex> vertices;
  for (Id i = 0; i < coords.size();) {
    const Id id = coords[i++];
    auto& v = vertices[id];
    if (dim == 2) v.symmetry = coords[i++] != 0;
    for (unsigned d = 0; d < dim; ++d) v.xyz[d] = coords[i++];
  }
  for (const auto& p : owned) vertices.at(nodes->GetGlobalIndex(p.first)).local = p.second;

  std::set<std::pair<Id,Id>> edges;
  std::map<Id, std::array<int,2>> endpoints;
  std::set<std::array<Id,4>> seen;
  std::map<std::string, Id> groups;
  double area = 0;
  Id dropped = 0;
  names.clear();
  for (Id k = 1; k <= patches; ++k) {
    std::string part;
    Id n, rows;
    if (!(file >> part >> tag >> n >> rows) || n < dim || n > (dim == 2 ? 2u : 4u) ||
        !names.insert(tag).second) Fail("invalid patch header");
    for (Id i = 0; i < rows; ++i) {
      Panel face;
      face.corners = n;
      face.patch = k;
      unsigned mask;
      if (!(file >> mask) || mask >= (1u << n)) Fail("invalid IBI mask on " + tag);
      for (unsigned j = 0; j < n; ++j)
        if (!(file >> face.point[j]) || face.point[j] >= np) Fail("invalid global wall ID on " + tag);
      if (mask != (1u << n) - 1) {
        ++dropped;
        continue;
      }
      auto key = face.point;
      std::fill(key.begin()+n, key.end(), np);
      std::sort(key.begin(), key.end());
      if (std::adjacent_find(key.begin(), key.begin()+n) != key.begin()+n || !seen.insert(key).second)
        Fail("repeated vertex or duplicate active panel on " + tag);
      std::array<Vertex*,4> v{};
      for (unsigned j = 0; j < n; ++j) {
        const auto a = face.point[j], b = face.point[(j+1)%n];
        if (!vertices.count(a)) Fail("non-wall node " + std::to_string(a) + " on " + tag);
        v[j] = &vertices.at(a);
        if (dim == 3) {
          if (!edges.emplace(a,b).second) Fail("repeated directed edge on " + tag);
        } else if (j == 0 && (++endpoints[a][0] > 1 || ++endpoints[b][1] > 1)) {
          Fail("non-manifold wall line on " + tag);
        }
      }
      area += Integrate(v, n);
      if (master && cfg.GetWriteOversetTecplot()) {
        if (groups.emplace(part, parts.size()).second) parts.push_back({part,{}});
        parts[groups.at(part)].faces.push_back(face);
      }
    }
  }
  if (file >> tag || seen.empty()) Fail("trailing data or empty MIXSUR surface");
  vector<std::pair<Id, Id>> open;
  for (const auto& edge : edges)
    if (!edges.count({edge.second, edge.first})) open.push_back(edge);
  CheckSymmetryEdges(geo, cfg, vertices, open);
  for (const auto& node : endpoints)
    if (node.second[0] != node.second[1] && !vertices.at(node.first).symmetry) Fail("open wall line away from symmetry");
  if (master) {
    std::ostringstream text;
    text << "Overset MIXSUR: panels=" << seen.size() << " masked=" << dropped
         << " area=" << std::setprecision(16) << area << '\n';
    std::cout << text.str();
  }
}
