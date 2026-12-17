/*!
 * \file COversetTecplot.cpp
 * \brief Binary PLT output for static overset FE zones using the TecIO 142 API.
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "../../../include/solvers/CSolver.hpp"

#ifndef HAVE_OVERSET_TECIO
void CStaticOverset::WriteTecplot(const CGeometry&, const CConfig&, CSolver**) const {
  SU2_MPI::Error("Overset Tecplot output requires the TecIO SDK", CURRENT_FUNCTION);
}
#else
#include <TECIO.h>

#include <climits>
#include <filesystem>
#include <iomanip>
#include <numeric>
#include <set>
#include <sstream>

namespace {
using Id = unsigned long;
using std::vector;
using std::string;
namespace fs = std::filesystem;

void Fail(const string& msg) { SU2_MPI::Error("Overset Tecplot: " + msg, CURRENT_FUNCTION); }

/* Transfer one partition at a time. Keep the global packing arrays on rank 0 only. */
template <class T, class Consume>
void Gather(const vector<T>& local, SU2_MPI::Datatype type, Consume consume) {
  const int rank = SU2_MPI::GetRank(), size = SU2_MPI::GetSize();
  auto comm = SU2_MPI::GetComm();
  if (local.size() > INT_MAX) Fail("partition exceeds MPI count limit");
  const int n = local.size();
  vector<int> lengths(size);
  SU2_MPI::Gather(&n, 1, MPI_INT, lengths.data(), 1, MPI_INT, MASTER_NODE, comm);
  if (rank != MASTER_NODE) {
    if (n) SU2_MPI::Send(local.data(), n, type, MASTER_NODE, 0, comm);
    return;
  }
  consume(local);
  vector<T> buffer;
  for (int r = 1; r < size; ++r) {
    if (!lengths[r]) continue;
    buffer.resize(lengths[r]);
    SU2_MPI::Recv(buffer.data(), lengths[r], type, r, 0, comm, MPI_STATUS_IGNORE);
    consume(buffer);
  }
}

struct Components {
  vector<int> parent;
  explicit Components(Id size) : parent(size) { std::iota(parent.begin(), parent.end(), 0); }
  int Find(int i) {
    while (parent[i] != i) {
      parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  }
  void Join(int i, int j) {
    i = Find(i);
    j = Find(j);
    parent[std::max(i,j)] = std::min(i,j);
  }
};

/* A face shared across an MPI partition is still an interior face. Neither
 * shared corners nor interpolation rows connect volume zones. Only rank 0
 * keeps the global labels, numbered in order of first global element ID. */
vector<int> CellZones(const CGeometry& geo) {
  const Id ne = geo.GetGlobal_nElemDomain();
  if (!ne || ne > INT_MAX) Fail("mesh exceeds 32-bit PLT limits");
  Components clusters(SU2_MPI::GetRank() == MASTER_NODE ? ne : 0);
  vector<Id> links;
  for (Id i = 0; i < geo.GetnElem(); ++i) {
    const auto* e = geo.elem[i];
    const auto id = e->GetGlobalIndex();
    if (id >= ne) Fail("invalid global cell index");
    for (unsigned j = 0; j < e->GetnFaces(); ++j) {
      const long other = e->GetNeighbor_Elements(j);
      if (other < 0) continue;
      const auto nb = geo.elem[other]->GetGlobalIndex();
      if (nb >= ne) Fail("invalid face neighbor");
      if (id < nb) {
        links.push_back(id);
        links.push_back(nb);
      }
    }
  }
  Gather(links, MPI_UNSIGNED_LONG, [&](const vector<Id>& chunk) {
    for (Id k = 0; k < chunk.size(); k += 2) clusters.Join(chunk[k], chunk[k+1]);
  });
  vector<int> zones(clusters.parent.size());
  int count = 0;
  for (Id i = 0; i < zones.size(); ++i) {
    const auto first = clusters.Find(i);  // Join always selects the smaller root.
    zones[i] = first == static_cast<int>(i) ? count++ : zones[first];
  }
  return zones;
}

enum Field { X, Y, Z, ID, STATUS, RHO, U, V, W, PRESSURE, TEMP, MACH, CP, TURB0, TURB1, MUT, ENERGY,
             CFX, CFY, CFZ, YPLUS, HEAT, COUNT };
using Data = std::array<double, COUNT>;
using Fields = vector<std::pair<string, Field>>;

struct Cell {
  int type = 0;
  std::array<int, 8> point{};
};

struct Zone {
  string name;
  int width;
  vector<int> nodes;
  vector<INTEGER4> conn;
  vector<vector<double>> centered;

  Zone(string title, int width, int nvars) : name(std::move(title)), width(width), centered(nvars) {}

  /* Global IDs in conn become zone-local, one-based indices for TECNOD142. */
  void Pack(vector<int>& lookup) {
    if (conn.empty() || conn.size() % width || conn.size() > INT_MAX) Fail("invalid zone size");
    for (const auto p : conn) {
      if (p < 0 || static_cast<Id>(p) >= lookup.size()) Fail("bad point index");
      if (lookup[p] == -1) nodes.push_back(p);
      lookup[p] = 0;
    }
    std::sort(nodes.begin(), nodes.end());
    for (Id i = 0; i < nodes.size(); ++i) lookup[nodes[i]] = i + 1;
    for (auto& p : conn) p = lookup[p];
    for (const auto p : nodes) lookup[p] = -1;
  }
};

/* Only the master calls TecIO. Finish and close one full PLT before opening the next. */
void WritePlt(const fs::path& file, const string& title, const Fields& fields, const vector<string>& centered,
              const vector<Zone>& zones, const vector<Data>& data) {
  if (zones.empty() || zones.size() > INT_MAX) Fail("invalid zone count for " + file.string());
  string names;
  for (const auto& field : fields) {
    if (!names.empty()) names += ',';
    names += field.first;
  }
  for (const auto& name : centered) names += "," + name;
  // ValueLocation in the API is 1 for nodal data and 0 for cell data.
  vector<INTEGER4> locations(fields.size(), 1);
  locations.resize(fields.size() + centered.size(), 0);
  const INTEGER4 zero = 0, one = 1;
  const double time = 0.0;
  bool open = false;
  auto check = [&](INTEGER4 status, const char* function) {
    if (!status) return;
    if (open) TECEND142();
    Fail(string(function) + " failed for " + file.string() + " (status " + std::to_string(status) + ")");
  };
  check(TECINI142(title.c_str(), names.c_str(), file.string().c_str(), file.parent_path().string().c_str(),
                  &FILEFORMAT_PLT, &FILETYPE_FULL, &zero, &one), "TECINI142");
  open = true;
  vector<double> column;
  for (const auto& z : zones) {
    const INTEGER4 type = z.width == 8 ? ZONETYPE_FEBRICK
                                      : z.width == 4 ? ZONETYPE_FEQUADRILATERAL : ZONETYPE_FELINESEG;
    const INTEGER4 points = z.nodes.size(), elements = z.conn.size() / z.width;
    check(TECZNE142(z.name.c_str(), &type, &points, &elements, &zero, &zero, &zero, &zero, &time,
                    &zero, &zero, &one, &zero, &zero, &zero, &zero, &zero, nullptr, locations.data(),
                    nullptr, &zero), "TECZNE142");
    column.resize(points);
    for (const auto& field : fields) {
      for (INTEGER4 i = 0; i < points; ++i) column[i] = data[z.nodes[i]][field.second];
      check(TECDAT142(&points, column.data(), &one), "TECDAT142 (nodal)");
    }
    if (z.centered.size() != centered.size()) Fail("cell field mismatch");
    for (const auto& a : z.centered) {
      if (a.size() != static_cast<Id>(elements)) Fail("incomplete cell column");
      check(TECDAT142(&elements, a.data(), &one), "TECDAT142 (cell)");
    }
    check(TECNOD142(z.conn.data()), "TECNOD142");
  }
  open = false;
  check(TECEND142(), "TECEND142");
}

void AppendCell(Zone& zone, const Cell& c, const vector<Data>& field, int block, int id) {
  bool hole = false;
  auto append = [&](std::initializer_list<unsigned> order) {
    for (auto k : order) {
      const auto p = c.point[k];
      hole |= field[p][STATUS] == 0;
      zone.conn.push_back(p);
    }
  };
  switch (c.type) {
    case TRIANGLE: append({0,1,2,2}); break;
    case QUADRILATERAL: append({0,1,2,3}); break;
    case HEXAHEDRON: append({0,1,2,3,4,5,6,7}); break;
    case PRISM: append({0,2,1,1,3,5,4,4}); break;
    case TETRAHEDRON: append({0,1,2,2,3,3,3,3}); break;
    case PYRAMID: append({0,1,2,3,4,4,4,4}); break;
    default: Fail("unsupported element type or missing cell " + std::to_string(id));
  }
  zone.centered[0].push_back(block + 1);
  zone.centered[1].push_back(id);
  zone.centered[2].push_back(c.type);
  zone.centered[3].push_back(hole);
}
}  // namespace

void CStaticOverset::InitializeTecplotZones(const CGeometry& geo) {
  const auto zones = CellZones(geo);
  if (SU2_MPI::GetRank() != MASTER_NODE) return;
  blockZones.assign(blockNames.size(), -1);
  Id i = 0;
  for (const auto& range : blockRanges) {
    const auto block = range.second;
    auto& zone = blockZones[block];
    for (; i < range.first; ++i) {
      if (zone >= 0 && zone != zones[i])
        Fail("disconnected block " + blockNames[block] + " (BlockID " + std::to_string(block+1) +
             ", zones " + std::to_string(zone+1) + " and " + std::to_string(zones[i]+1) + ")");
      zone = zones[i];
    }
  }
  for (Id b = 0; b < blockZones.size(); ++b)
    if (blockZones[b] < 0) Fail("empty source block " + blockNames[b] + " (BlockID " + std::to_string(b+1) + ")");
}

void CStaticOverset::WriteTecplot(const CGeometry& geo, const CConfig& cfg, CSolver** solvers) const {
  const bool root = SU2_MPI::GetRank() == MASTER_NODE;
  const auto dim = geo.GetnDim();
  const auto np = geo.GetGlobal_nPointDomain(), ne = geo.GetGlobal_nElemDomain();
  if (!ne || ne > INT_MAX || np > INT_MAX) Fail("mesh exceeds 32-bit PLT limits");
  const auto nodes = geo.nodes;
  const auto* flow = solvers[FLOW_SOL];
  const auto* u = flow->GetNodes();
  const bool sa = cfg.GetKind_Turb_Model() == TURB_MODEL::SA;
  const bool sst = cfg.GetKind_Turb_Model() == TURB_MODEL::SST;
  const auto* turb = (sa || sst) ? solvers[TURB_SOL]->GetNodes() : nullptr;
  const auto q = flow->GetReferenceDynamicPressure();
  if (q <= 0) Fail("reference dynamic pressure must be positive");

  vector<Data> data(root ? np : 0);
  {
    vector<double> local(nOwned * COUNT, 0.);
    for (Index i = 0; i < nOwned; ++i) {
      auto* a = &local[COUNT*i];
      a[ID] = nodes->GetGlobalIndex(i);
      a[STATUS] = kind[i] == Kind::Solve ? 1 : kind[i] == Kind::Hole ? 0 : -1;
      for (unsigned j = 0; j < dim; ++j) {
        a[X+j] = SU2_TYPE::GetValue(nodes->GetCoord(i,j));
        a[U+j] = SU2_TYPE::GetValue(u->GetVelocity(i,j));
      }
      a[RHO] = SU2_TYPE::GetValue(u->GetSolution(i,0));
      a[ENERGY] = SU2_TYPE::GetValue(u->GetSolution(i,dim+1));
      a[PRESSURE] = SU2_TYPE::GetValue(u->GetPressure(i));
      a[CP] = SU2_TYPE::GetValue((u->GetPressure(i)-flow->GetPressure_Inf())/q);
      a[TEMP] = SU2_TYPE::GetValue(u->GetTemperature(i) * cfg.GetTemperature_Ref());
      a[MACH] = SU2_TYPE::GetValue(sqrt(u->GetVelocity2(i))/u->GetSoundSpeed(i));
      if (turb) {
        a[TURB0] = SU2_TYPE::GetValue(turb->GetSolution(i,0));
        if (sst) a[TURB1] = SU2_TYPE::GetValue(turb->GetSolution(i,1));
        a[MUT] = SU2_TYPE::GetValue(u->GetEddyViscosity(i));
      }
    }
    for (unsigned short m = 0; m < geo.GetnMarker(); ++m) {
      if (!cfg.GetViscous_Wall(m)) continue;
      for (Index v = 0; v < geo.GetnVertex(m); ++v) {
        const auto p = geo.vertex[m][v]->GetNode();
        if (p >= nOwned) continue;
        auto* a = &local[COUNT*p];
        for (unsigned j = 0; j < dim; ++j) a[CFX+j] = SU2_TYPE::GetValue(flow->GetCSkinFriction(m,v,j));
        a[YPLUS] = SU2_TYPE::GetValue(flow->GetYPlus(m,v));
        a[HEAT] = SU2_TYPE::GetValue(flow->GetHeatFlux(m,v));
      }
    }
    vector<bool> seen(root ? np : 0);
    Gather(local, MPI_DOUBLE, [&](const vector<double>& chunk) {
      for (Id k = 0; k < chunk.size(); k += COUNT) {
        const Id id = chunk[k+ID];
        if (id >= np || seen[id]) Fail("invalid or repeated point ID");
        seen[id] = true;
        std::copy_n(chunk.begin()+k, COUNT, data[id].begin());
        for (double a : data[id]) if (!std::isfinite(a)) Fail("nonfinite field at point " + std::to_string(id));
      }
    });
    if (root && std::find(seen.begin(), seen.end(), false) != seen.end()) Fail("incomplete point data");
  }

  /* Explicit block tables were checked and mapped at initialization. With
   * no source blocks there is no mapping to validate, so label cells here. */
  const auto implicitZones = blockRanges.empty() ? CellZones(geo) : vector<int>{};
  vector<Cell> cells(root ? ne : 0);
  {
    vector<Id> local;
    for (Index i = 0; i < geo.GetnElem(); ++i) {
      const auto* e = geo.elem[i];
      const auto id = e->GetGlobalIndex();
      if (id >= ne || e->GetnNodes() > 8) Fail("invalid cell index or type");
      auto first = e->GetNode(0);
      for (unsigned j = 1; j < e->GetnNodes(); ++j) {
        const auto p = e->GetNode(j);
        if (nodes->GetGlobalIndex(p) < nodes->GetGlobalIndex(first)) first = p;
      }
      if (first >= nOwned) continue;
      local.push_back(id);
      local.push_back(e->GetVTK_Type());
      local.push_back(e->GetnNodes());
      for (unsigned j = 0; j < e->GetnNodes(); ++j) local.push_back(nodes->GetGlobalIndex(e->GetNode(j)));
    }
    Gather(local, MPI_UNSIGNED_LONG, [&](const vector<Id>& chunk) {
      for (Id k = 0; k < chunk.size();) {
        auto& c = cells[chunk[k++]];
        if (c.type) Fail("duplicate global element");
        c.type = chunk[k++];
        const auto n = chunk[k++];
        for (unsigned j = 0; j < n; ++j) {
          if (chunk[k] >= np) Fail("invalid cell connectivity");
          c.point[j] = chunk[k++];
        }
      }
    });
  }
  if (!root) return;

  vector<Zone> volume, wall;
  vector<int> lookup(np, -1);
  vector<std::set<int>> members;
  Index run = 0;
  for (Id i = 0; i < ne; ++i) {
    if (!blockRanges.empty() && i >= blockRanges[run].first) ++run;
    const int block = blockRanges.empty() ? implicitZones[i] : static_cast<int>(blockRanges[run].second);
    const int zone = blockRanges.empty() ? block : blockZones[block];
    if (zone == static_cast<int>(volume.size())) {
      volume.emplace_back("", dim == 3 ? 8 : 4, 4);
      members.emplace_back();
    }
    members[zone].insert(block);
    AppendCell(volume[zone], cells[i], data, block, i);
  }
  for (Id i = 0; i < volume.size(); ++i) {
    std::ostringstream name;
    name << 'C' << std::setfill('0') << std::setw(2) << i+1;
    for (const auto b : members[i])
      name << (b == *members[i].begin() ? " " : "+") << (blockNames.empty() ? "grid"+std::to_string(b+1) : blockNames[b]);
    volume[i].name = name.str();
    volume[i].Pack(lookup);
  }
  for (const auto& part : parts) {
    wall.emplace_back(part.name, dim == 3 ? 4 : 2, 2);
    auto& zone = wall.back();
    for (const auto& face : part.faces) {
      for (int k = 0; k < zone.width; ++k) zone.conn.push_back(face.point[std::min(k, face.corners-1)]);
      zone.centered[0].push_back(face.patch);
      zone.centered[1].push_back(face.corners);
    }
    zone.Pack(lookup);
  }

  Fields common{{"X_m",X},{"Y_m",Y},{"Z_m",Z},{"PointID",ID},{"OversetStatus",STATUS},
                {"Density_nd",RHO},{"U_nd",U},{"V_nd",V},{"W_nd",W},{"Pressure_nd",PRESSURE},
                {"Temperature_K",TEMP},{"Mach",MACH},{"Cp",CP}};
  Fields body = common, surface = common;
  if (sa) body.emplace_back("Nu_Tilde_nd", TURB0);
  if (sst) {
    body.emplace_back("TKE_nd", TURB0);
    body.emplace_back("Omega_nd", TURB1);
  }
  if (turb) body.emplace_back("Eddy_Viscosity_nd", MUT);
  body.emplace_back("Energy_nd", ENERGY);
  if (cfg.GetRef_NonDim() == DIMENSIONAL) {
    for (auto* variables : {&body, &surface})
      for (auto& item : *variables) {
        auto& label = item.first;
        if (label.size() > 3 && label.compare(label.size()-3, 3, "_nd") == 0) label.resize(label.size()-3);
      }
  }
  if (cfg.GetViscous()) {
    surface.insert(surface.end(), {{"Cf_x",CFX},{"Cf_y",CFY},{"Cf_z",CFZ},{"Y_Plus",YPLUS},{"Heat_Flux_Wm2",HEAT}});
  }
  const fs::path dir(cfg.GetOversetTecplotDir());
  const auto stage = dir / ".su2-overset-writing";
  std::error_code ec;
  fs::create_directories(dir, ec);
  if (ec) Fail("cannot create output directory " + dir.string() + " " + ec.message());
  /* Aliases are checked before opening the history file. Recheck the
   * destination type at publication in case it changed during the run. */
  for (const auto* name : {"volume.plt","wall.plt"}) {
    const auto target = dir/name;
    const auto status = fs::symlink_status(target, ec);
    if (status.type() != fs::file_type::not_found && !fs::is_regular_file(status))
      Fail("invalid destination " + target.string());
  }
  if (!fs::create_directory(stage, ec)) Fail("cannot reserve output staging directory " + stage.string());
  WritePlt(stage/"volume.plt", "SU2 overset volume", body, {"BlockID","CellID","SU2Type","HasHole"}, volume, data);
  WritePlt(stage/"wall.plt", "SU2 overset wall", surface, {"PatchID","Corners"}, wall, data);
  for (const auto* name : {"volume.plt","wall.plt"}) {
    fs::rename(stage/name, dir/name, ec);
    if (ec) Fail("cannot publish " + (dir/name).string() + " " + ec.message());
  }
  fs::remove(stage, ec);
  std::cout << "Overset Tecplot: " << (dir/"volume.plt").string() << " zones=" << volume.size()
            << ", " << (dir/"wall.plt").string() << " zones=" << wall.size() << " (TecIO 142)" << std::endl;
}
#endif  // HAVE_OVERSET_TECIO
