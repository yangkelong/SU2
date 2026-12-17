/*!
 * \file CStaticOverset.cpp
 * \brief Read static overset connectivity and exchange donor states.
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "../../include/solvers/CStaticOverset.hpp"
#include "../../../Common/include/geometry/CGeometry.hpp"
#include "../../../Common/include/toolboxes/geometry_toolbox.hpp"
#include "../../include/solvers/CStaticOversetAssembly.hpp"

#include <climits>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <unordered_map>

namespace {
using namespace SU2Overset;
using std::vector;
using std::string;
using std::to_string;

/* A shared vertex can belong to several markers, possibly on different ranks. */
constexpr int viscousWallBit = 1;
constexpr int adiabaticWallBit = 2;

void Fail(const string& detail) {
  SU2_MPI::Error("Overset DCI: " + detail, CURRENT_FUNCTION);
}

Connectivity ReadConnectivity(const string& path, Index n, bool& lagged) {
  std::ifstream file(path);
  string tag;
  Index version, points, holes, rows;
  if (!(file >> tag >> version >> points >> holes >> rows) || (tag != "SU2_DCI" && tag != "SU2_DCI_LAGGED") ||
      version != 1 || points != n || holes >= n || !rows || rows >= n - holes)
    Fail("expected a version 1 point operator and valid point, hole and receiver counts in " + path);
  lagged = tag == "SU2_DCI_LAGGED";
  Connectivity data;
  data.holes.resize(holes);
  for (auto& p : data.holes)
    if (!(file >> p)) Fail("invalid hole list in " + path);
  data.rows.resize(rows);
  for (auto& row : data.rows) {
    Index count;
    if (!(file >> row.receiver >> count) || count == 0 || count > n - holes - (lagged ? 0 : rows))
      Fail("invalid receiver or donor count in " + path);
    row.donors.resize(count);
    for (auto& donor : row.donors)
      if (!(file >> donor.first >> donor.second)) Fail("invalid donor entry for receiver " + to_string(row.receiver));
  }
  if (file >> tag) Fail("trailing data in " + path);
  return data;
}

void WriteConnectivity(const string& path, Index n, const Connectivity& data, bool lagged) {
  std::ofstream file(path);
  file << std::setprecision(17) << (lagged ? "SU2_DCI_LAGGED" : "SU2_DCI") << " 1\n"
       << n << " " << data.holes.size() << " " << data.rows.size() << "\n";
  for (auto p : data.holes) file << p << "\n";
  for (const auto& row : data.rows) {
    file << row.receiver << " " << row.donors.size();
    for (const auto& d : row.donors) file << " " << d.first << " " << d.second;
    file << "\n";
  }
  file.close();
  if (!file) Fail("cannot write " + path);
}

int Displacements(const vector<int>& counts, vector<int>& offsets) {
  int total = 0;
  offsets.clear();
  for (auto c : counts) {
    if (c > INT_MAX - total) Fail("MPI displacement overflow.");
    offsets.push_back(total);
    total += c;
  }
  return total;
}
}  // namespace

CStaticOverset::CStaticOverset(const CGeometry& geometry, const CConfig& config)
    : nOwned(geometry.GetnPointDomain()) {
  const auto solver = config.GetKind_Solver();
  const bool sst = solver == MAIN_SOLVER::RANS && config.GetKind_Turb_Model() == TURB_MODEL::SST;
  if (sst && config.GetSSTParsedOptions().dll) Fail("Static overset SST does not support DIMENSIONLESS_LIMIT.");
  if (sst && config.GetWall_Functions()) Fail("SST overset requires smooth walls without wall functions.");
  if ((solver != MAIN_SOLVER::EULER && solver != MAIN_SOLVER::NAVIER_STOKES &&
       !(solver == MAIN_SOLVER::RANS &&
         (config.GetKind_Turb_Model() == TURB_MODEL::SA || sst))) ||
      config.GetKind_Trans_Model() != TURB_TRANS_MODEL::NONE || config.GetKind_Species_Model() != SPECIES_MODEL::NONE ||
      config.GetKind_RadiationModel() != RADIATION_MODEL::NONE || config.GetTime_Marching() != TIME_MARCHING::STEADY ||
      config.GetDynamic_Grid() || config.GetDeform_Mesh() || config.GetMultizone_Problem() || config.GetnMGLevels() ||
      config.GetDiscrete_Adjoint() || config.GetContinuous_Adjoint() || config.GetNewtonKrylov() ||
      config.GetnMarker_Periodic())
    Fail("use steady direct single-zone compressible Euler, Navier-Stokes or SA/SST RANS on a fixed, nonperiodic mesh "
         "with MGLEVEL=0 and no extra transport equations.");

  const auto comm = SU2_MPI::GetComm();
  const int size = SU2_MPI::GetSize(), rank = SU2_MPI::GetRank();
  const auto nodes = geometry.nodes;
  const Index n = geometry.GetGlobal_nPointDomain();
  if (!n || n > INT_MAX) Fail("invalid mesh size or MPI count overflow.");
  const auto& input = config.GetOversetDCIFileName();
  const auto& output = config.GetOversetDCIOutput();
  const auto data = input == "NONE" ? SU2Overset::Assemble(geometry, config) : ReadConnectivity(input, n, lagged);
  if (data.rows.empty() || data.holes.size() + data.rows.size() >= n) Fail("empty receiver or solve set.");
  globalSolve = n - data.rows.size() - data.holes.size();
  vector<Kind> global(n, Kind::Solve);
  auto mark = [&](Index p, Kind k) {
    if (p >= n || global[p] != Kind::Solve) Fail("invalid or repeated constrained point " + to_string(p));
    global[p] = k;
  };
  for (auto p : data.holes) mark(p, Kind::Hole);
  for (const auto& row : data.rows) mark(row.receiver, Kind::Receiver);

  kind.resize(geometry.GetnPoint());
  if (sst) sstWall.resize(kind.size());
  vector<int> local(n), owner(n);
  for (Index p = 0; p < kind.size(); ++p) {
    const auto gid = nodes->GetGlobalIndex(p);
    if (gid >= n) Fail("global node ID outside the mesh.");
    kind[p] = global[gid];
    if (p < nOwned) {
      local[gid] = rank + 1;
      if (kind[p] == Kind::Solve) ++localSolve;
    }
  }
  SU2_MPI::Allreduce(local.data(), owner.data(), n, MPI_INT, MPI_MAX, comm);
  for (auto& r : owner)
    if (--r < 0) Fail("missing owner for a global point.");

  /* A SOLVE--receiver flux reconstructs from both endpoints. The receiver's
   * native gradient and local limiter use its direct neighbors, so require
   * two layers even for inviscid MUSCL. Check the middle vertex on its owner,
   * whose adjacency includes halo points on either side of an MPI cut. */
  const bool needsTwoLayers = config.GetViscous() || config.GetMUSCL_Flow();
  for (Index p = 0; p < nOwned; ++p) {
    if (kind[p] == Kind::Hole) continue;
    bool hole = false, solve = false;
    for (auto q : nodes->GetPoints(p)) {
      hole |= kind[q] == Kind::Hole;
      solve |= kind[q] == Kind::Solve;
    }
    if (hole && kind[p] == Kind::Solve) Fail("SOLVE-HOLE edge at point " + to_string(nodes->GetGlobalIndex(p)));
    if (hole && solve && needsTwoLayers)
      Fail("viscous fluxes and MUSCL reconstruction need two receiver layers next to holes. "
           "Receiver touching both SOLVE and HOLE at point " + to_string(nodes->GetGlobalIndex(p)));
  }
  /* At a wall/overset intersection the two prescriptions must agree.
   * For a fixed adiabatic wall allow only an interpolation of active
   * adiabatic wall states. Never allow a hole on the wall. */
  std::fill(local.begin(), local.end(), 0);
  for (unsigned short m = 0; m < geometry.GetnMarker(); ++m) {
    const bool artificial = config.GetMarker_All_KindBC(m) == OVERSET_BOUNDARY;
    if (!artificial && !config.GetSolid_Wall(m)) continue;
    if (sst && !artificial &&
        config.GetWallRoughnessProperties(config.GetMarker_All_TagBound(m)).first == WALL_TYPE::ROUGH)
      Fail("SST overset requires smooth walls without wall functions.");
    const bool wallTransfer = lagged && config.GetViscous() && config.GetMarker_All_KindBC(m) == HEAT_FLUX &&
                              config.GetWall_HeatFlux(config.GetMarker_All_TagBound(m)) == 0.0;
    const int flags = (sst && lagged && config.GetViscous_Wall(m) ? viscousWallBit : 0) |
                      (wallTransfer ? adiabaticWallBit : 0);
    for (Index v = 0; v < geometry.GetnVertex(m); ++v) {
      const auto p = geometry.vertex[m][v]->GetNode();
      if (artificial && !IsConstrained(p)) Fail("uncovered MARKER_OVERSET boundary.");
      if (artificial) continue;
      if (flags) local[nodes->GetGlobalIndex(p)] |= flags;
      if (sst && wallTransfer && kind[p] == Kind::Receiver) sstWall[p] = true;
      if (IsConstrained(p) && !(wallTransfer && kind[p] == Kind::Receiver))
        Fail("solid wall point " + to_string(nodes->GetGlobalIndex(p)) + " must remain active.");
    }
  }
  if (lagged && config.GetViscous()) {
    vector<int> wall(n);
    SU2_MPI::Allreduce(local.data(), wall.data(), n, MPI_INT, MPI_BOR, comm);
    for (const auto& row : data.rows) {
      if (!(wall[row.receiver] & adiabaticWallBit)) continue;
      for (const auto& d : row.donors)
        if (d.first >= n || !(wall[d.first] & adiabaticWallBit) || global[d.first] != Kind::Solve || d.second < 0.0)
          Fail("adiabatic wall receiver requires active wall donors and nonnegative weights at " +
               to_string(row.receiver));
    }
    if (sst) CacheSSTWallSpacing(geometry, config, wall);
  }

  /* Unique remote point requests, grouped by their owning rank. Keep the
   * order of terms in each row unchanged even after repartitioning. */
  Index nTerms = 0, remoteTerms = 0, fringeTerms = 0, negativeTerms = 0;
  vector<Index> requests, seen(n, n);
  for (const auto& row : data.rows) {
    double sum = 0;
    for (const auto& d : row.donors) {
      if (d.first >= n || global[d.first] == Kind::Hole || seen[d.first] == row.receiver ||
          !std::isfinite(d.second) || (!lagged && (d.second < 0 || global[d.first] != Kind::Solve)))
        Fail("invalid donor or weight at receiver " + to_string(row.receiver));
      if (global[d.first] == Kind::Receiver && d.second != 0) ++fringeTerms;
      if (d.second < 0) ++negativeTerms;
      seen[d.first] = row.receiver;
      sum += d.second;
      ++nTerms;
      if (owner[d.first] != owner[row.receiver]) {
        ++remoteTerms;
        if (rank == owner[row.receiver]) requests.push_back(d.first);
      }
    }
    if (!std::isfinite(sum) || std::abs(sum - 1.0) > 1.e-12)
      Fail("weights do not sum to one at receiver " + to_string(row.receiver));
  }
  std::sort(requests.begin(), requests.end(), [&](Index a, Index b) {
    return owner[a] == owner[b] ? a < b : owner[a] < owner[b];
  });
  requests.erase(std::unique(requests.begin(), requests.end()), requests.end());
  std::unordered_map<Index, Index> slots;
  recvCounts.resize(size);
  sendCounts.resize(size);
  for (Index i = 0; i < requests.size(); ++i) {
    ++recvCounts[owner[requests[i]]];
    slots.emplace(requests[i], nOwned + i);
  }
  SU2_MPI::Alltoall(recvCounts.data(), 1, MPI_INT, sendCounts.data(), 1, MPI_INT, comm);
  Displacements(recvCounts, recvOffsets);
  sendPoints.resize(Displacements(sendCounts, sendOffsets));
  if (size > 1)
    SU2_MPI::Alltoallv(requests.data(), recvCounts.data(), recvOffsets.data(), MPI_UNSIGNED_LONG, sendPoints.data(),
                       sendCounts.data(), sendOffsets.data(), MPI_UNSIGNED_LONG, comm);
  auto owned = [&](Index p) -> Index {
    const auto point = geometry.GetGlobal_to_Local_Point(p);
    if (point < 0 || static_cast<Index>(point) >= nOwned) Fail("missing owned point " + to_string(p));
    return point;
  };
  for (auto& p : sendPoints) p = owned(p);
  for (const auto& row : data.rows) {
    if (owner[row.receiver] != rank) continue;
    receivers.push_back(owned(row.receiver));
    for (const auto& d : row.donors)
      terms.push_back({owner[d.first] == rank ? owned(d.first) : slots.at(d.first), d.second});
    offsets.push_back(terms.size());
  }

  if (rank == MASTER_NODE) {
    std::cout << "Static overset: points=" << n << " solve=" << globalSolve << " holes=" << data.holes.size()
              << " receivers=" << data.rows.size() << " terms=" << nTerms << " remote_terms=" << remoteTerms << std::endl;
    if (config.GetMUSCL_Flow())
      std::cout << "Overset MUSCL: two-layer hole separation verified, native flow reconstruction enabled."
                << std::endl;
    if (lagged)
      std::cout << "Overset snapshot update: fringe_terms=" << fringeTerms << " negative_terms=" << negativeTerms
                << std::endl;
    if (output != "NONE") {
      if (output == input || output == config.GetMesh_FileName()) Fail("choose an output file distinct from the inputs.");
      WriteConnectivity(output, n, data, lagged);
    }
  }
  if (config.GetOversetMixsurFileName() != "NONE" || config.GetWriteOversetTecplot())
    InitializeSurface(geometry, config);
  if (!config.GetVerifyOversetDCI()) return;

  /* Exercise the actual schedule twice, including cross-rank donors. The
   * reference uses global IDs from the unscheduled operator. */
  const unsigned short width = geometry.GetnDim() + 2;
  su2activematrix probe(nOwned, width);
  su2double worst = 0, error = 0;
  for (Index epoch = 1; epoch <= 2; ++epoch) {
    auto value = [epoch](Index gid, Index v) -> double {
      if (v == 0) return epoch;
      return double(((gid + 37 * v) * (7919 * v + 113 * epoch)) % 1000003) / 1000003.0;
    };
    for (Index p = 0; p < nOwned; ++p)
      for (Index v = 0; v < width; ++v)
        probe(p, v) = kind[p] == Kind::Hole ? -1.0 : value(nodes->GetGlobalIndex(p), v);
    Apply(probe);
    for (const auto& row : data.rows) {
      if (owner[row.receiver] != rank) continue;
      for (Index v = 0; v < width; ++v) {
        double ref = 0;
        for (const auto& d : row.donors) ref += d.second * value(d.first, v);
        const auto delta = std::abs(SU2_TYPE::GetValue(probe(owned(row.receiver), v)) - ref);
        if (!std::isfinite(delta)) Fail("non-finite verification result.");
        if (delta > error) error = delta;
      }
    }
  }
  SU2_MPI::Allreduce(&error, &worst, 1, MPI_DOUBLE, MPI_MAX, comm);
  if (worst > 1.e-12) Fail("verification mismatch.");
  if (rank == MASTER_NODE) std::cout << "OVERSET_DCI_VERIFY PASS epochs=2 max_error=" << worst << std::endl;
}

void CStaticOverset::CacheSSTWallSpacing(const CGeometry& geometry, const CConfig& config,
                                        const vector<int>& wallFlags) {
  const auto nodes = geometry.nodes;
  sstWallSpacing.resize(geometry.GetnMarker());
  for (unsigned short m = 0; m < geometry.GetnMarker(); ++m) {
    if (!config.GetViscous_Wall(m)) continue;
    auto& spacing = sstWallSpacing[m];
    spacing.resize(geometry.GetnVertex(m));
    for (Index v = 0; v < spacing.size(); ++v) {
      const auto* vertex = geometry.vertex[m][v];
      const auto p = vertex->GetNode();
      if (!nodes->GetDomain(p)) continue;
      su2double shortest = 0.0;
      for (const auto q : nodes->GetPoints(p)) {
        /* A halo neighbor may lack its viscous boundary face on this rank. */
        if (wallFlags[nodes->GetGlobalIndex(q)] & viscousWallBit) continue;
        const su2double length = GeometryToolbox::Distance(geometry.GetnDim(), nodes->GetCoord(p), nodes->GetCoord(q));
        if (length > EPS && (shortest == 0.0 || length < shortest)) shortest = length;
      }
      spacing[v] = shortest > 0.0 ? shortest : vertex->GetNearestNeighborDistance();
    }
  }
}

void CStaticOverset::Apply(su2activematrix& solution, bool sst) {
  const auto width = solution.cols();
  if (sst && width != 2) Fail("SST overset requires exactly two transported variables.");
  /* Match CTurbSSTSolver bounds for the non-DIMENSIONLESS_LIMIT model. */
  constexpr double lower[2] = {1.e-10, 1.e-4}, upper[2] = {1.e10, 1.e15};
  if (width != bufferWidth) {
    /* Flow and turbulence use the same topology with different numbers of fields. */
    const int previous = bufferWidth ? bufferWidth : 1;
    for (auto* counts : {&sendCounts, &recvCounts}) {
      for (auto& count : *counts) {
        if (count / previous > INT_MAX / width) Fail("MPI field count overflow.");
        count = count / previous * width;
      }
    }
    sendBuffer.resize(Displacements(sendCounts, sendOffsets));
    recvBuffer.resize(Displacements(recvCounts, recvOffsets) + receivers.size() * width);
    bufferWidth = width;
  }
  for (Index i = 0; i < sendPoints.size(); ++i)
    for (Index v = 0; v < width; ++v) sendBuffer[i * width + v] = solution(sendPoints[i], v);
  if (sendCounts.size() > 1)
    SU2_MPI::Alltoallv(sendBuffer.data(), sendCounts.data(), sendOffsets.data(), MPI_DOUBLE, recvBuffer.data(),
                       recvCounts.data(), recvOffsets.data(), MPI_DOUBLE, SU2_MPI::GetComm());
  /* Commit all receivers together. For a lagged operator even a local fringe
   * donor must come from the same pre-exchange snapshot as a remote donor. */
  const auto start = recvBuffer.size() - receivers.size() * width;
  for (Index i = 0; i < receivers.size(); ++i) {
    for (Index v = 0; v < width; ++v) {
      su2double sum = 0.0;
      for (Index j = offsets[i]; j < offsets[i + 1]; ++j) {
        const auto p = terms[j].source;
        sum += terms[j].weight * (p < nOwned ? solution(p, v) : recvBuffer[(p - nOwned) * width + v]);
      }
      if (sst && !sstWall[receivers[i]]) {
        const auto value = SU2_TYPE::GetValue(sum);
        if (!std::isfinite(value)) Fail("non-finite SST overset interpolation.");
        if (value < lower[v]) sum = lower[v];
        else if (value > upper[v]) sum = upper[v];
      }
      recvBuffer[start + i * width + v] = sum;
    }
  }
  /* Preserve local wall k and omega. The latter depends on the receiving grid spacing. */
  for (Index i = 0; i < receivers.size(); ++i) {
    if (sst && sstWall[receivers[i]]) continue;
    for (Index v = 0; v < width; ++v) solution(receivers[i], v) = recvBuffer[start + i * width + v];
  }
}
