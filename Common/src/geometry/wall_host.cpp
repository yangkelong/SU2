/*!
 * \file wall_host.cpp
 * \brief Host-side orchestration of GPU wall-distance queries.
 * \version 8.6.0 "Harrier"
 *
 * SU2 Project Website: https://su2code.github.io
 *
 * The SU2 Project is maintained by the SU2 Foundation
 * (http://su2foundation.org)
 *
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 *
 * SU2 is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * SU2 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with SU2. If not, see <http://www.gnu.org/licenses/>.
 */

#include "wall_types.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "../../include/CConfig.hpp"
#include "../../include/adt/CADTElemClass.hpp"
#include "../../include/geometry/CGeometry.hpp"
#include "../../include/option_structure.hpp"
#include "../../include/parallelization/mpi_structure.hpp"

namespace su2wall {
namespace {

using std::size_t;
using std::vector;

struct LocalWall {
  unsigned short nDim = 0;
  vector<su2double> coor;
  vector<unsigned long> conn;
  vector<unsigned long> elems;
  vector<unsigned short> types;
  vector<unsigned short> markers;
};

struct GlobalWall {
  vector<su2double> coor;
  vector<unsigned long> conn;
  vector<unsigned long> elems;
  vector<unsigned short> types;
  vector<unsigned short> markers;
  vector<Face> faces;
  vector<unsigned long> faceOffsets;
  int nFaces = 0;
};

struct Candidate {
  double distance = std::numeric_limits<double>::max();
  unsigned long elem = 0;
  int rank = -1;
  int source = -1;
  unsigned short marker = 0;
};

struct Target {
  CGeometry* geometry = nullptr;
  vector<double> xyz;
  vector<Hit> hits;
  vector<Candidate> best;
  vector<double> referenceBest;
};

bool Agree(bool local) {
  int value = local ? 1 : 0;
  int collective = 0;
  SU2_MPI::Allreduce(&value, &collective, 1, MPI_INT, MPI_MIN, SU2_MPI::GetComm());
  return collective != 0;
}

bool FitsInt(size_t size) { return size <= static_cast<size_t>(std::numeric_limits<int>::max()); }

bool AccumulateSizes(const vector<int>& counts, vector<int>& displs, int& total) {
  size_t sum = 0;
  displs.resize(counts.size());
  for (size_t i = 0; i < counts.size(); ++i) {
    if (counts[i] < 0) return false;
    displs[i] = static_cast<int>(sum);
    sum += static_cast<size_t>(counts[i]);
    if (!FitsInt(sum)) return false;
  }
  total = static_cast<int>(sum);
  return true;
}

int DeviceCount() {
  if (SU2_MPI::GetSize() > 1) return 1;

  int devices = 1;
  if (const char* requested = std::getenv("SU2_CUDA_GPUS")) {
    errno = 0;
    char* end = nullptr;
    const long count = std::strtol(requested, &end, 10);
    if (errno == ERANGE || end == requested || *end != '\0' || count < 1 || count > 64) return 0;
    devices = static_cast<int>(count);
  }
  return devices;
}

bool ExtractFiniteVolumeWall(const CGeometry& geometry, const CConfig& config, LocalWall& wall) {
  wall.nDim = geometry.GetnDim();
  vector<unsigned long> meshToSurface(geometry.GetnPoint(), 0);

  const bool slipWalls = config.GetnZone() == 1 && config.GetKind_Solver() == MAIN_SOLVER::EULER &&
                         config.GetKind_SlopeLimit_Flow() == LIMITER::WALL_DISTANCE;
  for (unsigned short iMarker = 0; iMarker < config.GetnMarker_All(); ++iMarker) {
    if (!(slipWalls ? config.GetSolid_Wall(iMarker) : config.GetViscous_Wall(iMarker))) continue;
    if (geometry.GetnElem_Bound(iMarker) && (!geometry.bound || !geometry.bound[iMarker])) return false;

    for (unsigned long iElem = 0; iElem < geometry.GetnElem_Bound(iMarker); ++iElem) {
      const CPrimalGrid* element = geometry.bound[iMarker][iElem];
      if (!element) return false;
      const unsigned short type = element->GetVTK_Type();
      const unsigned short nNodes = element->GetnNodes();
      if (type != TRIANGLE && type != QUADRILATERAL) return false;
      if ((type == TRIANGLE && nNodes != 3) || (type == QUADRILATERAL && nNodes != 4)) return false;

      for (unsigned short iNode = 0; iNode < nNodes; ++iNode) {
        const unsigned long point = element->GetNode(iNode);
        meshToSurface[point] = 1;
        wall.conn.push_back(point);
      }
      wall.markers.push_back(iMarker);
      wall.types.push_back(type);
      wall.elems.push_back(iElem);
    }
  }

  if (!wall.types.empty() && wall.nDim != 3) return false;
  if (geometry.GetnPoint() != 0 && !geometry.nodes) return false;

  unsigned long nSurfacePoints = 0;
  for (unsigned long point = 0; point < geometry.GetnPoint(); ++point) {
    if (!meshToSurface[point]) continue;
    meshToSurface[point] = nSurfacePoints++;
    for (unsigned short dim = 0; dim < wall.nDim; ++dim)
      wall.coor.push_back(geometry.nodes->GetCoord(point, dim));
  }
  for (auto& point : wall.conn) point = meshToSurface[point];
  return true;
}

bool BuildTarget(CGeometry& geometry, Target& target) {
  target.geometry = &geometry;

  if (geometry.GetnDim() != 3 || (geometry.GetnPoint() != 0 && !geometry.nodes)) return false;
  const size_t count = geometry.GetnPoint();
  if (count > std::numeric_limits<size_t>::max() / 3) return false;
  target.xyz.resize(count * 3);
  SU2_OMP(parallel for schedule(static))
  for (size_t point = 0; point < count; ++point)
    for (unsigned short dim = 0; dim < 3; ++dim)
      target.xyz[point * 3 + dim] = static_cast<double>(SU2_TYPE::GetValue(geometry.nodes->GetCoord(point, dim)));
  target.hits.resize(count);
  target.best.resize(count);
  return true;
}

int RankOfFace(const GlobalWall& wall, int face) {
  const auto it = std::upper_bound(wall.faceOffsets.begin(), wall.faceOffsets.end(), static_cast<unsigned long>(face));
  return static_cast<int>(it - wall.faceOffsets.begin() - 1);
}

void ReportMismatch(int source, int target, size_t point, const Hit& hit, int hitRank, unsigned short hitMarker,
                    unsigned long hitElem, double referenceDistance, int referenceRank,
                    unsigned short referenceMarker, unsigned long referenceElem) {
  std::fprintf(stderr,
               "SU2 wall query verification failed: rank %d, source zone %d, target zone %d, point %zu, "
               "GPU(distance %.17g, face %d, rank %d, marker %u, elem %lu), CPU(distance %.17g, rank %d, marker %u, elem %lu)\n",
               SU2_MPI::GetRank(), source, target, point, hit.distance, hit.face, hitRank,
               static_cast<unsigned>(hitMarker), hitElem, referenceDistance, referenceRank,
               static_cast<unsigned>(referenceMarker), referenceElem);
}

}  // namespace

bool TryWallDistance(const CConfig* const* configs, CGeometry**** geometry, int instance, const unsigned char* needed, int zones,
                     bool verify, bool& allEmpty) {
  allEmpty = true;

  bool valid = zones >= 0 && instance >= 0 && (zones == 0 || (configs && geometry && needed));
  if (!Agree(valid)) return false;
  // Every rank must enter the same sequence of source and target collectives.
  if (SU2_MPI::GetSize() > 1) {
    int options[] = {zones, instance, verify};
    SU2_MPI::Bcast(options, 3, MPI_INT, MASTER_NODE, SU2_MPI::GetComm());
    if (!Agree(options[0] == zones && options[1] == instance && options[2] == verify)) return false;
    for (int zone = 0; zone < zones; ++zone) {
      int selected = needed[zone];
      SU2_MPI::Bcast(&selected, 1, MPI_INT, MASTER_NODE, SU2_MPI::GetComm());
      if (!Agree(selected == needed[zone])) return false;
    }
  }
  if (zones == 0) return true;

  std::shared_ptr<DeviceWall> plan;
#ifdef SU2_CUDA_CUBQL
  if (!verify) {
    try {
      plan = std::make_shared<DeviceWall>();
      plan->query = QueryDevice;
      plan->sources.reserve(zones);
    } catch (...) {
      plan.reset();
    }
    if (!Agree(bool(plan))) return false;
  }
#endif
  const int devices = DeviceCount();
  if (!Agree(devices > 0)) return false;

  const int nRanks = SU2_MPI::GetSize();
  vector<LocalWall> localWalls;
  vector<Target> targets;
  vector<int> coorCounts, coorDispls, connCounts, connDispls, faceCounts, faceDispls;

  bool ready = true;
  try {
    localWalls.resize(zones);
    targets.resize(zones);
    coorCounts.resize(nRanks);
    coorDispls.resize(nRanks);
    connCounts.resize(nRanks);
    connDispls.resize(nRanks);
    faceCounts.resize(nRanks);
    faceDispls.resize(nRanks);
    for (int zone = 0; zone < zones; ++zone) {
      if (!configs[zone] || !geometry[zone] || !geometry[zone][instance] ||
          !geometry[zone][instance][MESH_0]) {
        ready = false;
        break;
      }
      CGeometry& mesh = *geometry[zone][instance][MESH_0];
      ready = !configs[zone]->GetFEMSolver() && ExtractFiniteVolumeWall(mesh, *configs[zone], localWalls[zone]);
      if (!ready) break;
      if (needed[zone] && !plan) {
        ready = BuildTarget(mesh, targets[zone]);
        if (ready && verify)
          targets[zone].referenceBest.assign(mesh.GetnPoint(), std::numeric_limits<double>::max());
        if (!ready) break;
      }
    }
    for (const auto& wall : localWalls) {
      ready = ready && FitsInt(wall.coor.size()) && FitsInt(wall.conn.size()) && FitsInt(wall.types.size()) &&
              FitsInt(wall.markers.size()) && FitsInt(wall.elems.size());
    }
  } catch (...) {
    ready = false;
  }
  if (!Agree(ready)) return false;

  bool foundWall = false;
  for (int source = 0; source < zones; ++source) {
    const LocalWall& local = localWalls[source];
    const int localCoor = static_cast<int>(local.coor.size());
    const int localConn = static_cast<int>(local.conn.size());
    const int localFaces = static_cast<int>(local.types.size());

    SU2_MPI::Allgather(&localCoor, 1, MPI_INT, coorCounts.data(), 1, MPI_INT, SU2_MPI::GetComm());
    SU2_MPI::Allgather(&localConn, 1, MPI_INT, connCounts.data(), 1, MPI_INT, SU2_MPI::GetComm());
    SU2_MPI::Allgather(&localFaces, 1, MPI_INT, faceCounts.data(), 1, MPI_INT, SU2_MPI::GetComm());

    int totalCoor = 0, totalConn = 0, totalFaces = 0;
    bool countsOK = AccumulateSizes(coorCounts, coorDispls, totalCoor) &&
                    AccumulateSizes(connCounts, connDispls, totalConn) &&
                    AccumulateSizes(faceCounts, faceDispls, totalFaces);
    if (!Agree(countsOK)) return false;
    if (!totalFaces) continue;

    GlobalWall wall;
    ready = true;
    try {
      wall.coor.resize(totalCoor);
      wall.conn.resize(totalConn);
      wall.elems.resize(totalFaces);
      wall.types.resize(totalFaces);
      wall.markers.resize(totalFaces);
      wall.faces.resize(totalFaces);
      wall.faceOffsets.resize(nRanks + 1);
    } catch (...) {
      ready = false;
    }
    if (!Agree(ready)) return false;

    SU2_MPI::Allgatherv(local.coor.data(), localCoor, MPI_DOUBLE, wall.coor.data(), coorCounts.data(),
                        coorDispls.data(), MPI_DOUBLE, SU2_MPI::GetComm());
    SU2_MPI::Allgatherv(local.conn.data(), localConn, MPI_UNSIGNED_LONG, wall.conn.data(), connCounts.data(),
                        connDispls.data(), MPI_UNSIGNED_LONG, SU2_MPI::GetComm());
    SU2_MPI::Allgatherv(local.types.data(), localFaces, MPI_UNSIGNED_SHORT, wall.types.data(), faceCounts.data(),
                        faceDispls.data(), MPI_UNSIGNED_SHORT, SU2_MPI::GetComm());
    SU2_MPI::Allgatherv(local.markers.data(), localFaces, MPI_UNSIGNED_SHORT, wall.markers.data(), faceCounts.data(),
                        faceDispls.data(), MPI_UNSIGNED_SHORT, SU2_MPI::GetComm());
    SU2_MPI::Allgatherv(local.elems.data(), localFaces, MPI_UNSIGNED_LONG, wall.elems.data(), faceCounts.data(),
                        faceDispls.data(), MPI_UNSIGNED_LONG, SU2_MPI::GetComm());

    wall.nFaces = totalFaces;
    wall.faceOffsets[0] = 0;
    for (int r = 0; r < nRanks; ++r) wall.faceOffsets[r + 1] = wall.faceOffsets[r] + faceCounts[r];

    // Each rank has numbered surface vertices independently, starting at zero.
    // Rebase only the gathered copy. The original ADT must see local numbering.
    for (int r = 0; r < nRanks; ++r) {
      const auto offset = static_cast<unsigned long>(coorDispls[r] / 3);
      for (int k = 0; k < connCounts[r]; ++k) wall.conn[connDispls[r] + k] += offset;
    }
    size_t connOffset = 0;
    for (int face = 0; face < totalFaces; ++face) {
      const int n = wall.types[face] == TRIANGLE ? 3 : 4;
      wall.faces[face].n = n;
      for (int node = 0; node < n; ++node) {
        const unsigned long point = wall.conn[connOffset++];
        for (int dim = 0; dim < 3; ++dim)
          wall.faces[face].xyz[node][dim] =
              static_cast<double>(SU2_TYPE::GetValue(wall.coor[static_cast<size_t>(point) * 3 + dim]));
      }
    }
    foundWall = true;
    if (plan) {
      plan->sources.push_back(std::move(wall.faces));
      continue;
    }

    std::unique_ptr<CADTElemClass> reference;
    ready = true;
    try {
      if (verify) {
        // The ADT input is already global. A second collective gather here
        // would also strand peers if a rank failed to allocate the tree.
        vector<unsigned long> faceIDs(totalFaces);
        std::iota(faceIDs.begin(), faceIDs.end(), 0ul);
        reference = std::make_unique<CADTElemClass>(3, wall.coor, wall.conn, wall.types, wall.markers, faceIDs, false);
        ready = reference && !reference->IsEmpty();
      }
    } catch (...) {
      ready = false;
    }
    if (!Agree(ready)) return false;

    for (int targetZone = 0; targetZone < zones; ++targetZone) {
      if (!needed[targetZone]) continue;
      Target& target = targets[targetZone];
      const size_t count = target.xyz.size() / 3;
      ready = true;
      try {
        if (count != 0) ready = Query(wall.faces.data(), wall.nFaces, target.xyz.data(), count, devices, target.hits.data());
        for (size_t point = 0; point < count && ready; ++point) {
          const Hit& hit = target.hits[point];
          Candidate& best = target.best[point];
          const bool closer = hit.distance < best.distance;
          if (!closer && !verify) continue;
          const int hitRank = RankOfFace(wall, hit.face);
          const unsigned short hitMarker = wall.markers[hit.face];
          const unsigned long hitElem = wall.elems[hit.face];

          if (verify) {
            unsigned short referenceMarker = 0;
            unsigned long referenceFace = 0;
            int localRank = -1;
            su2double referenceDistance = 0.0;
            reference->DetermineNearestElement(target.xyz.data() + point * 3, referenceDistance, referenceMarker,
                                               referenceFace, localRank);
            if (referenceFace >= wall.elems.size()) {
              ready = false;
              break;
            }
            const int referenceRank = RankOfFace(wall, static_cast<int>(referenceFace));
            const auto referenceElem = wall.elems[referenceFace];
            const double cpuDistance = static_cast<double>(SU2_TYPE::GetValue(referenceDistance));
            double& previous = target.referenceBest[point];
            if (closer != (cpuDistance < previous) ||
                !DistancesMatch(hit.distance, cpuDistance) || hitRank != referenceRank ||
                hitMarker != referenceMarker || hitElem != referenceElem) {
              ReportMismatch(source, targetZone, point, hit, hitRank, hitMarker, hitElem, cpuDistance, referenceRank,
                             referenceMarker, referenceElem);
              ready = false;
              break;
            }
            previous = std::min(previous, cpuDistance);
          }

          if (closer) {
            best.distance = hit.distance;
            best.rank = hitRank;
            best.source = source;
            best.marker = hitMarker;
            best.elem = hitElem;
          }
        }
      } catch (...) {
        ready = false;
      }
      if (!Agree(ready)) return false;
    }
  }

  if (plan) {
    for (int zone = 0; zone < zones; ++zone)
      if (needed[zone]) geometry[zone][instance][MESH_0]->deviceWall = plan;
    allEmpty = !foundWall;
    return true;
  }

  // No wall value is visible to the solver until all zones and ranks have succeeded.
  for (int zone = 0; zone < zones; ++zone) {
    if (!foundWall || !needed[zone]) continue;
    Target& target = targets[zone];
    SU2_OMP(parallel for schedule(static))
    for (size_t point = 0; point < target.best.size(); ++point) {
      const Candidate& best = target.best[point];
      if (best.distance >= target.geometry->nodes->GetWall_Distance(point)) continue;
      target.geometry->nodes->SetWall_Distance(point, best.distance, best.rank, static_cast<unsigned short>(best.source),
                                               best.marker, best.elem);
    }
  }
  allEmpty = !foundWall;
  return true;
}

}  // namespace su2wall
