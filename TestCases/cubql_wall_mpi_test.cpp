/*!
 * \file cubql_wall_mpi_test.cpp
 * \brief CPU-only MPI regression for wall replication, metadata and collective failure.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "../Common/include/geometry/CPhysicalGeometry.hpp"
#include "../Common/include/geometry/primal_grid/CLine.hpp"
#include "../Common/include/geometry/primal_grid/CQuadrilateral.hpp"
#include "../Common/include/geometry/primal_grid/CTriangle.hpp"
#include "../Common/src/geometry/wall_types.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace {
constexpr double untouched = std::numeric_limits<double>::max();

// Rank 0 owns a triangle, rank 1 a quadrilateral. Both local node lists start at zero.
// Rank 2 has queries only. Higher ranks have neither queries nor faces.
struct Fixture : CGeometry {
  // Construct the independent reference directly from local surface vertices.
  std::unique_ptr<CADTElemClass> ComputeViscousWallADT(const CConfig*) const override {
    std::vector<su2double> xyz;
    std::vector<unsigned long> conn, elems;
    std::vector<unsigned short> types, markers;
    for (unsigned short m = 0; m < nMarker; ++m) {
      if (!nElem_Bound[m]) continue;
      auto* face = bound[m][0];
      for (unsigned j = 0; j < face->GetnNodes(); ++j) {
        auto* x = nodes->GetCoord(face->GetNode(j));
        xyz.insert(xyz.end(), x, x + 3);
        conn.push_back(j);
      }
      types.push_back(face->GetVTK_Type());
      markers.push_back(m);
      elems.push_back(0);
    }
    return std::make_unique<CADTElemClass>(3, xyz, conn, types, markers, elems, true);
  }

  Fixture(CConfig& config, int zone, bool walls, bool unsupported = false) {
    const int owner = SU2_MPI::GetRank();
    nMarker = 2;
    nDim = 3;
    nPointDomain = nPoint = owner < 3 ? 8 : 0;
    nElem_Bound = new unsigned long[nMarker]();
    bound = new CPrimalGrid**[nMarker]();
    if (!nPoint) return;
    nodes = new CPoint(nPoint, nDim, MESH_0, &config);
    const double x = zone * 20. + owner * 10.;
    const double xyz[8][3] = {{x,0,0}, {x+1,0,0}, {x,1,0}, {x+1,1,0},
                              {.25,.25,.5}, {10.25,.25,.5}, {20.25,.25,.5}, {30.25,.25,.5}};
    for (unsigned i = 0; i < nPoint; ++i) {
      nodes->SetCoord(i, xyz[i]);
      nodes->SetWall_Distance(i, untouched);
    }
    if (!walls || owner >= 2) return;
    nElem_Bound[owner] = 1;
    bound[owner] = new CPrimalGrid*[1];
    if (owner == 0) bound[0][0] = new CTriangle(0, 1, 2);
    else if (unsupported) bound[1][0] = new CLine(0, 1);
    else bound[1][0] = new CQuadrilateral(0, 1, 3, 2);
  }
};

bool run(CConfig& config, bool walls, bool inject) {
  // Only rank 1 owns a quadrilateral. Inject a line there to test collective failure.
  Fixture first(config, 0, walls), second(config, 1, walls, inject);
  const CConfig* configs[] = {&config, &config};
  CGeometry* grid0[] = {&first};
  CGeometry* grid1[] = {&second};
  CGeometry** inst0[] = {grid0};
  CGeometry** inst1[] = {grid1};
  CGeometry*** zones[] = {inst0, inst1};
  const unsigned char needed[] = {1, 1};
  bool empty = false;
  const unsigned char inconsistent[] = {1, static_cast<unsigned char>(SU2_MPI::GetRank() != 1)};
  if (su2wall::TryWallDistance(configs, zones, 0, inconsistent, 2, true, empty)) return false;
  const bool ok = su2wall::TryWallDistance(configs, zones, 0, needed, 2, true, empty);
  if (inject ? ok : !ok || empty == walls) return false;
  std::unique_ptr<CADTElemClass> reference[2];
  if (walls && !inject) {
    reference[0] = first.ComputeViscousWallADT(&config);
    reference[1] = second.ComputeViscousWallADT(&config);
  }
  for (auto* mesh : {&first, &second}) {
    if (!mesh->GetnPoint()) continue;
    if (inject || !walls) {
      for (int i = 0; i < 8; ++i)
        if (mesh->nodes->GetWall_Distance(i) != untouched) return false;
      continue;
    }
    // Check the local-ADT verification strategy with an independently gathered SU2 ADT.
    // Even a rank with no queries must participate, so construct references outside this loop.
    // Encode (rank, zone, marker) into roughness using SU2's actual lookup.
    const double roughness[2][2][2] = {{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}};
    mesh->nodes->SetWallRoughness(roughness);
    const double expected[] = {1, 6, 3, 8};
    for (unsigned i = 0; i < 4; ++i) {
      int rank = -1;
      unsigned short marker = 0;
      unsigned long elem = 0;
      double distance = 0.;
      reference[i / 2]->DetermineNearestElement(mesh->nodes->GetCoord(4+i), distance, marker, elem, rank);
      if (rank != static_cast<int>(i % 2) || marker != i % 2 || elem != 0 || distance != .5 ||
          std::abs(mesh->nodes->GetWall_Distance(4+i) - distance) > 1.e-13 ||
          mesh->nodes->GetRoughnessHeight(4+i) != expected[i]) return false;
    }
  }
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  SU2_MPI::Init(&argc, &argv);
  int local = 0, passed = 0;
  if (argc == 2 && SU2_MPI::GetSize() >= 2) {
    CConfig config(argv[1], SU2_COMPONENT::SU2_CFD, false);
    config.SetnMarker_All(2);
    for (int m = 0; m < 2; ++m) config.SetMarker_All_KindBC(m, HEAT_FLUX);
    local = run(config, true, false);
    local &= run(config, false, false);
    local &= run(config, true, true);
  }
  SU2_MPI::Allreduce(&local, &passed, 1, MPI_INT, MPI_MIN, SU2_MPI::GetComm());
  if (SU2_MPI::GetRank() == 0)
    std::cout << (passed ? "PASS" : "FAIL") << " CPU wall replication on " << SU2_MPI::GetSize() << " ranks" << std::endl;
  SU2_MPI::Finalize();
  return passed ? 0 : 1;
}
