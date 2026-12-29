/*!
 * \file CStaticOverset.hpp
 * \brief Static, point-based overset constraints for the finite-volume solver.
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

#include "../../../Common/include/containers/C2DContainer.hpp"
#include <array>
#include <string>
#include <utility>
#include <vector>

class CGeometry;
class CConfig;
class CSolver;

/*! One mesh owns one interpolation plan, shared by flow and turbulence.
 * Only owned receivers are written. SU2's normal halo exchange follows the projection. */
class CStaticOverset final {
  using Index = unsigned long;
  enum class Kind : unsigned char { Solve, Hole, Receiver };
  struct Term {
    Index source;  ///< Owned point index or nOwned + slot in the receive buffer.
    passivedouble weight;
  };
  std::vector<Kind> kind;
  std::vector<Index> receivers, offsets{0}, sendPoints;
  std::vector<Term> terms;
  std::vector<int> sendCounts, recvCounts, sendOffsets, recvOffsets;
  std::vector<su2double> sendBuffer, recvBuffer;
  Index nOwned = 0, globalSolve = 0, localSolve = 0;
  unsigned short bufferWidth = 0;
  bool lagged = false, restoringSnapshot = false;
  std::vector<bool> sstWall;
  std::vector<std::vector<su2double>> sstWallSpacing;

  /*! \brief Cache the shortest off-wall edge using globally reconciled wall flags. */
  void CacheSSTWallSpacing(const CGeometry& geometry, const CConfig& config, const std::vector<int>& wallFlags);

  struct Panel {
    std::array<Index, 4> point{};
    unsigned short corners = 0;
    Index patch = 0;
  };
  struct Part {
    std::string name;
    std::vector<Panel> faces;
  };
  std::vector<Part> parts;
  std::vector<std::string> blockNames;
  std::vector<std::pair<Index, Index>> blockRanges;
  std::vector<int> blockZones;  ///< Root-only Tecplot zone for each explicitly mapped source block.
  /*! \brief Check source blocks against global face connectivity before starting the solver. */
  void InitializeTecplotZones(const CGeometry& geometry);
  void InitializeSurface(const CGeometry& geometry, const CConfig& config);

 public:
  /* Cache area and first moments per owned vertex so even a warped panel
   * spanning ranks needs no per-iteration surface data exchange. */
  struct WallWeight {
    double area = 0, normal[3]{}, first[3]{}, tensor[3][3]{};
    void Add(su2double scale, const su2double* shear, const su2double* origin, su2double length,
             su2double* force, su2double* moment, su2double* mx, su2double* my, su2double* mz) const;
  };
 private:
  std::vector<std::vector<WallWeight>> wallWeights;

 public:
  /*! \brief Validate overset destinations on the master before opening any run files. */
  static void ValidateOutputPaths(const CConfig& config, const std::string& configPath);
  bool HasMixsur() const { return !wallWeights.empty(); }
  const WallWeight& Weight(Index marker, Index vertex) const { return wallWeights[marker][vertex]; }
  void WriteTecplot(const CGeometry& geometry, const CConfig& config, CSolver** solvers) const;
  CStaticOverset(const CGeometry& geometry, const CConfig& config);
  /* Immutable topology for the resident solver. Remote source i is encoded
   * as nOwned+i. MPI counts used by Apply are scaled by the current field width. */
  const auto& ReceiverRows() const { return receivers; }
  const auto& RowOffsets() const { return offsets; }
  const auto& DonorTerms() const { return terms; }
  const auto& SendPoints() const { return sendPoints; }
  int SendCount(int p) const { return sendCounts[p] / (bufferWidth ? bufferWidth : 1); }
  int RecvCount(int p) const { return recvCounts[p] / (bufferWidth ? bufferWidth : 1); }
  unsigned char PointKind(Index i) const {
    return IsSSTWallReceiver(i) ? 3 : static_cast<unsigned char>(kind[i]);
  }
  bool UsesSnapshot() const { return lagged; }
  /*! \brief During restart exchange the saved halo values without advancing lagged donor chains. */
  void SetRestoringSnapshot(bool loading) { restoringSnapshot = loading && lagged; }
  /*! \brief A lagged adiabatic wall receiver, including partition halo copies. */
  bool IsSSTWallReceiver(Index point) const { return !sstWall.empty() && sstWall[point]; }
  /*!
   * \brief Return the local wall spacing used by the lagged SST omega condition.
   * \param[in] marker - Local viscous wall marker.
   * \param[in] vertex - Owned vertex on the marker.
   * \return Shortest positive off-wall edge length, or SU2's native spacing if none exists.
   */
  su2double GetSSTWallSpacing(unsigned short marker, Index vertex) const { return sstWallSpacing[marker][vertex]; }
  bool IsConstrained(Index point) const { return kind[point] != Kind::Solve; }
  Index SolveCount(bool global) const { return global ? globalSolve : localSolve; }
  void Apply(su2activematrix& solution, bool sst = false);
};
