/*!
 * \file CStaticOversetAssembly.hpp
 * \brief Mesh-independent representation of overset constraints on global SU2 point IDs.
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

#include <utility>
#include <vector>
class CGeometry;
class CConfig;

namespace SU2Overset {
using Index = unsigned long;
struct Row {
  Index receiver;
  std::vector<std::pair<Index, double>> donors;
};
struct Connectivity {
  std::vector<Index> holes;
  std::vector<Row> rows;
};
Connectivity Assemble(const CGeometry& geometry, const CConfig& config);
}  // namespace SU2Overset
