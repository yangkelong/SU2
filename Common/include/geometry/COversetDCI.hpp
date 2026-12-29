/*!
 * \file COversetDCI.hpp
 * \brief Stream point-based overset connectivity in original global ID order.
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

#include "../parallelization/mpi_structure.hpp"
#include <fstream>
#include <string>

namespace SU2Overset {
/* The partitioner needs only its local graph rows, while the solver retains
 * the full ordered stencils. Keep both consumers on the same file grammar.
 * Physical adjacency, weight and donor eligibility checks stay in the solver. */
template <class Hole, class Receiver, class Donor>
inline bool ReadDCI(const std::string& path, unsigned long n, Hole hole, Receiver receiver, Donor donor) {
  using Id = unsigned long;
  const auto fail = [&](const std::string& text) { SU2_MPI::Error("Overset DCI: " + text, CURRENT_FUNCTION); };
  std::ifstream file(path);
  std::string tag;
  Id version, points, holes, rows;
  if (!(file >> tag >> version >> points >> holes >> rows) || (tag != "SU2_DCI" && tag != "SU2_DCI_LAGGED") ||
      version != 1 || points != n || holes >= n || !rows || rows >= n - holes)
    fail("expected a version 1 point operator and valid point, hole and receiver counts in " + path);
  const bool lagged = tag == "SU2_DCI_LAGGED";
  for (Id i = 0; i < holes; ++i) {
    Id p;
    if (!(file >> p) || p >= n) fail("invalid hole list in " + path);
    hole(p);
  }
  for (Id i = 0; i < rows; ++i) {
    Id p, count;
    if (!(file >> p >> count) || p >= n || count == 0 || count > n - holes - (lagged ? 0 : rows))
      fail("invalid receiver or donor count in " + path);
    receiver(p, count);
    for (Id j = 0; j < count; ++j) {
      Id q;
      double w;
      if (!(file >> q >> w) || q >= n) fail("invalid donor entry for receiver " + std::to_string(p));
      donor(p, q, w);
    }
  }
  if (file >> tag) fail("trailing data in " + path);
  return lagged;
}
}  // namespace SU2Overset
