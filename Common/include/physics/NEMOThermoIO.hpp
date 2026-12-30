/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
/*! \file NEMOThermoIO.hpp
 *  \brief Host-side reader for neutral AIR-5 thermodynamic and relaxation data.
 */
#pragma once

#include <charconv>
#include <cmath>
#include <fstream>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "NEMOThermo2T.hpp"

namespace su2::thermal {

/*! Version 1 uses a fixed species order (N2, O2, NO, N, O). Each species
 * has three ranges with dimensionless NASA coefficients in file order.
 * An unused zero field separates the seven cp/R coefficients and the two
 * integration constants. Blank lines and comments starting with # are allowed.
 *
 *   SU2_AIR5_THERMO_2T 1
 *   UNITS kg/kmol K
 *   SPECIES <name> <molar mass> <Landau-Teller coefficient>
 *   RANGE <lo> <hi> c0 c1 c2 c3 c4 c5 c6 0 c8 c9
 */
inline Table LoadThermo(const std::string& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("Cannot open NEMO thermodynamic file '" + path + "'");

  std::size_t line = 0;
  auto error = [&](const std::string& message) {
    return std::runtime_error(path + ":" + std::to_string(line) + ": " + message);
  };
  std::vector<std::string> fields;
  auto next = [&]() {
    fields.clear();
    std::string text;
    while (std::getline(file, text)) {
      ++line;
      std::istringstream row(text.substr(0, text.find('#')));
      row.imbue(std::locale::classic());
      for (std::string token; row >> token;) fields.push_back(token);
      if (!fields.empty()) return true;
    }
    ++line;
    if (file.bad() || !file.eof()) throw error("Failed to read NEMO thermodynamic file");
    return false;
  };
  auto number = [&](std::size_t column) {
    const auto& s = fields[column];
    const char* begin = s.data();
    const char* end = begin + s.size();
    if (*begin == '+' && s.size() > 1 && s[1] != '-') ++begin;
    double x;
    const auto result = std::from_chars(begin, end, x);
    if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(x) ||
        s.find_first_not_of("0123456789eE+-.") != std::string::npos)
      throw error("Invalid number '" + s + "' in column " + std::to_string(column + 1));
    return x;
  };
  if (!next() || fields != std::vector<std::string>{"SU2_AIR5_THERMO_2T", "1"})
    throw error("Expected 'SU2_AIR5_THERMO_2T 1'");
  if (!next() || fields != std::vector<std::string>{"UNITS", "kg/kmol", "K"})
    throw error("Expected 'UNITS kg/kmol K'");

  constexpr const char* names[] = {"N2", "O2", "NO", "N", "O"};
  constexpr double limits[] = {200., 1000., 6000., 20000.};
  Table db{};
  db.ru = 6.022169e26 * 1.380622e-23;  // N_A k_B [J/(kmol K)] in this thermodynamic convention
  for (int i = 0; i < 5; ++i) {
    auto& sp = db.sp[i];
    const std::string name = names[i];
    if (!next() || fields.size() != 4 || fields[0] != "SPECIES" || fields[1] != name)
      throw error("Expected SPECIES " + name + " <mass> <alantel>");
    sp.mass = number(2);
    sp.alantel = number(3);
    if (sp.mass <= 0.) throw error("Expected a positive molar mass for " + name);
    if (i < 3 ? sp.alantel <= 0. : sp.alantel != 0.)
      throw error("Expected positive alantel for molecules and zero for atoms");

    for (int k = 0; k < 3; ++k) {
      auto& r = sp.fit[k];
      if (!next() || fields.size() != 13 || fields[0] != "RANGE")
        throw error("Expected RANGE <lo> <hi> and ten coefficients for " + name);
      r.lo = number(1);
      r.hi = number(2);
      if (r.lo != limits[k] || r.hi != limits[k + 1])
        throw error("Expected contiguous temperature ranges with bounds 200, 1000, 6000, 20000 K for " + name);
      for (int j = 0; j < 10; ++j) r.c[j] = number(3 + j);
      if (r.c[7] != 0.) throw error("Expected zero in reserved coefficient c7 for " + name);
    }
    sp.hRef = CurveH(db, i, 298.16);
    if (!std::isfinite(sp.hRef)) throw error("Invalid reference enthalpy for " + name);
    for (const auto& r : sp.fit) {
      for (const double t : {r.lo, (r.lo + r.hi) * .5, r.hi}) {
        const auto state = Properties(db, i, t, t);
        if (!std::isfinite(state.h) || !std::isfinite(state.cvtr) || !std::isfinite(state.cvve) ||
            state.cvtr <= 0. || state.cvve <= 0.)
          throw error("Invalid enthalpy or heat capacity for " + name + " at " + std::to_string(t) + " K");
      }
    }
  }
  if (next()) throw error("Unexpected record after the five AIR-5 species");
  const double n = db.sp[3].mass, o = db.sp[4].mass;
  const double expected[] = {2. * n, 2. * o, n + o};
  for (int i = 0; i < 3; ++i) {
    if (std::abs(db.sp[i].mass - expected[i]) > 1.e-12 * db.sp[i].mass)
      throw error(std::string("Inconsistent molar mass for ") + names[i]);
  }
  db.enabled = true;
  return db;
}

}  // namespace su2::thermal
