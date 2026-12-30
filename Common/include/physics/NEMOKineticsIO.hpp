/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
/*! \file NEMOKineticsIO.hpp
 *  \brief Host-side reader for the AIR-5 two-temperature reaction table.
 */
#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "NEMOKinetics.hpp"

namespace su2::kinetics {

/*!
 * Each nonempty line has one record. Fields use whitespace separators, # starts a comment.
 *
 *   SU2_AIR5_TABLE_2T 1
 *   UNITS mol/cm3 s K
 *   SPECIES N2 O2 NO N O
 *   REACTION <id> A b theta af ab tmin tmax [tminBack tmaxBack] eff1 eff2 eff3 eff4 eff5 kc0 kc1 kc2 kc3 kc4
 *
 * List each reversible reaction below once in any order. The fixed stoichiometries conserve N and O.
 * Each reaction can omit both reverse limits to use the forward limits in both directions.
 * A > 0, theta >= 0, 0 <= af, ab <= 1 and 0 < min < max for both ranges. Efficiencies follow the declared
 * species order. Dissociations require nonnegative efficiencies with at least one positive entry.
 * Exchanges have five zero efficiencies. The kc coefficients retain their polynomial order.
 * The returned table always uses the order of the arrays below.
 */
inline Mechanism LoadMechanism(const std::string& path) {
  constexpr std::array<const char*, 5> species = {"N2", "O2", "NO", "N", "O"};
  constexpr std::array<const char*, 5> reactions = {"N2+M=2N+M", "O2+M=2O+M", "NO+M=N+O+M", "N2+O=NO+N", "NO+O=O2+N"};
  std::ifstream file(path);
  if (!file) throw std::runtime_error("Cannot open NEMO mechanism file '" + path + "'");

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
      for (std::string field; row >> field;) fields.push_back(field);
      if (!fields.empty()) return true;
    }
    ++line;
    if (file.bad() || !file.eof()) throw error("Failed to read NEMO mechanism file");
    return false;
  };
  if (!next() || fields != std::vector<std::string>{"SU2_AIR5_TABLE_2T", "1"})
    throw error("Expected 'SU2_AIR5_TABLE_2T 1'");
  if (!next() || fields != std::vector<std::string>{"UNITS", "mol/cm3", "s", "K"})
    throw error("Expected 'UNITS mol/cm3 s K'");
  if (!next() || fields.size() != 6 || fields[0] != "SPECIES")
    throw error("Expected SPECIES and five AIR-5 species names");

  auto lookup = [&](const auto& names, const auto& name, auto& seen) {
    const auto it = std::find(names.begin(), names.end(), name);
    if (it == names.end()) throw error("Unknown AIR-5 identifier '" + name + "'");
    const std::size_t index = it - names.begin();
    if (seen[index]) throw error("Duplicate AIR-5 identifier '" + name + "'");
    seen[index] = true;
    return index;
  };
  std::array<std::size_t, 5> order{};
  std::array<bool, 5> seen_species{}, seen_reactions{};
  for (std::size_t i = 0; i < species.size(); ++i) order[i] = lookup(species, fields[i + 1], seen_species);

  Mechanism table{};
  while (next()) {
    const bool reverse_limits = fields.size() == 21;
    if ((!reverse_limits && fields.size() != 19) || fields[0] != "REACTION")
      throw error("Expected REACTION, a reversible reaction ID and 17 or 19 numeric parameters");
    const std::size_t index = lookup(reactions, fields[1], seen_reactions);
    auto number = [&](std::size_t column) {
      const auto& token = fields[column];
      const char* begin = token.data();
      const char* end = begin + token.size();
      // Floating-point from_chars is locale-independent but does not accept a leading plus.
      if (*begin == '+' && token.size() > 1 && token[1] != '-') ++begin;
      double value;
      const auto result = std::from_chars(begin, end, value);
      // Exclude nan and inf spellings even if the compiler optimizes away isfinite under fast-math.
      if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(value) ||
          token.find_first_not_of("0123456789eE+-.") != std::string::npos)
        throw error("Invalid number '" + token + "' in column " + std::to_string(column + 1));
      return value;
    };
    auto& r = table.reactions[index];
    r.A = number(2);
    r.b = number(3);
    r.theta = number(4);
    r.af = number(5);
    r.ab = number(6);
    r.tmin = number(7);
    r.tmax = number(8);
    r.tminBack = reverse_limits ? number(9) : r.tmin;
    r.tmaxBack = reverse_limits ? number(10) : r.tmax;
    if (r.A <= 0 || r.theta < 0) throw error("Expected A > 0 and theta >= 0");
    if (r.af < 0 || r.af > 1 || r.ab < 0 || r.ab > 1) throw error("Expected af and ab in [0, 1]");
    if (r.tmin <= 0 || r.tmin >= r.tmax) throw error("Expected 0 < tmin < tmax");
    if (r.tminBack <= 0 || r.tminBack >= r.tmaxBack) throw error("Expected 0 < tminBack < tmaxBack");

    const std::size_t first_eff = reverse_limits ? 11 : 9;
    bool has_collider = false;
    for (std::size_t i = 0; i < species.size(); ++i) {
      const double efficiency = number(first_eff + i);
      if (efficiency < 0) throw error("Negative collider efficiency for " + fields[1]);
      has_collider |= efficiency > 0;
      r.eff[order[i]] = efficiency;
      r.kc[i] = number(first_eff + species.size() + i);
    }
    if (index < 3 && !has_collider) throw error("Dissociation requires a positive collider efficiency");
    if (index >= 3 && has_collider) throw error("Exchange reactions require all-zero collider efficiencies");
  }
  for (std::size_t i = 0; i < reactions.size(); ++i)
    if (!seen_reactions[i]) throw error(std::string("Missing reaction ") + reactions[i]);
  table.enabled = true;
  return table;
}

}  // namespace su2::kinetics
