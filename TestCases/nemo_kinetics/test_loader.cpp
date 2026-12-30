/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
/*! \file test_loader.cpp
 *  \brief Standalone CPU regression. Build with c++ -std=c++17 test_loader.cpp -o test_loader.
 */

#include "../../Common/include/physics/NEMOKineticsIO.hpp"

#include <filesystem>
#include <iostream>
#include <random>

namespace {
using su2::kinetics::LoadMechanism;
namespace fs = std::filesystem;

struct Fixture {
  const fs::path dir = fs::temp_directory_path() / ("su2_air5_" + std::to_string(std::random_device{}()));
  const std::string path = (dir / "test.mech").string();

  Fixture() {
    if (!fs::create_directory(dir)) throw std::runtime_error("Cannot create temporary fixture");
  }
  ~Fixture() {
    std::error_code ec;
    fs::remove(path, ec);
    fs::remove(dir, ec);
  }
  void write(const std::string& text) const {
    std::ofstream out(path);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << text;
    out.close();
  }
};

// Synthetic values for parser tests only. Shuffle species and reactions independently.
const std::string valid =
    "# Test only\r\n\n"
    "SU2_AIR5_TABLE_2T 1\n"
    "UNITS mol/cm3 s K\t# exact units\r\n"
    "SPECIES O NO N2 N O2\n"
    "REACTION NO+O=O2+N 5 0 0 1 1 400 8000 0 0 0 0 0 7 8 9 10 11\n"
    "REACTION NO+M=N+O+M 3 0 0 1 1 300 9000 0 0 0 1 0 0 0 0 0 0\n"
    "REACTION N2+M=2N+M +1e0 -2.5 400 .7 1 500 12000 5 3 1 4 2 -1 0 1 2 3\n"
    "REACTION N2+O=NO+N 4 0 0 1 0 400 8000 0 0 0 0 0 0 0 0 0 0\n"
    "REACTION O2+M=2O+M 2 0 0 0 1 400 8000 1 1 1 1 1 0 0 0 0 0# EOF";

int rejected = 0;
void reject(const std::string& path, const std::string& expected) {
  try {
    LoadMechanism(path);
  } catch (const std::runtime_error& e) {
    const std::string diagnostic = e.what();
    if (diagnostic.find(path) == std::string::npos || diagnostic.find(expected) == std::string::npos) throw;
    ++rejected;
    return;
  }
  throw std::runtime_error("Accepted bad input, expected " + expected);
}

void run() {
  Fixture file;
  reject(file.path, "Cannot open");
  file.write(valid);
  const auto m = LoadMechanism(file.path);
  const auto& r = m.reactions[0];
  if (!m.enabled || r.b != -2.5 || r.theta != 400 || r.af != .7 || r.ab != 1 || r.tmin != 500 || r.tmax != 12000)
    throw std::runtime_error("Incorrect Arrhenius or control parameters");
  for (int i = 0; i < 5; ++i)
    if (m.reactions[i].A != i + 1 || r.eff[i] != i + 1 || r.kc[i] != i - 1 || m.reactions[4].kc[i] != i + 7)
      throw std::runtime_error("Incorrect reaction, species or Kc mapping");

  for (const auto& reaction : m.reactions)
    if (reaction.tminBack != reaction.tmin || reaction.tmaxBack != reaction.tmax)
      throw std::runtime_error("Missing implicit reverse limits");

  auto mixed = valid;
  mixed.insert(mixed.find(" 5 3 1 4 2"), " 600 15000");
  file.write(mixed);
  const auto table = LoadMechanism(file.path);
  const auto& extended = table.reactions[0];
  if (extended.tmin != 500 || extended.tmax != 12000 || extended.tminBack != 600 || extended.tmaxBack != 15000)
    throw std::runtime_error("Incorrect explicit reverse limits");
  for (int i = 0; i < 5; ++i)
    if (extended.eff[i] != r.eff[i] || extended.kc[i] != r.kc[i])
      throw std::runtime_error("Incorrect column offsets after reverse limits");
  const double ones[] = {1, 1, 1, 1, 1};
  double omega[5];
  su2::kinetics::Rate rates[5];
  su2::kinetics::Evaluate(table, ones, ones, 16000, 16000, omega, rates);
  if (rates[0].tf != 12000 || rates[0].tb != 15000 || rates[1].tb != 8000)
    throw std::runtime_error("Incorrect upper limits in mixed table");
  su2::kinetics::Evaluate(table, ones, ones, 300, 300, omega, rates);
  if (rates[0].tf != 500 || rates[0].tb != 600 || rates[1].tb != 400)
    throw std::runtime_error("Incorrect lower limits in mixed table");

  auto bad = [&](const std::string& from, const std::string& to, const std::string& expected) {
    auto text = valid;
    text.replace(text.find(from), from.size(), to);
    file.write(text);
    reject(file.path, expected);
  };
  bad(valid, "", "SU2_AIR5_TABLE_2T");
  bad(valid, "# comment only", "SU2_AIR5_TABLE_2T");
  bad("_2T 1", "_2T 2", "SU2_AIR5_TABLE_2T");
  bad("mol/cm3", "mol/m3", "UNITS");
  bad("s K", "ms K", "UNITS");
  bad("s K", "s C", "UNITS");
  bad("N O2\n", "N\n", "SPECIES");
  bad("N O2\n", "N N2\n", "Duplicate");
  bad("N O2\n", "N Ar\n", "Unknown");
  bad("N2+M=2N+M", "N2+M=2O+M", "Unknown");
  bad("N2+M=2N+M", "O2+M=2O+M", "Duplicate");
  bad(valid.substr(valid.rfind("REACTION")), "", "Missing reaction O2+M=2O+M");
  bad("2 3\n", "2\n", "17 or 19 numeric");
  bad("2 3\n", "2 3 4\n", "17 or 19 numeric");
  bad("# EOF", "\nEND", "REACTION");
  for (auto value : {"nan", "inf", "-inf", "1e999", "1e-999", "0x1", "1a", "1e", "+-2", "2,5"})
    bad("-2.5", value, "Invalid number");
  bad("2 3\n", "2 nan\n", "Invalid number");
  bad("+1e0", "0", "A > 0");
  bad("+1e0", "-1", "A > 0");
  bad("400 .7", "-1 .7", "theta");
  bad(".7 1", "-0.1 1", "af");
  bad(".7 1", "0.7 1.1", "ab");
  bad("500 12000", "0 12000", "tmin");
  bad("500 12000", "500 500", "tmax");
  bad("500 12000", "500 400", "tmax");
  bad("500 12000", "500 12000 0 15000", "tminBack");
  bad("500 12000", "500 12000 600 600", "tmaxBack");
  bad("500 12000", "500 12000 600 500", "tmaxBack");
  bad("500 12000", "500 12000 600 inf", "Invalid number");
  bad("500 12000", "500 12000 600 15000 10", "17 or 19 numeric");
  bad("500 12000", "500 400 600 15000", "tmax");
  bad("500 12000 5", "500 12000 600 15000 -1", "Negative collider");
  bad("5 3 1 4 2", "5 3 -1 4 2", "Negative collider");
  bad("5 3 1 4 2", "0 0 0 0 0", "Dissociation");
  bad("0 0 0 0 0 7", "0 0 0 0 1 7", "Exchange");
}
}  // namespace

int main(int argc, char** argv) try {
  run();
  std::cout << "PASS AIR-5 loader: shuffled and mixed 19/21-column tables and " << rejected << " invalid inputs\n";
  for (int i = 1; i < argc; ++i) {
    LoadMechanism(argv[i]);
    std::cout << "PASS " << argv[i] << '\n';
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "FAIL " << e.what() << '\n';
  return 1;
}
