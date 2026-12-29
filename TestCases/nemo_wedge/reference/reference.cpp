// SPDX-License-Identifier: LGPL-2.1-or-later
// Standalone steady shock fitting for the 10-degree compression corner.
#include "march.hpp"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <sstream>

namespace {
using namespace wedge;
namespace fs = std::filesystem;
std::ofstream output(const fs::path& name, const char* fields) {
  std::ofstream f(name);
  f.exceptions(std::ios::badbit | std::ios::failbit);
  f << std::setprecision(16) << fields << '\n';
  return f;
}
void dump(std::ostream& f, const State& q) {
  Thermo s(q);
  f << ',' << q.p << ',' << s.rho << ',' << s.t << ',' << q.tv << ',' << s.u << ',' << q.speed * std::sin(q.phi) << ','
    << s.mach << ',' << q.phi / deg;
  for (double y : s.y) f << ',' << y;
  f << ',' << s.modes.energy;
}
double jump_defect(const State& up, const State& dn, double b) {
  const Thermo u(up), v(dn);
  const double n1 = up.speed * std::sin(b - up.phi), n2 = dn.speed * std::sin(b - dn.phi);
  return std::max({std::abs(u.rho * n1 / (v.rho * n2) - 1),
                   std::abs((up.p + u.rho * sq(n1)) / (dn.p + v.rho * sq(n2)) - 1),
                   std::abs(up.speed * std::cos(b - up.phi) / (dn.speed * std::cos(b - dn.phi)) - 1),
                   std::abs(u.modes.energy / v.modes.energy - 1)});
}
template <class T>
T number(const std::string& text) {
  std::istringstream stream(text);
  T value;
  if (!(stream >> value) || !stream.eof()) throw std::invalid_argument("Invalid number: " + text);
  return value;
}

void solve(const fs::path& out, int m, Physics mode, double seed, double fac) {
  if (m < 8 || m > 4096 || m % 2 || !(seed > 0 && seed < 1e-5 && fac > 0 && fac <= .65))
    throw std::invalid_argument("Expected even resolution [8,4096], 0 < seed < 1e-5 m and 0 < step factor <= 0.65");
  if (!fs::create_directories(out)) throw std::runtime_error("Use a new output directory: " + out.string());
  auto inflow = output(out / "inflow.csv", "x,domain_y,p,rho,T,Tv,u,v,M,phi,Y_N2,Y_O2,Y_NO,Y_N,Y_O,ev");
  auto front = output(out / "front.csv",
                      "x,y,beta,p_wall,domain_y,jump,mass,xmom,ymom,ev_budget,NO_budget,N_budget,O_budget,p,rho,T,Tv,u,"
                      "v,M,phi,Y_N2,Y_O2,Y_NO,Y_N,Y_O,ev");
  auto profiles = output(out / "profiles.csv", "x,y,p,rho,T,Tv,u,v,M,phi,Y_N2,Y_O2,Y_NO,Y_N,Y_O,ev");
  Inflow up;
  // Unobstructed inflow, sampled every 0.25 mm. The y-coordinate marks the
  // limit of the domain independent of any imposed top boundary condition.
  for (int i = 0; i <= 48; ++i) {
    if (i)
      for (int j = 0; j < 16; ++j) advance_uniform(up, .00025 / 16, mode);
    inflow << i * .25 << ',' << up.reach * 1000;
    dump(inflow, up.q);
    inflow << '\n';
  }
  const double b = tip_angle(up.q);
  const auto tip = Jump(b, up.q, Thermo(up.q)).downstream;
  front << 12 << ",0," << b / deg << ',' << tip.p << ',' << up.reach * 1000 << ',' << jump_defect(up.q, tip, b)
        << ",0,0,0,0,0,0,0";
  dump(front, tip);
  front << '\n';
  March solution(up, m, mode, seed, fac);
  const auto& l = solution.l;
  for (int i = 1; i <= 192; ++i) {
    const double xi = i * .00025, x = 12. + i * .25;
    solution.advance(xi);
    inflow << x << ',' << l.up.reach * 1000;
    dump(inflow, l.up.q);
    inflow << '\n';
    front << x << ',' << l.y * 1000 << ',' << l.beta / deg << ',' << l.q[0].p << ',' << l.up.reach * 1000 << ','
          << jump_defect(l.up.q, l.q.back(), l.beta);
    auto exact = flux(l, xi);
    for (int j = 0; j < Count; ++j) {
      const double scale = j >= NO ? l.acc[Mass] : l.acc[j];
      front << ',' << (exact[j] - l.acc[j]) / scale;
    }
    dump(front, l.q.back());
    front << '\n';
    for (int j = 0; j <= m; ++j) {
      const double y = xi * wallSlope + (l.y - xi * wallSlope) * j / m;
      profiles << x << ',' << y * 1000;
      dump(profiles, l.q[j]);
      profiles << '\n';
    }
    if (x == 42)
      std::cout << std::setprecision(12) << "N=" << m << "   x=42 mm  y=" << l.y * 1000 << " mm  beta=" << l.beta / deg
                << " deg  p2=" << l.q.back().p << " Pa  pw=" << l.q.front().p << " Pa\n";
  }
  front.close();
  inflow.close();
  profiles.close();
  std::cout << "steps=" << solution.steps << '\n';
}
}  // namespace
int main(int argc, char** argv) try {
  if (argc != 6) {
    std::cerr << "Usage: reference OUTDIR {full|frozen|relaxation} EVEN_INTERVALS SEED_M STEP_FACTOR\n";
    return 2;
  }
  const std::string name = argv[2];
  const Physics mode = name == "full"         ? Physics::full
                       : name == "frozen"     ? Physics::frozen
                       : name == "relaxation" ? Physics::relaxation
                                              : throw std::invalid_argument("mode");
  solve(argv[1], number<int>(argv[3]), mode, number<double>(argv[4]), number<double>(argv[5]));
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
