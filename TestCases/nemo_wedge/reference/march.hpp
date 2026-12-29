// SPDX-License-Identifier: LGPL-2.1-or-later
#pragma once
#include "front.hpp"
#include <vector>

namespace wedge {
// Integrals of the flux in x. Compare quadrature over the current section with
// the independently accumulated influx, pressure forces and volume sources.
enum Budget { Mass, Xmom, Ymom, EV, NO, N, O, Count };
using Totals = std::array<double, Count>;
struct Layer {
  Inflow up;
  double y = 0, beta = 0;
  Totals acc{};
  std::vector<State> q;
  explicit Layer(int m) : q(m + 1) {}

  void set_front() {
    q.back() = Jump(beta, up.q, Thermo(up.q)).downstream;
    q[0].phi = turn;
  }
  void add(double a, const Layer& rhs) {
    up = up.advance(a, rhs.up);
    y += a * rhs.y;
    beta += a * rhs.beta;
    for (int j = 0; j < Count; ++j) acc[j] += a * rhs.acc[j];
    for (std::size_t j = 0; j + 1 < q.size(); ++j) q[j] = q[j] + rhs.q[j] * a;
  }
};

inline double weight_simp(int i, int m) { return (i == 0 || i == m ? 1. : (i % 2 ? 4. : 2.)) / (3 * m); }

inline Totals flux(const Layer& l, double xi) {
  Totals f{};
  const int m = static_cast<int>(l.q.size()) - 1;
  for (int i = 0; i <= m; ++i) {
    const State& q = l.q[i];
    const Thermo s(q);
    const double a = weight_simp(i, m) * (l.y - wallSlope * xi);
    const double g = a * s.rho * s.u;
    f[Mass] += g;
    f[Xmom] += g * s.u + a * q.p;
    f[Ymom] += g * q.speed * std::sin(q.phi);
    f[EV] += g * s.modes.energy;
    f[NO] += g * q.no;
    f[N] += g * q.n;
    f[O] += g * q.o;
  }
  return f;
}

// Third-order biased derivative d/dy in the direction of the incoming
// characteristic. One-sided four-point stencils close the physical boundaries.
inline State gradient(const std::vector<State>& q, int i, int direction, double inv) {
  const int m = static_cast<int>(q.size()) - 1;
  const int left = std::clamp(i - (direction > 0 ? 2 : 1), 0, m - 3);
  constexpr double w[4][4] = {{-11, 18, -9, 2}, {-2, -3, 6, -1}, {1, -6, 3, 2}, {-2, 9, -18, 11}};
  State v{};
  for (int j = 0; j < 4; ++j) {
    if (left + j != i) v = v + (q[left + j] + q[i] * (-1)) * w[i - left][j];
  }
  return v * (inv / 6);
}

// Frozen acoustic characteristics in a mapped strip. s = tan(phi),
// k = sqrt(M_f^2-1), A = k/(rho V^2), mesh = dy/dx at fixed eta.
// Along C+ or C-: dphi +/- A dp = -/+ B dx/(k -/+ s).
inline void rhs(const Layer& l, double xi, Physics mode, Layer& d) {
  const int m = static_cast<int>(l.q.size()) - 1;
  const Thermo upstream_state(l.up.q);
  const Source incoming(l.up.q, upstream_state, mode);
  d.up = upstream_derivative(l.up.q, upstream_state, incoming);
  const Jump front(l.beta, l.up.q, upstream_state);
  d.y = std::tan(l.beta);
  const double width = l.y - wallSlope * xi;
  if (!(width > 0)) throw std::domain_error("Collapsed layer");
  const double g = d.y * upstream_state.rho * upstream_state.u;
  d.acc = {g,
           g * l.up.q.speed + d.y * l.up.q.p - wallSlope * l.q[0].p,
           l.q[0].p - l.up.q.p,
           g * upstream_state.modes.energy,
           g * l.up.q.no,
           g * l.up.q.n,
           g * l.up.q.o};
  for (int i = 0; i <= m; ++i) {
    const double mesh = wallSlope + (d.y - wallSlope) * i / m;
    const State& q = l.q[i];
    const Thermo s(q);
    const Source src(q, s, mode);
    const double t = std::tan(q.phi);
    const double A = s.k / (s.rho * sq(q.speed));
    const double plus = (s.k * t + 1) / (s.k - t), minus = (s.k * t - 1) / (s.k + t);
    if (!(plus > mesh && minus < mesh)) throw std::domain_error("Wrong characteristic direction");
    const State left = gradient(l.q, i, 1, m / width);
    const State right = gradient(l.q, i, -1, m / width);
    const double rp = -src.B / (s.k - t) - (plus - mesh) * (left.phi + A * left.p);
    const double rm = src.B / (s.k + t) - (minus - mesh) * (right.phi - A * right.p);
    if (i == m) {
      // Incoming C+ from inside the layer closes the shock polar. At a
      // curved shock the fluid deflection need not equal the wall angle.
      const double forcing = front.compatibility(A, l.up.q, 0, d.up.q.p, d.up.q.speed, incoming.dgamma);
      d.beta = (rp - forcing) / front.compatibility(A, l.up.q, 1, 0, 0, 0);
    } else {
      // At the wall, phi is prescribed. In the interior both acoustic
      // compatibility equations determine phi and p.
      const double adv = (i == 0 ? 0 : t - mesh);
      const State& deriv = adv > 0 ? left : right;
      State a = src.streamline + deriv * (-adv);
      a.p = i == 0 ? -rm / A : .5 * (rp - rm) / A;
      a.phi = i == 0 ? 0 : .5 * (rp + rm);
      a.speed = -(a.p + adv * deriv.p) / (s.rho * q.speed) - adv * deriv.speed;
      d.q[i] = a;
    }
    const double h = width * weight_simp(i, m);
    d.acc[EV] += h * src.omega;
    d.acc[NO] += h * src.w[2];
    d.acc[N] += h * src.w[3];
    d.acc[O] += h * src.w[4];
  }
}

struct March {
  Layer l, stage, k, sum;
  double xi, ratio;
  Physics mode;
  long long steps = 0;
  March(Inflow up, int m, Physics model, double seed, double fac)
      : l(m), stage(m), k(m), sum(m), xi(seed), ratio(fac / m), mode(model) {
    l.up = up;
    l.beta = tip_angle(l.up.q);
    l.y = std::tan(l.beta) * xi;
    advance_uniform(l.up, xi, mode);
    l.set_front();
    std::fill(l.q.begin(), l.q.end() - 1, l.q.back());
    l.q.front().phi = turn;
    l.acc = flux(l, xi);
  }

  void step(double h) {
    if (!(xi + h > xi)) throw std::runtime_error("Step size underflow");
    sum = l;
    for (int j = 0; j < 4; ++j) {
      const double factor = (j == 0 || j == 3) ? 1. / 6 : 1. / 3;
      const double offset = (j == 0 ? 0 : j == 3 ? 1 : .5);
      if (j != 0) {
        stage = l;
        stage.add(offset * h, k);
        stage.set_front();
      }
      rhs(j == 0 ? l : stage, xi + offset * h, mode, k);
      sum.add(factor * h, k);
    }
    sum.set_front();
    std::swap(l, sum);
    xi += h;
    ++steps;
  }
  void advance(double end) {
    while (xi < end) step(std::min(end - xi, ratio * xi));
  }
};
}  // namespace wedge
