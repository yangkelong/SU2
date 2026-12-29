/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

#include "NEMOMutation.hpp"
#include "NEMOMutationDerivative.hpp"
#include <cmath>

namespace su2gpu::nemo {

// Shared by the CUDA path and the direct library-vs-table unit test.
#ifdef __CUDACC__
#define NEMO_MPP_FN __device__ inline
#else
#define NEMO_MPP_FN inline
#endif

namespace rrho {

NEMO_MPP_FN int Lower(const double* a, int rows, int stride, double t) {
  int lo = 0, hi = rows - 1;
  while (lo + 1 < hi) {
    const int mid = lo + (hi - lo)/2;
    if (t <= a[mid*stride]) hi = mid;
    else lo = mid;
  }
  return lo;
}

struct Electronic {
  int stride;
  const double* row;
  double ratio;
  NEMO_MPP_FN Electronic(const Gas& g, double t) {
    const auto& m = *g.mutation;
    stride = 3 * g.ns + 1;
    row = m.electronic + stride * Lower(m.electronic, m.ne, stride, t);
    ratio = (t - row[0]) / (row[stride] - row[0]);
  }
  NEMO_MPP_FN double moment(int s, int j) const {
    const double* f = row + 1 + 3*s + j;
    return *f + ratio*(f[stride]-*f);
  }
};

struct State {
  double ev, ee, cv, ce;
};

NEMO_MPP_FN double Vibrational(const MutationTable& m, int s, double t) {
  double sum = 0.;
  for (int k = 0; k < m.modes[s]; ++k) {
    const double theta = m.vibrators[s][k];
    sum += theta/(exp(theta/t)-1.);
  }
  return sum;
}

NEMO_MPP_FN State Modes(const Gas& g, int s, double t, const Electronic& e) {
  const auto& m = *g.mutation;
  if (s < g.electrons) return {0.,1.5*t,0.,1.5};
  State y{};
  for (int k = 0; k < m.modes[s]; ++k) {
    const double theta = m.vibrators[s][k], x = theta/t, a = exp(x), b = a-1.;
    y.ev += theta / b;
    y.cv += x*x*a/(b*b);
  }
  const double z = e.moment(s,0), p = e.moment(s,1);
  if (z > 0.) {
    y.ee = p/z;
    if (g.species[s].levels > 1) y.ce = (e.moment(s,2)*z - p*p)/(t*t*z*z);
  }
  return y;
}

// Solve the two ChemNonEqTTv energy equations. T is linear after subtracting
// the vibration/electronic pool. Mutation++ tests the norm of *both* equations
// using specific energies, not energy per volume.
NEMO_MPP_FN bool Invert(const Gas& g, const double* u, double rho, double internal, double target, double& tv) {
  const double tol = 1.e-12 * (sqrt(internal*internal + target*target) + rho);
  const auto& m = *g.mutation;
  for (int iter = 0; iter <= 100; ++iter) {
    double energy = 0., cv = 0.;
    const Electronic e(g,tv);
    for (int i = 0; i < g.ns; ++i) {
      const auto z = Modes(g, i, tv, e);
      const double w = u[i]*m.ru/g.species[i].mass;
      energy += w*(z.ev+z.ee);
      cv += w*(z.cv+z.ce);
    }
    if (fabs(energy-target)*sqrt(2.) <= tol) return true;
    if (!(cv > 0.) || iter == 100) break;
    tv = fmax(tv + (target-energy)/cv, 0.1*tv);
  }
  return false;
}

NEMO_MPP_FN double Pool(RatePool pool, double t, double tv) {
  return pool == RatePool::T ? t : pool == RatePool::Tv ? tv : sqrt(t*tv);
}

// Species G°/(RT) - log(P°/(RT)) in the mol/m³ convention of the
// Mutation++ RateManager. The temperature-independent entropy is fixed by
// the library at the configured reference temperature.
NEMO_MPP_FN void Potential(const Gas& g, double t, double* value) {
  const auto& m = *g.mutation;
  const Electronic e(g,t);
  const double lt = log(t), c = log(m.atm/(m.ru*0.001*t));
  for (int i = 0; i < g.ns; ++i) {
    const double z = e.moment(i,0);
    double y = m.gibbs[i] - (2.5+m.rotation[i])*lt + m.shift[i]/t - c;
    if (z > 0.) y -= log(z);
    for (int j = 0; j < m.modes[i]; ++j) y += log1p(-exp(-m.vibrators[i][j]/t));
    value[i] = y;
  }
}

NEMO_MPP_FN double Rates(const Gas& g, const double* conc, double t, double tv, double* ws) {
  const auto& m = *g.mutation;
  double gibbs[maxSpecies], other[maxSpecies], impact = 0.;
  Potential(g,t,gibbs);
  for (int k = 0; k < g.nr; ++k) {
    const auto& r = m.reaction[k];
    const double tf = Pool(r.forward,t,tv), tb = Pool(r.backward,t,tv);
    double f = exp(r.lnA + r.power*log(tf) - r.activation/tf);
    double b = r.lnA + r.power*log(tb) - r.activation/tb;
    if (r.backward != RatePool::T) Potential(g,tb,other);
    const auto* potential = r.backward == RatePool::T ? gibbs : other;
    double prod = 1.;
    for (int l = 0; l < 3; ++l) {
      const int i = r.reactant[l], j = r.product[l];
      if (i >= 0) { f *= conc[i]; b -= potential[i]; }
      if (j >= 0) { prod *= conc[j]; b += potential[j]; }
    }
    double rate = f - (r.reversible ? exp(b)*prod : 0.);
    if (r.thirdBody) {
      double extra = 0.;
      for (int i = 0; i < g.ns; ++i) extra += conc[i]*r.efficiency[i];
      rate *= extra;
    }
    if (r.electronImpact) {
      double shift = 0.;
      for (int l = 0; l < 3; ++l) {
        if (r.reactant[l] >= 0) shift -= m.shift[r.reactant[l]];
        if (r.product[l] >= 0) shift += m.shift[r.product[l]];
      }
      impact -= rate*shift;
    }
    for (int l = 0; l < 3; ++l) {
      if (r.reactant[l] >= 0) ws[r.reactant[l]] -= rate;
      if (r.product[l] >= 0) ws[r.product[l]] += rate;
    }
  }
  for (int i = 0; i < g.ns; ++i) ws[i] *= g.species[i].mass * 0.001;
  return impact*m.ru*0.001;
}

struct CollisionFit {
  const double* base;
  double x;
  int stride;
  NEMO_MPP_FN CollisionFit(const MutationTable& m, double t) {
    constexpr int n = MutationTable::polynomialSize;
    stride = m.terms;
    // Each interval includes both bounds. Include the final interval even
    // when the temperature is exactly its lower bound.
    int i = Lower(m.collision, m.nc, m.stride, t);
    base = m.collision + i*m.stride;
    if (t > base[1] && i+1 < m.nc) base += m.stride;
    x = (t-base[0])*(n-1)/(base[1]-base[0]);
    base += 2;
  }
  NEMO_MPP_FN double operator()(int i) const {
    constexpr int n = MutationTable::polynomialSize;
    double y = base[(n-1)*stride+i];
    for (int j = n-2; j >= 0; --j) y = base[j*stride+i] + (x-j)*y;
    return y;
  }
};

// The first ten channels are areas, the remaining six are ratios. Electron
// collisions are evaluated at Tve and heavy collisions at T, both use the
// same screening length. Neutral pairs never require this table.
struct Debye {
  const double* a;
  const double* b;
  double scale, f;
  NEMO_MPP_FN Debye(const Gas& g, double t, double tv, double ne) : a(nullptr), b(nullptr), scale(0), f(0) {
    if (!g.electrons) return;
    const auto& m = *g.mutation;
    const double length = m.impactLength/t;
    const double lambda = fmin(sqrt(m.debyeSquared*tv/fmax(ne,1.e-16)),2.e4*length);
    const double theta = fmax(0.1,0.5*lambda/length);
    constexpr int width = MutationTable::channels+1;
    const int k = Lower(m.coulomb[0],MutationTable::knots,width,theta);
    a = m.coulomb[k];
    b = m.coulomb[k+1];
    f = (theta-b[0])/(b[0]-a[0]);
    scale = g.pi*lambda*lambda/(theta*theta);
  }
  NEMO_MPP_FN double operator()(int j) const {
    return (b[1+j]+(b[1+j]-a[1+j])*f)*(j < 10 ? scale : 1.);
  }
};

struct ElectronCollisions {
  const Gas& g;
  CollisionFit fit;
  Debye screened;
  int extra;
  NEMO_MPP_FN ElectronCollisions(const Gas& gas, double tv, double ne) :
      g(gas), fit(*gas.mutation,tv), screened(gas,tv,tv,ne) {
    const int n = gas.ns;
    extra = n + (g.transport.method == TransportTable::Method::ChapmanEnskog ? 3 : 1)*n*(n+1)/2;
  }
  // Q^(1,l), with l = 1..5.
  NEMO_MPP_FN double q(int i, int l) const {
    const auto& m = *g.mutation;
    if (!m.charge[i]) return fit(l == 1 ? g.ns+i : extra+(l-2)*g.ns+i);
    const int sign = m.charge[i] < 0;
    if (l == 1) return screened(sign);
    if (l == 2) return screened(sign)*screened(12+sign);
    if (l == 3) return screened(sign)*(1.25*screened(12+sign)-0.25*screened(10+sign));
    return screened(2*l-4+sign);
  }

  NEMO_MPP_FN double Conductivity(const double* x, double speed) const {
    double a = 0., b = 0., c = 0.;
    for (int i = 1; i < g.ns; ++i) {
      const double q1 = q(i,1), q2 = q(i,2), q3 = q(i,3), q4 = q(i,4), q5 = q(i,5);
      a += x[i]*(6.25*q1-15.*q2+12.*q3);
      b += x[i]*(175./16.*q1-315./8.*q2+57.*q3-30.*q4);
      c += x[i]*(1225./64.*q1-735./8.*q2+199.5*q3-210.*q4+90.*q5);
    }
    const double q22 = screened(3), q23 = screened(15)*q22, q24 = screened(9);
    a += sqrt(2.)*x[0]*q22;
    b += sqrt(2.)*x[0]*(1.75*q22-2.*q23);
    c += sqrt(2.)*x[0]*(77./16.*q22-7.*q23+5.*q24);
    return 75.*g.mutation->kb/64.*speed*x[0]*c/(a*c-b*b);
  }
};

NEMO_MPP_FN double ElasticExchange(const Gas& g, double t, double tv, const double* v, double total) {
  const double kb = g.mutation->kb, me = g.species[0].mass/g.avogadro;
  const double ne = v[0]/me, nd = total*g.avogadro*0.001;
  if (ne == 0. || t == tv) return 0.;
  const ElectronCollisions ei(g,tv,ne);
  double sum = 0.;
  for (int i = 1; i < g.ns; ++i) {
    const double mi = g.species[i].mass/g.avogadro;
    sum += (v[i]/mi/nd)*ei.q(i,1)/mi;
  }
  const double velocity = sqrt(kb*8.*tv/(g.pi*me));
  return 1.5*kb*ne*(t-tv)*(me*8./3.*velocity*nd*sum);
}

struct HeavyCollisions {
  const Gas& g;
  CollisionFit fit;
  Debye screened;
  double t;
  int pairs;
  NEMO_MPP_FN HeavyCollisions(const Gas& gas, double temp, double tv, double ne) :
      g(gas), fit(*gas.mutation,temp), screened(gas,temp,tv,ne), t(temp), pairs(gas.ns*(gas.ns+1)/2) {}
  NEMO_MPP_FN double Viscosity(int i) const {
    if (!g.mutation->charge[i]) return fit(i);
    const double mi = g.species[i].mass/g.avogadro;
    return 5./16.*sqrt(g.pi*g.mutation->kb*mi*t)/screened(3);
  }
  NEMO_MPP_FN double Pair(int i, int j, int k, int term = 0) const {
    const int charge = g.mutation->charge[i]*g.mutation->charge[j];
    if (!charge) return fit(k+term*pairs);
    const int sign = charge > 0;
    if (term == 1) return screened(2+sign)/screened(sign);
    if (term == 2) return screened(10+sign);
    const double mi = g.species[i].mass/g.avogadro, mj = g.species[j].mass/g.avogadro;
    return 3./16.*sqrt(2.*g.pi*g.mutation->kb*t*(mi+mj)/(mi*mj))/screened(sign);
  }
};


NEMO_MPP_FN double Sources(const Gas& g, const double* v, bool frozen, double* ws) {
  const double t = v[g.ns], tv = v[g.ns+1];
  const auto& m = *g.mutation;
  double conc[maxSpecies], total = 0.;
  for (int i = 0; i < g.ns; ++i) {
    ws[i] = 0.;
    conc[i] = v[i]/(0.001*g.species[i].mass);
    total += conc[i];
  }
  const double impact = frozen ? 0. : Rates(g,conc,t,tv,ws);
  const double ec = g.electrons ? conc[0] : 0.;
  const double pressure = 0.001*m.ru*((total-ec)*t + ec*tv);
  const double factor = pow(t,-1./3.);
  const Electronic e(g,tv);
  double vt = 0., cv = 0., ce = 0.;
  for (int i = 0; i < g.ns; ++i) {
    const auto& sp = g.species[i];
    const auto modes = Modes(g,i,tv,e);
    const double r = m.ru/sp.mass;
    cv += ws[i]*r*modes.ev;
    ce += ws[i]*r*modes.ee;
    if (!m.sigma[i]) continue;
    const double sigma = m.sigma[i]*(t > 20000. ? 6.25 : 2.5e9/(t*t));
    double inv = 0.;
    for (int j = g.electrons; j < g.ns; ++j) {
      const double a = m.atm*exp(sp.mwA[j]*(factor-sp.mwB[j])-18.421);
      const double park = m.park*sqrt(m.mu[i][j]*t)/sigma;
      inv += conc[j]/(a+park);
    }
    vt += v[i]*r*(Vibrational(m,i,t)-modes.ev)*pressure*inv/(total-ec);
  }
  return vt + cv + ce + impact + (g.electrons ? ElasticExchange(g,t,tv,v,total) : 0.);
}

// Differentiate the same FP64 source function used by the residual, including
// third bodies, energy carried by the reactions and electron exchange. Keep
// one implementation for all implicit solver block sizes. The caller owns
// the residual sign and the multiplication by control volume.
#ifdef __CUDACC__
static __device__ __noinline__
#else
inline
#endif
void SourceJacobian(const Gas& g, int dim, const double* v, const double* eve, bool frozen, double* jac,
                    double vtLimit = -1.) {
  const int ns = g.ns, en = ns + dim, nv = en + 2;
  const auto& m = *g.mutation;
  double state[maxSpecies+2], base[maxSpecies+1]{}, sample[2][maxSpecies+1], dTemp[maxSpecies+1];
  double mol = 0., cv = 0., kinetic = 0.;
  for (int i = 0; i < ns; ++i) {
    mol += v[i]/g.species[i].mass;
    // T follows the full heavy-particle sum. The legacy SU2 pressure
    // derivative uses a different Cv prefix for an ionized mixture.
    if (i >= g.electrons) cv += v[i]*g.species[i].cvTR;
  }
  for (int i = 0; i < dim; ++i) kinetic += 0.5*v[ns+2+i]*v[ns+2+i];
  for (int i = 0; i < ns+2; ++i) state[i] = v[i];
  bool haveBase = vtLimit >= 0.;
  if (haveBase) base[ns] = Sources(g, v, frozen, base);
  const int rows = haveBase && fabs(base[ns]) > vtLimit ? ns : ns+1;
  const int first = frozen ? ns : 0;
  if (first == rows) return;

  // First compute partial derivatives at fixed (rho_s, T, Tve).
  // Only second-order one-sided stencils need an unperturbed sample.
  for (int col = 0; col < ns+2; ++col) {
    const Difference step(v[col], col < ns ? mol*g.species[col].mass : v[col], col >= ns);
    if (step.usesBase() && !haveBase) {
      base[ns] = Sources(g, v, frozen, base);
      haveBase = true;
    }
    for (int k = 0; k < 2; ++k) {
      state[col] = step.point(k+1);
      sample[k][ns] = Sources(g, state, frozen, sample[k]);
    }
    state[col] = v[col];

    // RRHO tabulates the electronic moments separately. The interpolated
    // heat capacity is not the derivative of the interpolated energy used
    // by Invert(). Differentiate that energy with the same Tve stencil.
    double cvve = 0.;
    if (col == ns+1) {
      const double t1 = step.point(1), t2 = step.point(2);
      const Electronic e1(g, t1), e2(g, t2);
      for (int s = 0; s < ns; ++s) {
        const auto a = Modes(g, s, t1, e1), b = Modes(g, s, t2, e2);
        const double r = m.ru/g.species[s].mass;
        cvve += v[s]*step.slope(eve[s], r*(a.ev + a.ee), r*(b.ev + b.ee));
      }
    }
    for (int i = first; i < rows; ++i) {
      double* row = jac + (i == ns ? en+1 : i)*nv;
      const double slope = step.slope(base[i], sample[0][i], sample[1][i]);
      if (col < ns) {
        row[col] += slope;
      } else if (col == ns) {
        dTemp[i] = slope;
      } else {
        // ChemNonEqTTv subtracts rhoEve from total internal energy to
        // recover T. The electron translation belongs to the Tve pool.
        const double tr = dTemp[i]/cv, ve = cvve > 0. ? slope/cvve : 0.;
        for (int s = 0; s < ns; ++s) {
          const auto& sp = g.species[s];
          const double etr = m.shift[s]*m.ru/sp.mass + sp.cvTR*v[ns];
          row[s] += tr*(kinetic - etr) - ve*eve[s];
        }
        for (int k = 0; k < dim; ++k) row[ns+k] -= tr*v[ns+2+k];
        row[en] += tr;
        row[en+1] += ve - tr;
      }
    }
  }
}

// In-place LDL^T elimination for the symmetric positive definite, small
// Chapman-Enskog collision systems. Only x^T A^{-1} x is required, so the
// forward elimination and diagonal suffice. No explicit inverse is formed.
NEMO_MPP_FN double Quadratic(double a[][maxSpecies], const double* x, int n, int first) {
  double b[maxSpecies], sum = 0.;
  for (int i = first; i < n; ++i) b[i] = fmax(1.e-16,x[i]);
  for (int k = first; k < n; ++k) {
    const double inv = 1./a[k][k];
    sum += b[k]*b[k]*inv;
    for (int i = k+1; i < n; ++i) {
      const double l = a[i][k]*inv;
      b[i] -= l*b[k];
      for (int j = k+1; j <= i; ++j) a[i][j] -= l*a[j][k];
    }
  }
  return sum;
}

NEMO_MPP_FN double Chapman(const Gas& g, const HeavyCollisions& fit, const double* x, bool thermal) {
  const int n = g.ns;
  const double kb = g.mutation->kb;
  double a[maxSpecies][maxSpecies];
  for (int i = g.electrons; i < n; ++i) {
    const double mass = g.species[i].mass/g.avogadro;
    const double xi = fmax(x[i],1.e-16);
    a[i][i] = xi*xi/fit.Viscosity(i) * (thermal ? 4.*mass/(15.*kb) : 1.);
  }
  for (int j = g.electrons, k = n*(1+g.electrons)+1; j < n; ++j, ++k) {
    const double mj = g.species[j].mass/g.avogadro;
    for (int i = j+1; i < n; ++i, ++k) {
      const double mi = g.species[i].mass/g.avogadro;
      const double A = fit.Pair(i,j,k,1);
      const double q = fmax(x[i],1.e-16)*fmax(x[j],1.e-16)/fit.Pair(i,j,k);
      if (thermal) {
        const double B = fit.Pair(i,j,k,2), f = q/(25.*kb), u = mi/(mi+mj), v = mj/(mi+mj);
        a[i][j] = f*u*v*(16.*A + 12.*B - 55.);
        a[i][i] += f*(u*(30.*u+16.*v*A)+v*v*(25.-12.*B));
        a[j][j] += f*(v*(30.*v+16.*u*A)+u*u*(25.-12.*B));
      } else {
        const double f = q/(mi+mj);
        a[i][j] = f*(1.2*A-2.);
        a[i][i] += f*(1.2*mj/mi*A+2.);
        a[j][j] += f*(1.2*mi/mj*A+2.);
      }
    }
  }
  return Quadratic(a,x,n,g.electrons);
}

NEMO_MPP_FN double Mix(const Gas& g, const double* x, const double* values) {
  double total = 0.;
  for (int i = g.electrons; i < g.ns; ++i) {
    double denom = x[i];
    for (int j = g.electrons; j < g.ns; ++j) if (i != j) {
      const double ratio = g.species[i].mass/g.species[j].mass;
      const double f = 1. + sqrt(values[i]/values[j]/sqrt(ratio));
      denom += x[j]*f*f / sqrt(8.*(1.+ratio));
    }
    total += x[i]*values[i]/denom;
  }
  return total;
}

NEMO_MPP_FN Transport Properties(const Gas& g, const double* v) {
  const int n = g.ns;
  const auto& m = *g.mutation;
  const double t = v[n], tv = v[n+1];
  const Electronic e(g,tv);
  const double me = g.species[0].mass/g.avogadro;
  const HeavyCollisions fit(g,t,tv,g.electrons ? v[0]/me : 0.);
  Transport z{};
  double total = 0., x[maxSpecies], eta[maxSpecies], lambda[maxSpecies], internal[maxSpecies]{};
  for (int i = 0; i < n; ++i) {
    x[i] = v[i]/g.species[i].mass;
    total += x[i];
    if (i < g.electrons) continue;
    eta[i] = fit.Viscosity(i);
    lambda[i] = 3.75*m.ru*eta[i]/g.species[i].mass;
  }
  for (int i = 0; i < n; ++i) x[i] /= total;
  if (g.electrons) {
    const ElectronCollisions ei(g,tv,v[0]/me);
    const double speed = sqrt(2.*g.pi*m.kb*tv/me);
    // In the zero-electron limit there is no conductive electron flux.
    // The third-order collision matrix can be singular for pure CO2.
    if (x[0] > 0.) z.kve = ei.Conductivity(x,speed);
    for (int i = 1; i < n; ++i) {
      const double d = 3./16.*speed/ei.q(i,1);
      z.diff[i] = fmax(1.e-12,x[0])/d;
      z.diff[0] += fmax(1.e-12,x[i])/d;
    }
  }
  for (int i = g.electrons, k = n*(1+g.electrons); i < n; ++i) {
    for (int j = i; j < n; ++j, ++k) {
      const double d = fit.Pair(i,j,k);
      internal[i] += x[j]/d;
      if (i != j) {
        internal[j] += x[i]/d;
        z.diff[i] += fmax(1.e-12,x[j])/d;
        z.diff[j] += fmax(1.e-12,x[i])/d;
      }
    }
  }
  if (g.transport.method == TransportTable::Method::ChapmanEnskog) {
    z.mu = Chapman(g,fit,x,false);
    z.ktr = Chapman(g,fit,x,true);
  } else {
    z.mu = Mix(g,x,eta);
    z.ktr = Mix(g,x,lambda);
  }
  for (int i = 0; i < n; ++i) {
    double other = 0.;
    for (int j = 0; j < n; ++j) if (j != i) other += fmax(x[j],1.e-12);
    z.diff[i] = n == 1 ? 0. : other/z.diff[i]/(total*g.avogadro);
    if (i < g.electrons) continue;
    const auto modes = Modes(g,i,tv,e);
    z.ktr += m.kb*x[i]*m.rotation[i]/internal[i];
    z.kve += m.kb*x[i]*(modes.cv+modes.ce)/internal[i];
  }
  return z;
}

}  // namespace rrho
#undef NEMO_MPP_FN
}  // namespace su2gpu::nemo
