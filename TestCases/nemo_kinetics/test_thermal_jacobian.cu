/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Finite differences of the neutral AIR-5 equations in conservative coordinates.
 * g++ -std=c++17 -O3 -x c++ test_thermal_jacobian.cu -o thermal_jac
 * nvcc -std=c++17 -O3 -arch=sm_120 test_thermal_jacobian.cu -o thermal_jac
 * ./thermal_jac air5.mech air5.thermo [PCI]  (CPU only unless PCI is supplied)
 */
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#include "../../Common/include/physics/NEMOKineticsIO.hpp"
#include "../../Common/include/physics/NEMOThermoIO.hpp"
#include "../../Common/include/physics/NEMOTransfer2T.hpp"
#include "../../Common/include/physics/NEMOThermoJac.hpp"
#include "../../Common/include/physics/NEMOTransferJac.hpp"

namespace {
constexpr int ns = 5, maxVar = ns + 3 + 2, extra = 4;
constexpr std::array<double, ns> mixed{.53, .19, .07, .13, .08};
using State = std::array<double, maxVar>;
using Values = std::array<double, maxVar + extra>;  // T, Tv, pressure, sound speed, all source rows

struct Model {
  su2::kinetics::Mechanism mech;
  su2::thermal::Table db;
};

struct Point {
  int dim;
  bool frozen;
  double limit;
  double v[maxVar + 6];
  int side = 0;  // At a kink, check only d/d(rhoE) from the selected side.
};

struct Matrix {
  double data[(maxVar + extra)*maxVar];
};

#if defined(__CUDACC__)
__host__ __device__
#endif
void Analytic(const Model& m, const Point& q, Matrix& out) {
  const int n = ns + q.dim + 2;
  double* j = out.data;
  for (int i = 0; i < (n + extra)*n; ++i) j[i] = 0.;
  su2::thermal::StateJacobian(m.db, q.dim, q.v, j, j+n, j+2*n, j+3*n);
  su2::thermal::SourceJacobian(m.db, m.mech, q.dim, q.v, q.frozen, j+extra*n, q.limit);
}

// Build both U and the complete SU2 primitive vector from the forward caloric model.
State Fill(const Model& m, Point& q) {
  const int n = ns + q.dim + 2;
  auto* v = q.v;
  State u{};
  std::fill_n(v+n, 6, 0.);
  for (int s = 0; s < ns; ++s) {
    const auto prop = su2::thermal::Properties(m.db, s, v[ns], v[ns+1]);
    u[s] = v[s];
    u[n-2] += v[s]*prop.h;
    u[n-1] += v[s]*prop.eve;
    v[n] += v[s]*m.db.ru*v[ns]/m.db.sp[s].mass;
    v[n+1] += v[s];
    v[n+4] += v[s]*prop.cvtr;
    v[n+5] += v[s]*prop.cvve;
  }
  u[n-2] -= v[n];
  for (int d = 0; d < q.dim; ++d) {
    u[ns+d] = v[n+1]*v[ns+2+d];
    u[n-2] += .5*u[ns+d]*v[ns+2+d];
  }
  v[n+2] = (u[n-2] + v[n])/v[n+1];
  v[n+3] = std::sqrt((1. + v[n]/(v[ns]*v[n+4]))*v[n]/v[n+1]);
  return u;
}

// Perturb only U. Recover T, Tv with the physical state as branch seed, then
// re-evaluate the nonlinear sources, including clipping, without either Jacobian.
Values Forward(const Model& m, Point q, const State& u) {
  const int n = ns + q.dim + 2;
  double mass[ns], rho = 0., internal = u[n-2];
  for (int s = 0; s < ns; ++s) {
    mass[s] = m.db.sp[s].mass;
    q.v[s] = u[s];
    rho += u[s];
  }
  for (int d = 0; d < q.dim; ++d) {
    q.v[ns+2+d] = u[ns+d]/rho;
    internal -= .5*u[ns+d]*q.v[ns+2+d];
  }
  // For kink tests the caller sets T exactly. Inverting a rounded energy
  // there could select the other branch.
  if (!q.side && !su2::thermal::Invert(m.db, u.data(), internal, u[n-1], q.v[ns], q.v[ns+1]))
    throw std::runtime_error("Cannot recover a finite-difference state");
  const auto recovered = Fill(m, q);
  Values result{q.v[ns], q.v[ns+1], q.v[n], q.v[n+3]};
  auto* w = result.data()+extra;
  if (!q.frozen) su2::kinetics::Evaluate(m.mech, mass, u.data(), result[0], result[1], w);
  const auto src = su2::thermal::Sources(m.db, u.data(), result[0], result[1], result[2],
                                         q.v[n+5], recovered[n-1], q.frozen ? nullptr : w);
  const double heat = src.vt + src.chem;
  w[n-1] = q.limit > 0. ? std::clamp(heat, -q.limit, q.limit) : heat;
  return result;
}

// Characteristic SI scales give each column a meaningful perturbation even
// for species absent from the base state. Compare J times this diagonal scale.
State Scales(const Point& q) {
  State scale{};
  const int n = ns + q.dim + 2;
  const double rho = q.v[n+1], sound = q.v[n+3];
  std::fill_n(scale.begin(), ns, rho);
  std::fill_n(scale.begin()+ns, q.dim, rho*sound);
  scale[n-2] = q.v[n+4]*q.v[ns];
  scale[n-1] = q.v[n+5]*q.v[ns+1];
  return scale;
}

Matrix Difference(const Model& m, Point q) {
  const int n = ns + q.dim + 2;
  const auto scale = Scales(q);
  const auto base = Fill(m, q);
  const auto f = Forward(m, q, base);
  Matrix result{};
  for (int j = 0; j < n; ++j) {
    if (q.side && j != n-2) continue;
    // Fourth-order forward differences at zero mass fractions, centred elsewhere.
    const bool forward = q.side || (j < ns && base[j] == 0.);
    const double h = (q.side ? q.side*3.e-4 : 3.e-5)*scale[j];
    auto at = [&](int step) {
      auto u = base;
      u[j] += step*h;
      auto p = q;
      // At fixed rho_s, momentum and rhoEve, rhoE is affine in T.
      if (q.side) p.v[ns] += step*h/q.v[n+4];
      return Forward(m, p, u);
    };
    const auto a = at(1), b = at(2), c = at(forward ? 3 : -1), d = at(forward ? 4 : -2);
    for (int k = 0; k < n+extra; ++k) {
      const double df = forward ? 48.*(a[k]-f[k]) - 36.*(b[k]-f[k]) + 16.*(c[k]-f[k]) - 3.*(d[k]-f[k])
                                : 8.*(a[k]-c[k]) - (b[k]-d[k]);
      result.data[k*n+j] = df/(12.*h);
    }
  }
  return result;
}

std::vector<Point> Cases(const Model& m) {
  struct Sample {
    double t, tv;
    std::array<double, ns> y = mixed;
    int side = 0;
  };
  const Sample samples[] = {
    {8000., 2000.}, {6400., 6400.}, {4200., 7100.},  // heating, equal modes, cooling
    {6960., 1200., {.77, .23, 0., 0., 0.}},          // frozen jump and three one-sided columns
    {9000., 4000., {0., .25, .35, .13, .27}},
    {12000., 8000., {.6, 0., .12, .14, .14}},
    {170., 730.}, {800., 650.}, {45000., 48000.}, {56000., 53000.},  // collision and rate limits
    {8600., 995.}, {7000., 6030.}, {5200., 350.},                    // blend and heat-capacity floor
    {200., 730., mixed, 1}, {m.mech.reactions[0].tminBack, 730., mixed, -1},
    {m.mech.reactions[0].tmaxBack, 54000., mixed, 1}
  };
  std::vector<Point> points;
  for (int dim : {2, 3}) {
    for (bool frozen : {false, true}) {
      for (const auto& s : samples) {
        Point q{dim, frozen, -1., {}};
        q.side = s.side;
        for (int i = 0; i < ns; ++i) q.v[i] = .02*s.y[i];
        q.v[ns] = s.t;
        q.v[ns+1] = s.tv;
        q.v[ns+2] = 2150.;
        q.v[ns+3] = -470.;
        if (dim == 3) q.v[ns+4] = 710.;
        const auto u = Fill(m, q);
        points.push_back(q);
        if (s.t == 8000. || s.t == 4200.) {
          // Exercise both inactive and saturated limits, apart from the kink.
          const double heat = std::abs(Forward(m, q, u)[extra+ns+dim+1]);
          if (!(heat > 0.)) throw std::runtime_error("Expected nonzero energy transfer");
          for (double ratio : {.2, 2.}) {
            q.limit = ratio*heat;
            points.push_back(q);
          }
        }
      }
    }
  }
  return points;
}

double Conservation(const Model& m, const Matrix& matrix, int n) {
  // Species rows must conserve mass and both elements for every direction dU.
  constexpr int count[2][ns] = {{2, 0, 1, 1, 0}, {0, 2, 1, 0, 1}};
  double peak = 0.;
  for (int j = 0; j < n; ++j) {
    for (int k = 0; k < 3; ++k) {
      double residual = 0., scale = 0.;
      for (int s = 0; s < ns; ++s) {
        const double weight = k == 0 ? 1. : count[k-1][s]/m.db.sp[s].mass;
        const double x = weight*matrix.data[(s+extra)*n+j];
        residual += x;
        scale += std::abs(x);
      }
      if (scale > 0.) peak = std::max(peak, std::abs(residual)/scale);
    }
  }
  return peak;
}

bool Compare(const char* label, const Model& m, const std::vector<Point>& points,
             const std::vector<Matrix>& actual, const std::vector<Matrix>& reference, double tol) {
  double peak[3]{}, balance = 0.;
  int failures = 0;
  for (size_t i = 0; i < points.size(); ++i) {
    const auto& q = points[i];
    const auto scale = Scales(q);
    const int n = ns + q.dim + 2;
    balance = std::max(balance, Conservation(m, actual[i], n));
    for (int k = 0; k < n+extra; ++k) {
      const auto* ref = reference[i].data+k*n;
      const auto* jac = actual[i].data+k*n;
      double norm = 0.;
      for (int j = 0; j < n; ++j)
        if (!q.side || j == n-2) norm = std::max(norm, std::abs(ref[j]*scale[j]));
      for (int j = 0; j < n; ++j) {
        if (q.side && j != n-2) continue;
        if (!std::isfinite(jac[j]) || !std::isfinite(ref[j])) throw std::runtime_error("Nonfinite derivative");
        // Enforce exact structural zeros (including frozen chemistry and clipped heat).
        const double error = norm == 0. ? double(jac[j] != 0.) : std::abs((jac[j]-ref[j])*scale[j])/norm;
        const int block = k < extra ? 0 : (k == n+extra-1 ? 2 : 1);
        peak[block] = std::max(peak[block], error);
        if (!(error <= tol) && failures++ < 10)
          std::cerr << label << " sample=" << i << " dim=" << q.dim << " frozen=" << q.frozen
                    << " T=" << q.v[ns] << " Tv=" << q.v[ns+1] << " row=" << k << " col=" << j
                    << " actual=" << jac[j] << " reference=" << ref[j] << " error=" << error << '\n';
      }
    }
  }
  const auto kinks = std::count_if(points.begin(), points.end(), [](const Point& q) { return q.side != 0; });
  std::cout << label << " full=" << points.size()-kinks << " one_sided_energy=" << kinks
            << " state=" << peak[0] << " species=" << peak[1]
            << " energy=" << peak[2] << " balance=" << balance << " failures=" << failures << '\n';
  return failures == 0 && balance <= 1.e-12;
}

#if defined(__CUDACC__)
__global__ void Jacobians(const Model* m, const Point* points, Matrix* out, size_t n) {
  const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i < n) Analytic(*m, points[i], out[i]);
}

void Check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

std::vector<Matrix> Device(const Model& m, const std::vector<Point>& points, const char* pci) {
  int count;
  Check(cudaGetDeviceCount(&count));
  if (count != 1) throw std::runtime_error("Select a single visible device by UUID");
  char bus[32];
  Check(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
  auto canonical = [](std::string name) {
    for (char& ch : name) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    return name;
  };
  if (canonical(bus) != canonical(pci)) throw std::runtime_error("Unexpected GPU PCI address");
  std::cout << "PCI=" << bus << '\n';
  Model* dm;
  Point* dp;
  Matrix* dr;
  std::vector<Matrix> output(points.size());
  Check(cudaMalloc(&dm, sizeof(m)));
  Check(cudaMalloc(&dp, points.size()*sizeof(Point)));
  Check(cudaMalloc(&dr, points.size()*sizeof(Matrix)));
  Check(cudaMemcpy(dm, &m, sizeof(m), cudaMemcpyHostToDevice));
  Check(cudaMemcpy(dp, points.data(), points.size()*sizeof(Point), cudaMemcpyHostToDevice));
  Jacobians<<<(points.size()+63)/64, 64>>>(dm, dp, dr, points.size());
  Check(cudaGetLastError());
  Check(cudaMemcpy(output.data(), dr, points.size()*sizeof(Matrix), cudaMemcpyDeviceToHost));
  Check(cudaFree(dr));
  Check(cudaFree(dp));
  Check(cudaFree(dm));
  return output;
}
#endif
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 3 && argc != 4) throw std::runtime_error("usage: thermal_jac air5.mech air5.thermo [PCI]");
  const Model m{su2::kinetics::LoadMechanism(argv[1]), su2::thermal::LoadThermo(argv[2])};
  const auto points = Cases(m);
  std::vector<Matrix> cpu(points.size()), fd(points.size());
  for (size_t i = 0; i < points.size(); ++i) {
    fd[i] = Difference(m, points[i]);
    Analytic(m, points[i], cpu[i]);
  }
  std::cout << std::scientific << std::setprecision(5);
  bool ok = Compare("CPU/FD", m, points, cpu, fd, 1.e-5);
  if (argc == 4) {
#if defined(__CUDACC__)
    const auto gpu = Device(m, points, argv[3]);
    ok &= Compare("GPU/FD", m, points, gpu, fd, 1.e-5);
    ok &= Compare("GPU/CPU", m, points, gpu, cpu, 1.e-10);
#else
    throw std::runtime_error("This executable was built without CUDA");
#endif
  }
  return ok ? 0 : 1;
} catch (const std::exception& ex) {
  std::cerr << ex.what() << '\n';
  return 1;
}
