/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

// One operator interface for the assembled, matrix-free and nested systems.
// The outer directions and the inner iteration use disjoint Krylov storage.
template <class Precondition, class Product>
void SolveFlexible(Halo& halo, KrylovSystem s, unsigned steps, unsigned window, double tolerance, bool verify,
                   Precondition prec, Product product) {
  auto each = [&](auto operation) { operation(s); };
  auto apply = [&](unsigned i, bool check) {
    auto* z = check ? s.increment : s.directions + s.size * i;
    if (!check) prec(s.basis + s.size * i, z);
    product(z, check ? s.basis : s.basis + s.size * (i + 1));
  };
  solveFGMRES(steps, window, tolerance, verify, each, apply,
               [&](unsigned count, auto field) { halo.Sum(field(s), count); });
}

// The residual criterion averages log10(RMS) over conserved equations.
// The finite-difference length uses all equations but divides by nodes,
// as in CNewtonIntegration::ComputeFinDiffStep.
__global__ void NewtonMeasures(size_t n, unsigned nv, const double* b, const double* state, double* sums) {
  double value = 0.;
  if (blockIdx.x < nv) {
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) {
      const double x = b[i*nv+blockIdx.x];
      value += x*x;
    }
  } else {
    for (size_t i = threadIdx.x; i < n*nv; i += blockDim.x) value += state[i]*state[i];
  }
  value = fgmres::blockSum(value);
  if (!threadIdx.x) sums[blockIdx.x] = value;
}

__global__ void NewtonPerturb(size_t size, const double* base, const double* x, double h,
                              const KrylovData* data, double* trial) {
  const auto i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i < size) {
    const double delta = data->squared > 0. ? h / sqrt(data->squared) : 0.;
    trial[i] = base[i] + delta*x[i];
  }
}

__global__ void NewtonDifference(size_t size, unsigned nv, const double* x, const double* ref, bool relaxed,
                                 const double* perturbed, double h, const double* dt, double physical,
                                 const double* volume, const KrylovData* data, double* result) {
  const auto i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i >= size) return;
  const size_t node = i / nv;
  const double delta = volume[node] / fmax(1.e-16, dt ? dt[node] : physical);
  const double inv = data->squared > 0. ? 1. / (h / sqrt(data->squared)) : 0.;
  const double value = relaxed ? perturbed[i] - ref[i] : perturbed[i] + ref[i];
  result[i] = inv * value + delta * x[i];
}

__global__ void NewtonTimePrec(size_t size, unsigned nv, const double* x, const double* volume,
                               const double* dt, double physical, double dual, const KrylovData* data, double* z) {
  const auto i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i < size && !data->done) {
    const size_t node = i / nv;
    z[i] = ((dt ? dt[node] : physical) + dual) / volume[node] * x[i];
  }
}

__global__ void NewtonReport(KrylovData* data, double toleranceFactor) {
  data->relative /= toleranceFactor;
}

struct Newton {
  unsigned remaining;
  bool startup, resetCfl = false;
  double first = -20., ramp;
  const unsigned innerWidth;
  Buffer<double> innerSpace, innerH, innerPartials, perturbed, relaxed, sums;
  Buffer<KrylovData> innerData;
  Buffer<BiCGData> bicg;
  Buffer<ShortData> smoother;

  Newton(const Options& opt, size_t size, unsigned nv, unsigned grid, bool fixed)
      : remaining(opt.newton.startup),
        startup(opt.newton.assembled && (remaining || opt.newton.startupDrop < 0.)),
        ramp(opt.newton.relaxation < 0. ? 1. : std::min(opt.newton.relaxation, 1.)),
        innerWidth(opt.newton.assembled ? std::max(startup ? opt.steps : 0u, opt.newton.innerSteps) : 0u),
        innerSpace(!innerWidth ? 0 : size*(opt.inner == Inner::BiCGSTAB ? 7u :
                                         opt.inner == Inner::Smoother ? 4u : 2*innerWidth+2)),
        innerH(opt.inner == Inner::None ? innerWidth*(innerWidth+1) : 0),
        innerPartials(fixed ? size_t(grid) * (opt.inner == Inner::None ? innerWidth : unsigned(innerWidth != 0)) : 0),
        perturbed(size), relaxed(opt.newton.relaxation < 1. ? size : 0), sums(nv+1),
        innerData(innerWidth != 0), bicg(opt.inner == Inner::BiCGSTAB), smoother(opt.inner == Inner::Smoother) {
    std::printf("[CUDA_NEMO] Newton-Krylov matrix_free=YES preconditioner=%s startup=%u inner=%u step=%.9g\n",
                opt.newton.assembled ? "ASSEMBLED" : "TIME", remaining, opt.newton.innerSteps, opt.newton.epsilon);
  }

  template <class Precondition, class Product, class Trial, class Outer>
  void Solve(Halo& halo, KrylovSystem s, Options opt, unsigned nv, const double* base, double* u,
             const double* volume, const double* dt, KrylovData*& active, Precondition rawPrec, Product product,
             Trial trial, Outer solveOuter) {
    constexpr unsigned t = fgmres::threads;
    const auto& cfg = opt.newton;
    const size_t size = s.size;
    NewtonMeasures<<<nv+1,t>>>(size/nv, nv, s.rhs, u, sums.data);
    halo.Sum(sums.data, nv+1);
    double metrics[maxVar+1];
    sums.Read(metrics);
    double residual = 0.;
    for (unsigned j = 0; j < nv; ++j)
      residual += std::log10(std::max(1.e-32, std::sqrt(metrics[j] / opt.global))) / nv;
    const double h = cfg.epsilon * std::max(1., std::sqrt(metrics[nv] / opt.global));
    double adjust = 1.;
    if (startup || (cfg.relaxFactor > 1 && cfg.fullDrop < 0.)) {
      first = std::max(first, residual);
      if (!startup) adjust += (cfg.relaxFactor-1)*std::max(0., 1.-(residual-first)/cfg.fullDrop);
    }

    // For startup the approximate system is the entire solve. Later its
    // (possibly inexact) solution is a right preconditioner for each Jv.
    auto assembled = [&](const double* b, double* z, unsigned count, double eps, bool outer) {
      if (!count || (count == 1 && opt.inner == Inner::Smoother && !outer)) return rawPrec(b,z);
      auto* storage = innerSpace.data;
      const bool bi = opt.inner == Inner::BiCGSTAB, smooth = opt.inner == Inner::Smoother;
      auto* v = storage + size;
      auto* p = v + size*(bi ? 4u : smooth ? 2u : innerWidth+1);
      if (!outer) InnerRhs<<<s.grid,t>>>(size, s.data, b, storage);
      active = outer ? s.data : innerData.data;
      KrylovSystem sub{size, v, p, z, innerH.data, outer ? b : storage, active, s.stream,
                       s.grid, innerWidth+1, innerPartials.data};
      if (bi) SolveBiCG(halo,sub,bicg.data,count,eps,rawPrec,product);
      else if (smooth) SolveShort(halo,sub,smoother.data,count,0.,opt.omega,false,rawPrec,product,!outer);
      else SolveFlexible(halo,sub,count,count,eps,outer,rawPrec,product);
      if (!outer) InnerStatus<<<1,1>>>(active,s.data);
      active = s.data;
    };

    resetCfl = false;
    if (startup) {
      assembled(s.rhs,s.increment,opt.steps,opt.tolerance,true);
      if (remaining) --remaining;
      if (!remaining && residual - first < cfg.startupDrop) {
        startup = false;
        resetCfl = true;
        first = residual;
        if (cfg.relaxation < 0.) ramp = 0.;
      }
      if (std::getenv("SU2_NEMO_LINEAR_REPORT"))
        std::printf("[CUDA_NEMO_NK] startup=YES remaining=%u end=%u\n", remaining, unsigned(resetCfl));
      return;
    }

    const bool damped = ramp < 1.;
    if (damped) trial(relaxed.data,ramp,false);
    auto prec = [&](const double* b, double* z) {
      if (cfg.assembled) return assembled(b,z,cfg.innerSteps,cfg.innerTol,false);
      const double dual = opt.dt * (opt.dualOrder == 1 ? 1. : opt.dualOrder == 2 ? 1.5 : 0.);
      NewtonTimePrec<<<s.grid,t>>>(size,nv,b,volume,dt,opt.dt,dual,s.data,z);
    };
    unsigned evaluations = 0;
    auto jv = [&](const double* x, double* y) {
      // A finite-difference residual also updates limiter memory and
      // boundary scratch. Never evaluate a stale column after convergence.
      bool done;
      Check(cudaMemcpy(&done, &s.data->done, sizeof(done), cudaMemcpyDeviceToHost), "Newton status");
      if (done) return;
      if (!s.partials) Check(cudaMemsetAsync(&s.data->squared,0,sizeof(double)), "Newton norm reset");
      fgmres::dots(s,1,x,x,&s.data->squared);
      halo.Sum(&s.data->squared,1);
      NewtonPerturb<<<s.grid,t>>>(size,base,x,h,s.data,u);
      trial(perturbed.data,ramp,x == s.increment);
      NewtonDifference<<<s.grid,t>>>(size,nv,x,damped ? relaxed.data : s.rhs,damped,perturbed.data,h,
                                     dt,opt.dt,volume,s.data,y);
      ++evaluations;
    };
    solveOuter(opt.tolerance*adjust,prec,jv);
    // A perturbation must never become the next physical state or affect
    // the positivity/under-relaxation test of the actual increment.
    Check(cudaMemcpyAsync(u,base,size*sizeof(double),cudaMemcpyDeviceToDevice), "restore Newton base");
    NewtonReport<<<1,1>>>(s.data,adjust);
    if (std::getenv("SU2_NEMO_LINEAR_REPORT"))
      std::printf("[CUDA_NEMO_NK] startup=NO products=%u h=%.17g muscl=%.8g tolerance_factor=%.8g\n",
                  evaluations,h,ramp,adjust);
    if (cfg.relaxation < 0.) {
      double estimate;
      Check(cudaMemcpy(&estimate,&s.data->relative,sizeof(double),cudaMemcpyDeviceToHost), "Newton relaxation");
      const double ref = std::max(opt.tolerance, opt.adaptive ? opt.adapt[4] : 0.);
      if (estimate > ref) ramp *= .9;
      else if (estimate < .9*ref) ramp = std::min(1.,std::max(ramp*1.05,.05));
    }
  }
};
