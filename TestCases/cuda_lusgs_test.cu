/*!
 * \file cuda_lusgs_test.cu
 * \brief Verify the actual CUDA triangular sweeps against a serial block solve.
 * Build from TestCases with nvcc -std=c++17 -O1 -arch=native cuda_lusgs_test.cu -o check_lusgs
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "../SU2_CFD/src/solvers/CEulerGPU.cu"
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace su2gpu {
struct Buffers {
  std::vector<void*> allocations;
  template <class T> T* copy(const std::vector<T>& a) {
    T* p = nullptr;
    gpuErrChk(cudaMallocManaged(&p, a.size()*sizeof(T)));
    allocations.push_back(p);
    std::copy(a.begin(), a.end(), p);
    return p;
  }
  ~Buffers() {
    for (void* p : allocations) gpuErrChk(cudaFree(p));
  }
};

// Each test graph has multiple colors, both orientations of a cut edge, one
// passive row, a no-slip row and a slip row with a non-axis-aligned normal.
template<int D, int K>
double verify(bool level, unsigned n, bool wide) {
  constexpr unsigned B=K*K;
  constexpr bool flow = K == D+2;
  Mesh m;
  if (wide) {
    // Fan out from row zero and join at the last row, in both sweep directions.
    for (unsigned i=1; i+1<n; ++i) {
      m.edges.push_back({0,i,{}});
      m.edges.push_back({n-1,i,{}});
    }
  } else for (unsigned i=0; i<n; ++i) {
    if (i+1<n) m.edges.push_back({i+1,i,{}});
    if (i+3<n) m.edges.push_back({i,i+3,{}});
    if (i%3==0 && i+2<n) m.edges.push_back({i,i+2,{}});
  }
  m.edges.push_back({n,2,{}});
  m.edges.push_back({5,n+1,{}});
  m.row.push_back(0);
  m.boundary.push_back(0);
  for (unsigned i=0; i<n; ++i) {
    int j=0;
    for (auto& e:m.edges) {
      ++j;
      if (e.left==i) m.incident.push_back(j);
      if (e.right==i) m.incident.push_back(-j);
    }
    // Force a higher column before a lower one, including a cut edge.
    if (i == 5) std::reverse(m.incident.begin() + m.row.back(), m.incident.end());
    m.row.push_back(m.incident.size());
    Face f{};
    f.passive=i==2;
    f.noSlip=i==3;
    f.wall=i==4;
    f.unit[0]=0.6;
    f.unit[1]=0.8;
    m.faces.push_back(f);
    m.boundary.push_back(m.faces.size());
  }
  Buffers buf;
  View<D> v{};
  v.edges=buf.copy(m.edges);
  v.incident=buf.copy(m.incident);
  v.row=buf.copy(m.row);
  v.boundary=buf.copy(m.boundary);
  v.faces=buf.copy(m.faces);
  v.krylov=buf.copy(std::vector<KrylovData>(1));
  std::vector<double> rhs(n*K), left(m.incident.size()*B), right(m.edges.size()*B), inv(n*B);
  for (size_t i=0; i<rhs.size(); ++i) rhs[i]=std::sin(i+.43);
  for (size_t i=0; i<left.size(); ++i) left[i]=.06*std::cos(.21*i);
  for (size_t i=0; i<right.size(); ++i) right[i]=.08*std::sin(.17*i);
  // D is block lower bidiagonal. Generate its inverse via column solves,
  // while the reference below solves directly with D.
  for (unsigned i=0; i<n; ++i) {
    for (int c=0;c<K;++c) for (int r=0;r<K;++r)
      inv[i*B+r*K+c]=((r==c?1.:0.)-(r?.2*inv[i*B+(r-1)*K+c]:0.))/(2.+.01*i+.1*r);
  }
  v.left=buf.copy(left); v.right=buf.copy(right); v.inverse=buf.copy(inv);
  auto* x=buf.copy(rhs);
  auto* z=buf.copy(std::vector<double>((n+2)*K,1.e6));
  flow_rows::Index cached{};
  if constexpr (K == 5) {
    const size_t entries = m.row[n];
    auto* column = buf.copy(std::vector<unsigned>(entries + n));
    auto* split = column + entries;
    flow_rows::buildIndex<<<blocks(n), threads>>>(v, n, column, split);
    gpuErrChk(cudaDeviceSynchronize());
    if (split[5] != ~0u || split[0] != 0 || split[n-1] != entries)
      throw std::runtime_error("Incorrect flow triangle boundaries");
    cached = {column, split};
    // A nontrivial diagonal and halo values distinguish a projected sum from
    // a projection of the complete product. Exercise irregular row lists too.
    v.diagonal=v.inverse;
    auto ext=rhs;
    for (unsigned i=0;i<2*K;++i) ext.push_back(.12*i-.35);
    auto* input=buf.copy(ext);
    auto* expected=buf.copy(std::vector<double>(n*K));
    auto* actual=buf.copy(std::vector<double>(n*K));
    std::vector<unsigned> subset;
    for (unsigned i=n;i-->0;) if (i%4!=0 || i==4) subset.push_back(i);
    auto* indices=buf.copy(subset);
    for (bool subsetOnly:{true,false}) {
      const unsigned count=subsetOnly?subset.size():n;
      auto* rows=subsetOnly?indices:nullptr;
      applyMatrix<<<blocks(count), threads>>>(count,v,input,expected,rows);
      gpuErrChk(cudaDeviceSynchronize());
      for (const auto index : {flow_rows::Index{}, cached}) {
        std::fill(actual,actual+n*K,0.);
        multiplyFlow(count,v,input,actual,nullptr,rows,index);
        gpuErrChk(cudaDeviceSynchronize());
        for (unsigned a=0;a<n*K;++a)
          if (!std::isfinite(actual[a]) || actual[a]!=expected[a]) throw std::runtime_error("Flow SpMV mismatch");
      }
    }
    // A captured Krylov column may be submitted after an earlier one converged.
    v.krylov->done=true;
    std::fill(actual,actual+n*K,-17.);
    multiplyFlow(n,v,input,actual,nullptr,nullptr,cached);
    gpuErrChk(cudaDeviceSynchronize());
    if (!std::all_of(actual,actual+n*K,[](double a){return a==-17.;}))
      throw std::runtime_error("Completed flow solve modified the output");
    v.krylov->done=false;
  }
  std::vector<unsigned> order(n), rank(n);
  std::iota(order.begin(),order.end(),0u);
  if (level) {
    LuSgsLevelPattern p(m,n);
    if (wide) {
      const std::vector<unsigned> expected{0, 1, n-1, n};
      if (n-2 <= threads || p.forwardOffsets != expected || p.backwardOffsets != expected)
        throw std::runtime_error("Expected a multi-block middle dependency level in both sweeps");
    }
    LuSgsLevelView f{buf.copy(p.forward),buf.copy(p.backward),n};
    for (size_t i=1;i<p.forwardOffsets.size();++i)
      solveLUSGS<K,true><<<blocks(p.forwardOffsets[i]-p.forwardOffsets[i-1]),threads>>>(
          v,f,p.forwardOffsets[i-1],p.forwardOffsets[i],x,z);
    for (size_t i=1;i<p.backwardOffsets.size();++i)
      solveLUSGS<K,false><<<blocks(p.backwardOffsets[i]-p.backwardOffsets[i-1]),threads>>>(
          v,f,p.backwardOffsets[i-1],p.backwardOffsets[i],x,z);
    if constexpr (K==5) {
      gpuErrChk(cudaDeviceSynchronize());
      std::vector<double> expected(z,z+n*K);
      using namespace flow_rows;
      for (const auto index : {Index{}, cached}) {
        std::fill(z,z+n*K,-17.);
        for (size_t i=1;i<p.forwardOffsets.size();++i)
          launch<Operation::Forward>(v,index,f.forward,p.forwardOffsets[i-1],p.forwardOffsets[i],n,x,z,nullptr);
        for (size_t i=1;i<p.backwardOffsets.size();++i)
          launch<Operation::Backward>(v,index,f.backward,p.backwardOffsets[i-1],p.backwardOffsets[i],n,x,z,nullptr);
        gpuErrChk(cudaDeviceSynchronize());
        if (!std::equal(expected.begin(),expected.end(),z)) throw std::runtime_error("Flow LU-SGS mismatch");
      }
    }
  } else {
    IluPattern p(m,n);
    order=p.order;
    LuSgsColorView f{buf.copy(p.order),buf.copy(p.row),buf.copy(p.split),buf.copy(p.entry)};
    for (size_t i=1;i<p.offsets.size();++i)
      solveLUSGS<K,true><<<blocks(p.offsets[i]-p.offsets[i-1]),threads>>>(v,f,p.offsets[i-1],p.offsets[i],x,z);
    for (size_t i=p.offsets.size()-1;i>0;--i)
      solveLUSGS<K,false><<<blocks(p.offsets[i]-p.offsets[i-1]),threads>>>(v,f,p.offsets[i-1],p.offsets[i],x,z);
  }
  gpuErrChk(cudaDeviceSynchronize());
  for (unsigned i=0;i<n;++i) rank[order[i]]=i;
  std::vector<double> ref=rhs;
  for (bool forward:{true,false}) {
    for (unsigned t=0;t<n;++t) {
      const unsigned i=order[forward?t:n-1-t];
      double b[K]{};
      for (int r=0;r<K;++r) {
        b[r]=forward ? rhs[i*K+r] : (2.+.01*i+.1*r)*ref[i*K+r]+(r?.2*ref[i*K+r-1]:0.);
      }
      for (unsigned a=m.row[i];a<m.row[i+1];++a) {
        const int e=m.incident[a];
        const auto& edge=m.edges[std::abs(e)-1];
        unsigned j=e>0?edge.right:edge.left;
        if (j>=n || (rank[j]<rank[i])!=forward || i==2) continue;
        double part[K]{};
        for (int r=0;r<K;++r) for (int c=0;c<K;++c) {
          const size_t at=(std::abs(e)-1)*B+r*K+c;
          const double block=flow?(e>0?right[at]:-left[at]):left[a*B+r*K+c];
          part[r]+=block*ref[j*K+c];
        }
        if constexpr (flow) {
          if (i==3) std::fill(part+1,part+D+1,0.);
          if (i==4) {
            double normal=.6*part[1]+.8*part[2];
            part[1]-=.6*normal; part[2]-=.8*normal;
          }
        }
        for (int r=0;r<K;++r) b[r]-=part[r];
      }
      for (int r=0;r<K;++r) ref[i*K+r]=(b[r]-(r?.2*ref[i*K+r-1]:0.))/(2.+.01*i+.1*r);
    }
  }
  double worst=0;
  for (unsigned i=0;i<n*K;++i) {
    if (!std::isfinite(z[i])) throw std::runtime_error("Nonfinite LU-SGS output");
    worst=std::max(worst,std::abs(z[i]-ref[i]));
  }
  if (worst>1.e-13) throw std::runtime_error("LU-SGS mismatch");
  return worst;
}

/// A tiny nonzero RHS exits immediately. The diagnostic ratio is one, but CFL must see the tiny estimate.
void verifyCfl() {
  Buffers buf;
  Options o{};
  o.points = o.steps = o.scalars = 1;
  o.epsilon = 1.e-16;
  o.tolerance = 1.e-3;
  View<2> v{};
  v.krylov = buf.copy(std::vector<KrylovData>(1));
  v.report = buf.copy(std::vector<Report>(1));
  v.stats = buf.copy(std::vector<ScalarReport>(1));
  v.scalarRes = buf.copy(std::vector<double>(1));
  auto* partial = buf.copy(std::vector<Partial>(1));
  auto* history = buf.copy(std::vector<CflHistory>(1));
  for (bool check : {false, true}) {
    o.checkLinearResidual = check;
    *v.krylov = {};
    v.krylov->squared = 1.e-36;
    fgmres::initialize<<<1, 1>>>(o.tolerance, true, v.krylov);
    if (check) fgmres::finishCheck<<<1, 1>>>(v.krylov);
    finishReport<2><<<1, statistics::threads>>>(o, partial, 1, v.krylov, v.report);
    scalarStats<<<1, threads>>>(o, v);
    decideCfl<2><<<1, 1>>>(o, v.report, v.stats, history);
    gpuErrChk(cudaDeviceSynchronize());
    const auto& d = history->decision;
    const double expected = check ? 1.0 : v.krylov->norm0;
    if (v.report->failed || d.reset || d.reduce || !d.increase ||
        v.report->linearResidual != expected || v.stats->linearResidual != expected)
      throw std::runtime_error("True residual changed adaptive CFL or reported an incorrect residual");
  }
  std::cout << "Adaptive CFL unchanged by true residual reporting" << std::endl;
}
} // namespace su2gpu

int main() {
  using su2gpu::verify;
  su2gpu::verifyCfl();
  for (bool level : {false, true}) {
    for (unsigned graph : {0u, 1u, 2u}) {
      const bool wide = graph == 2;
      const unsigned n = graph == 0 ? 17 : 389;
      const double worst = std::max({verify<2,4>(level,n,wide), verify<3,5>(level,n,wide), verify<2,1>(level,n,wide),
                                     verify<3,1>(level,n,wide), verify<2,2>(level,n,wide), verify<3,2>(level,n,wide)});
      std::cout << (level ? "LEVEL" : "MULTICOLOR") << (wide ? " wide" : " chain") << " rows=" << n
                << " 6 systems, max error " << worst << std::endl;
    }
  }
}
