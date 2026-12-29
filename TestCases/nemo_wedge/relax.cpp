// SPDX-License-Identifier: LGPL-2.1-or-later
// Uniform incoming stream before the compression wave enters its domain of
// dependence. Integrate steady species and vibration fluxes in x, using
// SU2's stock AIR-5 sources, without SU2's spatial discretization.
#include "SU2_CFD/include/fluid/CSU2TCLib.hpp"
#include <array>
#include <iomanip>
#include <fstream>
using Q = std::array<double,6>;
constexpr double ru=8314.4598, pin=20000., tin=3000., vin=1800., uin=4401.568652679799;

int main(int argc, char **argv) {
  if (argc != 3) return 1;
  const int n=std::stoi(argv[1]);
  std::stringstream options;
  options << "SOLVER= NEMO_EULER\nFLUID_MODEL= SU2_NONEQ\nTIME_DISCRE_FLOW= EULER_EXPLICIT\n"
          << "GAS_MODEL= AIR-5\nGAS_COMPOSITION= (0.77,0.23,0,0,0)\nFROZEN_MIXTURE= NO\n";
  CConfig cfg(options,SU2_COMPONENT::SU2_CFD,false);
  CSU2TCLib gas(&cfg,2,false);
  Q q{.77,.23,0,0,0,0};
  const auto mass=gas.GetSpeciesMolarMass();
  const auto cv=gas.GetSpeciesCvTraRot();
  const double hf[5]={0.,0.,3.e6,3.36e7,1.54e7};  // AIR-5, CSU2TCLib.cpp
  const double rin=pin/(tin*ru*(.77/mass[0]+.23/mass[1]));
  const double G=rin*uin, K=uin+pin/G;
  std::vector<double> r(5);
  for(int s=0;s<5;++s)r[s]=q[s]*rin;
  gas.SetTDStateRhosTTv(r,tin,vin);
  const auto E=gas.ComputeMixtureEnergies();
  const double H=E[0]+.5*uin*uin+pin/rin;
  q[5]=E[1];
  std::ofstream out(argv[2]);
  out << std::setprecision(17) << "x,rho,p,T,Tve,u,Y_N2,Y_O2,Y_NO,Y_N,Y_O,eve\n";
  auto rhs=[&](Q z,double x) -> Q {
    double R=0,C=0,F=0;
    for(int s=0;s<5;++s){R+=ru*z[s]/mass[s];C+=z[s]*cv[s];F+=z[s]*hf[s];}
    const double b=1+C/R;
    const double u=(b*K+std::sqrt(b*b*K*K-4*(b-.5)*(H-F-z[5])))/(2*b-1);
    const double rho=G/u,p=G*(K-u),T=p/(rho*R);
    for(int s=0;s<5;++s) r[s]=rho*z[s];
    double L=1000.,U=6000.;
    for(int i=0;i<48;++i){
      const double mid=.5*(L+U);
      const auto& ee=gas.ComputeSpeciesEve(mid);
      double e=0;
      for(int s=0;s<5;++s)e+=ee[s]*z[s];
      if(e>z[5])U=mid;else L=mid;
    }
    const double tv=.5*(L+U);
    gas.SetTDStateRhosTTv(r,T,tv);
    const auto& eve=gas.ComputeSpeciesEve(tv);
    double v[15]={r[0],r[1],r[2],r[3],r[4],T,tv,u,0,p,rho,H};
    const auto& rates=gas.ComputeNetProductionRates(false,v,eve.data(),nullptr,nullptr,nullptr,nullptr);
    Q a{};
    for(int s=0;s<5;++s)a[s]=rates[s]/G;
    a[5]=gas.ComputeEveSourceTerm()/G;
    if(x>=0){
      out << x << ',' << rho << ',' << p << ',' << T << ',' << tv << ',' << u;
      for(double d:z)out << ',' << d;
      out << '\n';
    }
    return a;
  };
  const double dx=.06/n;
  auto add = [&](Q v,Q s,double h){ for(int i=0;i<6;++i)v[i]+=h*s[i];return v; };
  for(int i=0;i<=n;++i){
    auto a=rhs(q,i*dx);
    auto b=rhs(add(q,a,.5*dx),-1.);
    auto c=rhs(add(q,b,.5*dx),-1.);
    auto d=rhs(add(q,c,dx),-1.);
    for(int k=0;k<6;++k)q[k]+=dx*(a[k]+2*b[k]+2*c[k]+d[k])/6;
  }
}
