/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Pointwise AIR-5 diagnostics. Run on one visible device with a known PCI address.
 */
#include <cuda_runtime.h>
#include <cfloat>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <vector>
#include "../../Common/include/physics/NEMOKineticsIO.hpp"
#include "../../SU2_CFD/include/fluid/cuda/NEMOThermochemistry.cuh"

using su2gpu::nemo::Gas;
using su2::kinetics::Evaluate;

struct State {
  double v[7];  // N2, O2, NO, N, O, T, Tv
};
struct Result {
  su2::kinetics::Rate r[5];
  double w[5];
};

__global__ void Points(const Gas* gas, const State* states, Result* results, size_t n) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const auto* v = states[i].v;
  double mass[5], scratch[5];
  for (int s = 0; s < 5; ++s) mass[s] = gas->species[s].mass;
  Evaluate(gas->kinetics, mass, v, v[5], v[6], scratch, results[i].r);
  // Read the actual production source through the solver's device dispatch as well.
  su2gpu::nemo::ProductionRates(*gas, v, 0., results[i].w);
}

void Check(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void Save(const char* path, const std::vector<Result>& results) {
  std::ofstream out(path);
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out << "id,rx,tf,tb,kf,kb,lnKc,cm,qf,qb,net,w0,w1,w2,w3,w4\n" << std::setprecision(17);
  for (size_t i = 0; i < results.size(); ++i) {
    for (int j = 0; j < 5; ++j) {
      const auto& r = results[i].r[j];
      out << i << ',' << j << ',' << r.tf << ',' << r.tb << ',' << r.kf << ',' << r.kb
          << ',' << r.lnKc << ',' << r.cm << ',' << r.qf << ',' << r.qb << ',' << r.net;
      for (double w : results[i].w) out << ',' << w;
      out << '\n';
    }
  }
  out.close();
}

int main(int argc, char** argv) try {
  if (argc != 4 && argc != 6)
    throw std::runtime_error("usage: test_points air5.mech states.txt cpu.csv [gpu.csv PCI]");
  const double n = 14.0067, o = 15.9994;
  const double mass[] = {2*n, 2*o, n+o, n, o};
  Gas gas{};
  gas.kinetics = su2::kinetics::LoadMechanism(argv[1]);
  gas.ns = 5;
  for (int s = 0; s < 5; ++s) gas.species[s].mass = mass[s];
  std::vector<State> states;
  std::ifstream file(argv[2]);
  size_t id;
  while (file >> id) {
    State p{};
    file >> p.v[5] >> p.v[6];
    for (int s = 0; s < 5; ++s) file >> p.v[s];
    if (!file || id != states.size()) throw std::runtime_error("bad state record");
    states.push_back(p);
  }
  if (!file.eof() || states.empty()) throw std::runtime_error("missing or invalid states");
  std::vector<Result> data(states.size());
  for (size_t i = 0; i < states.size(); ++i) {
    const auto* v = states[i].v;
    Evaluate(gas.kinetics, mass, v, v[5], v[6], data[i].w, data[i].r);
  }
  Save(argv[3], data);
  if (argc == 4) return 0;

  int count;
  Check(cudaGetDeviceCount(&count));
  if (count != 1) throw std::runtime_error("select exactly one GPU by UUID");
  char bus[32];
  Check(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
  if (std::string(bus) != argv[5]) throw std::runtime_error("unexpected GPU PCI address");
  std::cout << "PCI=" << bus << " states=" << states.size() << " sizeof(table)=" << sizeof(gas.kinetics) << '\n';
  Gas* dg;
  State* ds;
  Result* dr;
  Check(cudaMalloc(&dg, sizeof(gas)));
  Check(cudaMalloc(&ds, states.size()*sizeof(State)));
  Check(cudaMalloc(&dr, data.size()*sizeof(Result)));
  Check(cudaMemcpy(dg, &gas, sizeof(gas), cudaMemcpyHostToDevice));
  Check(cudaMemcpy(ds, states.data(), states.size()*sizeof(State), cudaMemcpyHostToDevice));
  Check(cudaMemset(dr, 0, data.size()*sizeof(Result)));
  Points<<<(states.size()+127)/128, 128>>>(dg, ds, dr, states.size());
  Check(cudaGetLastError());
  Check(cudaMemcpy(data.data(), dr, data.size()*sizeof(Result), cudaMemcpyDeviceToHost));
  Check(cudaFree(dr));
  Check(cudaFree(ds));
  Check(cudaFree(dg));
  Save(argv[4], data);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
