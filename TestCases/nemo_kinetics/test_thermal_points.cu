/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Pointwise tests for the shared AIR-5 two-temperature functions.
 * Compile with nvcc -std=c++17 -O3 -arch=sm_120 test_thermal_points.cu -o thermal_points
 * or c++ -std=c++17 -O3 -x c++ test_thermal_points.cu -o thermal_points for CPU only.
 */
#include <cctype>
#include <cmath>
#include <fstream>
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

namespace {
struct Model {
  su2::kinetics::Mechanism mech;
  su2::thermal::Table db;
};
struct Point {
  double t, tv, seed, rho[5];
};
struct Result {
  double p, rhoE, rhoEve, rhoCvtr, rhoCvve, a;
  double w[5], h[5], eve[5];
  su2::thermal::Transfer source;
  double t, tv;
  bool recovered;
};

#if defined(__CUDACC__)
__host__ __device__
#endif
void EvaluatePoint(const Model& model, const Point& point, bool frozen, Result& out) {
  const auto& db = model.db;
  const double* rho = point.rho;
  double mass[5], density = 0., rhoR = 0.;
  out = {};
  for (int i = 0; i < 5; ++i) {
    const auto s = su2::thermal::Properties(db, i, point.t, point.tv);
    mass[i] = db.sp[i].mass;
    density += rho[i];
    rhoR += rho[i] * (db.ru / mass[i]);
    out.h[i] = s.h;
    out.eve[i] = s.eve;
    out.rhoE += rho[i] * s.h;
    out.rhoEve += rho[i] * s.eve;
    out.rhoCvtr += rho[i] * s.cvtr;
    out.rhoCvve += rho[i] * s.cvve;
  }
  out.p = rhoR * point.t;
  out.rhoE -= out.p;  // Internal energy density, no bulk kinetic energy.
  out.a = std::sqrt((1. + rhoR / out.rhoCvtr) * out.p / density);
  if (!frozen) su2::kinetics::Evaluate(model.mech, mass, rho, point.t, point.tv, out.w);
  out.source = su2::thermal::Sources(db, rho, point.t, point.tv, out.p, out.rhoCvve, out.rhoEve,
                                     frozen ? nullptr : out.w);
  out.tv = point.seed;
  out.recovered = su2::thermal::Invert(db, rho, out.rhoE, out.rhoEve, out.t, out.tv);
}

void Save(const char* path, const std::vector<Result>& results) {
  std::ofstream out(path);
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out << "id,frozen,recovered,t,tv,p,rhoE,rhoEve,rhoCvtr,rhoCvve,a,vt,chem,"
         "w0,w1,w2,w3,w4,h0,h1,h2,h3,h4,eve0,eve1,eve2,eve3,eve4\n"
      << std::setprecision(17);
  for (size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    out << i / 2 << ',' << i % 2 << ',' << r.recovered << ',' << r.t << ',' << r.tv << ',' << r.p << ','
        << r.rhoE << ',' << r.rhoEve << ',' << r.rhoCvtr << ',' << r.rhoCvve << ',' << r.a << ','
        << r.source.vt << ',' << r.source.chem;
    for (const auto* array : {r.w, r.h, r.eve})
      for (int s = 0; s < 5; ++s) out << ',' << array[s];
    out << '\n';
  }
  out.close();
}

#if defined(__CUDACC__)
__global__ void Points(const Model* model, const Point* input, Result* output, size_t n) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) EvaluatePoint(*model, input[i / 2], i % 2, output[i]);
}

void Check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void RunDevice(const Model& model, const std::vector<Point>& input, std::vector<Result>& output, const char* pci) {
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
  std::cout << "PCI=" << bus << " states=" << input.size() << " table_bytes=" << sizeof(model) << '\n';

  Model* dm;
  Point* dp;
  Result* dr;
  Check(cudaMalloc(&dm, sizeof(model)));
  Check(cudaMalloc(&dp, input.size() * sizeof(Point)));
  Check(cudaMalloc(&dr, output.size() * sizeof(Result)));
  Check(cudaMemcpy(dm, &model, sizeof(model), cudaMemcpyHostToDevice));
  Check(cudaMemcpy(dp, input.data(), input.size() * sizeof(Point), cudaMemcpyHostToDevice));
  Points<<<(output.size() + 127) / 128, 128>>>(dm, dp, dr, output.size());
  Check(cudaGetLastError());
  Check(cudaMemcpy(output.data(), dr, output.size() * sizeof(Result), cudaMemcpyDeviceToHost));
  Check(cudaFree(dr));
  Check(cudaFree(dp));
  Check(cudaFree(dm));
}
#endif
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 5 && argc != 7)
    throw std::runtime_error("usage: thermal_points air5.mech air5.thermo states.txt cpu.csv [gpu.csv PCI]");
  Model model{su2::kinetics::LoadMechanism(argv[1]), su2::thermal::LoadThermo(argv[2])};
  std::ifstream file(argv[3]);
  std::vector<Point> points;
  size_t id;
  while (file >> id) {
    Point point{};
    file >> point.t >> point.tv >> point.seed;
    for (double& d : point.rho) file >> d;
    if (!file || id != points.size()) throw std::runtime_error("Invalid state record");
    points.push_back(point);
  }
  if (!file.eof() || points.empty()) throw std::runtime_error("Missing or invalid states");
  std::vector<Result> data(2 * points.size());
  for (size_t i = 0; i < data.size(); ++i) EvaluatePoint(model, points[i / 2], i % 2, data[i]);
  Save(argv[4], data);
  if (argc == 5) return 0;
#if defined(__CUDACC__)
  RunDevice(model, points, data, argv[6]);
  Save(argv[5], data);
  return 0;
#else
  throw std::runtime_error("This executable was built without CUDA");
#endif
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
