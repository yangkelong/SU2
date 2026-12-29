/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

#include <memory>
#include <vector>

class CConfig;
class CGeometry;
class CSolver;

namespace su2gpu::nemo {
class Device;
struct Transport;
struct Load;
}

/** Resident NEMO Euler and Navier-Stokes stepping with native SU2 output. */
class CNEMOGPU {
  CSolver& flow;
  CGeometry& mesh;
  CConfig& config;
  std::unique_ptr<su2gpu::nemo::Device> device;
  std::vector<double> localDt, localCfl;
  std::vector<int> monitors;
  std::vector<su2gpu::nemo::Load> loads;
  std::vector<su2gpu::nemo::Transport> transport;
  unsigned short level;
  std::vector<std::unique_ptr<CNEMOGPU>> coarse;
  bool snapshotReady = false;
  double startupCfl = 0.;
  unsigned long previousTime = ~0ul;

 public:
  CNEMOGPU(CSolver& flow, CGeometry& mesh, CConfig& config, unsigned short level = 0);
  ~CNEMOGPU();
  void BuildHierarchy(CSolver*** solver, CGeometry** geometry);
  CNEMOGPU& Level(unsigned short i) { return i ? *coarse.at(i-1) : *this; }
  void BeginPhysicalStep();
  void Step(int rk = -1);
  void Restrict(unsigned short fine);
  double Correct(unsigned short fine);
  void Promote(unsigned short from);
  void SetStartupCFL(double value) { startupCfl = value; }
  void FinishCycle(unsigned short active, bool ramp);
  void Monitor();
  void PrepareOutput();
};
