/*!
 * \file wall_timing.cuh
 * \brief Optional stream timestamps for device wall preprocessing.
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace su2wall {

// Record on the work stream. Report only after its existing completion point.
template <unsigned N>
class Timeline {
  cudaEvent_t events[N]{};
  const char* labels[N]{};
  unsigned count = 0;
  int device = -1;

  static void Check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
  }

 public:
  Timeline() {
    const auto* timing = std::getenv("SU2_CUDA_WALL_TIMING");
    if (timing && !std::strcmp(timing, "1")) Check(cudaGetDevice(&device));
  }
  Timeline(const Timeline&) = delete;
  Timeline& operator=(const Timeline&) = delete;
  ~Timeline() {
    for (auto event : events) if (event) cudaEventDestroy(event);
  }

  void Mark(cudaStream_t stream, const char* label) {
    if (device < 0) return;
    Check(cudaEventCreate(&events[count]));
    Check(cudaEventRecord(events[count], stream));
    labels[count++] = label;
  }

  void Report() const {
    for (unsigned i = 1; i < count; ++i) {
      float ms;
      Check(cudaEventElapsedTime(&ms, events[i - 1], events[i]));
      std::fprintf(stderr, "CUDA wall device=%d %s %.6f ms\n", device, labels[i], ms);
    }
  }
};
}  // namespace su2wall
