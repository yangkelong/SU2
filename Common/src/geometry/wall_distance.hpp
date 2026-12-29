/*!
 * \file wall_distance.hpp
 * \brief Double precision wall-face geometry queries shared by SU2 and cuBQL.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

#include "wall_types.hpp"
#include "../../include/adt/triangle_distance.hpp"

#if defined(__CUDACC__)
#define SU2WALL_HOST_DEVICE __host__ __device__
#else
#define SU2WALL_HOST_DEVICE
#endif

namespace su2wall {
namespace detail {

constexpr double tolInsideElem = 1.e-10;
constexpr double paramLowerBound = -1.0 - tolInsideElem;
constexpr double paramUpperBound = 1.0 + tolInsideElem;

SU2WALL_HOST_DEVICE inline double Min(double a, double b) { return a < b ? a : b; }
SU2WALL_HOST_DEVICE inline double Max(double a, double b) { return a > b ? a : b; }
SU2WALL_HOST_DEVICE inline double Abs(double a) { return a < 0.0 ? -a : a; }

// For segment projections match the FP64 CPU ADT reduction: round the
// two in-plane products separately, then accumulate the third with FMA.
// A one-ulp change can select a different face at a shared edge or vertex.
SU2WALL_HOST_DEVICE inline double SegmentDot(const double* x, const double* y) {
#ifdef __CUDA_ARCH__
  const double xy = __dadd_rn(__dmul_rn(x[0], y[0]), __dmul_rn(x[1], y[1]));
  return __fma_rn(x[2], y[2], xy);
#else
  double dot = 0.0;
  for (unsigned short k = 0; k < 3; ++k) dot += x[k] * y[k];
  return dot;
#endif
}

SU2WALL_HOST_DEVICE inline double Dist2ToLine(const double* x0, const double* x1, const double* p) {
  double V0[3], V1[3];
  for (unsigned short k = 0; k < 3; ++k) {
    V0[k] = p[k] - 0.5 * (x1[k] + x0[k]);
    V1[k] = 0.5 * (x1[k] - x0[k]);
  }

  const double dotV0V1 = SegmentDot(V0, V1);
  const double dotV1V1 = SegmentDot(V1, V1);

  double r = dotV1V1 > 0.0 ? dotV0V1 / dotV1V1 : 0.0;
  r = Max(-1.0, Min(1.0, r));

  double ds[3];
  for (unsigned short k = 0; k < 3; ++k) ds[k] = V0[k] - r * V1[k];
  return SegmentDot(ds, ds);
}

SU2WALL_HOST_DEVICE inline double Dist2ToEdges(const Face& f, const double* p) {
  const int n = f.n;
  double d2 = Dist2ToLine(f.xyz[0], f.xyz[1], p);
  for (int i = 1; i < n; ++i) {
    const double edge2 = Dist2ToLine(f.xyz[i], f.xyz[(i + 1) % n], p);
    if (edge2 < d2) d2 = edge2;
  }
  return d2;
}

SU2WALL_HOST_DEVICE inline double QuinticValue(double a0, double a1, double a2, double a3, double a4, double a5,
                                               double s) {
  const double s2 = s * s;
  const double s3 = s2 * s;
  const double s4 = s3 * s;
  const double s5 = s4 * s;
  return a5 * s5 + a4 * s4 + a3 * s3 + a2 * s2 + a1 * s + a0;
}

SU2WALL_HOST_DEVICE inline bool Dist2ToQuadrilateral(const Face& f, const double* p, double& dist2Quad) {
  double r, s;
  constexpr unsigned short maxIt = 10;
  constexpr double tolIt = 1.e-10;

  double V0[3], V1[3], V2[3], V3[3];
  for (unsigned short k = 0; k < 3; ++k) {
    V0[k] = p[k] - 0.25 * (f.xyz[0][k] + f.xyz[1][k] + f.xyz[2][k] + f.xyz[3][k]);
    V1[k] = 0.25 * (f.xyz[1][k] + f.xyz[2][k] - f.xyz[0][k] - f.xyz[3][k]);
    V2[k] = 0.25 * (f.xyz[2][k] + f.xyz[3][k] - f.xyz[0][k] - f.xyz[1][k]);
    V3[k] = 0.25 * (f.xyz[0][k] + f.xyz[2][k] - f.xyz[1][k] - f.xyz[3][k]);
  }

  double V0V1 = 0.0, V0V2 = 0.0, V0V3 = 0.0, V1V1 = 0.0, V1V2 = 0.0, V1V3 = 0.0, V2V2 = 0.0,
         V2V3 = 0.0, V3V3 = 0.0;
  for (unsigned short k = 0; k < 3; ++k) {
    V0V1 += V0[k] * V1[k];
    V0V2 += V0[k] * V2[k];
    V0V3 += V0[k] * V3[k];
    V1V1 += V1[k] * V1[k];
    V1V2 += V1[k] * V2[k];
    V1V3 += V1[k] * V3[k];
    V2V2 += V2[k] * V2[k];
    V2V3 += V2[k] * V3[k];
    V3V3 += V3[k] * V3[k];
  }

  const double t1 = V0V1 * V0V1;
  const double t3 = V0V3 - V1V2;
  const double t6 = V1V1 * V1V1;
  const double t11 = V0V1 * V2V3 * 2.0;
  const double t14 = V0V3 * V0V3;
  const double t16 = V0V3 * V1V2 * 2.0;
  const double t17 = V1V2 * V1V2;
  const double t22 = V1V3 * V1V3;
  const double t34 = V3V3 * V0V2;
  const double t50 = V2V3 * V2V3;
  const double t55 = V3V3 * V3V3;

  double a0 = -V1V1 * t3 * V0V1 - t6 * V0V2 + V1V3 * t1;
  double a1 = t6 * V2V2 + V1V1 * (-4.0 * V0V2 * V1V3 + t11 - t14 + t16 - t17) + t1 * V3V3;
  double a2 = -4.0 * t22 * V0V2 + V1V3 * (4.0 * V1V1 * V2V2 + t11 - t14 + t16 - t17) +
              (V0V1 * V3V3 + 3.0 * V2V3 * V1V1) * V0V3 + V1V1 * (-3.0 * V1V2 * V2V3 - 2.0 * t34) -
              V0V1 * V1V2 * V3V3;
  double a3 = 4.0 * V2V2 * t22 + V1V3 * (4.0 * V2V3 * t3 - 4.0 * t34) + 2.0 * (V2V2 * V3V3 - t50) * V1V1;
  double a4 = -t55 * V0V2 + V3V3 * (4.0 * V2V2 * V1V3 + V2V3 * t3) - 3.0 * t50 * V1V3;
  double a5 = t55 * V2V2 - V3V3 * t50;

  double scaleFact = Max(Abs(a0), Abs(a1));
  scaleFact = Max(scaleFact, Abs(a2));
  scaleFact = Max(scaleFact, Abs(a3));
  scaleFact = Max(scaleFact, Abs(a4));
  scaleFact = Max(scaleFact, Abs(a5));
  scaleFact = 1.0 / scaleFact;

  a0 *= scaleFact;
  a1 *= scaleFact;
  a2 *= scaleFact;
  a3 *= scaleFact;
  a4 *= scaleFact;
  a5 *= scaleFact;

  const double b4 = 5.0 * a5;
  const double b3 = 4.0 * a4;
  const double b2 = 3.0 * a3;
  const double b1 = 2.0 * a2;
  const double b0 = a1;

  s = 0.0;
  unsigned short itCount;
  for (itCount = 0; itCount < maxIt; ++itCount) {
    const double sOld = s;
    const double s2 = s * s;
    const double s3 = s2 * s;
    const double s4 = s3 * s;
    const double f = QuinticValue(a0, a1, a2, a3, a4, a5, s);
    const double df = b4 * s4 + b3 * s3 + b2 * s2 + b1 * s + b0;

    double ds = f / df;
    s -= ds;
    s = Max(s, -1.5);
    s = Min(s, 1.5);
    ds = sOld - s;
    if (Abs(ds) <= tolIt) break;
  }

  if (itCount == maxIt) {
    s = paramLowerBound;
    double f = QuinticValue(a0, a1, a2, a3, a4, a5, s);

    const double ds = (paramUpperBound - paramLowerBound) * 0.1;
    for (itCount = 1; itCount <= 10; ++itCount) {
      const double fOld = f;
      s += ds;
      f = QuinticValue(a0, a1, a2, a3, a4, a5, s);
      if (f * fOld <= 0.0) break;
    }
    if (itCount > 10) return false;
    s -= 0.5 * ds;
  }

  if (s < paramLowerBound || s > paramUpperBound) return false;

  const double s2 = s * s;
  const double denominator = V1V1 + 2.0 * V1V3 * s + V3V3 * s2;
  r = (V0V1 + (V0V3 - V1V2) * s - V2V3 * s2) / denominator;
  if (r < paramLowerBound || r > paramUpperBound) return false;

  dist2Quad = 0.0;
  for (unsigned short k = 0; k < 3; ++k) {
    const double ds = V0[k] - r * V1[k] - s * V2[k] - r * s * V3[k];
    dist2Quad += ds * ds;
  }
  return true;
}

}  // namespace detail

// The host packs only TRIANGLE and QUADRILATERAL faces. As in CPU ADT,
// an exterior projection uses the minimum distance to the boundary edges.
SU2WALL_HOST_DEVICE inline double Distance2(const Face& f, const double* p) {
  double d2;
  if (f.n == 3) {
    double r, s;
    if (su2adt::ProjectTriangle(f.xyz[0], f.xyz[1], f.xyz[2], p, d2, r, s,
                                detail::paramLowerBound, detail::tolInsideElem))
      return d2;
  } else if (detail::Dist2ToQuadrilateral(f, p, d2)) {
    return d2;
  }
  return detail::Dist2ToEdges(f, p);
}

SU2WALL_HOST_DEVICE inline void Bounds(const Face& f, double* lo, double* hi) {
  if (lo == nullptr || hi == nullptr) return;
  const int n = f.n;
  for (unsigned short k = 0; k < 3; ++k) lo[k] = hi[k] = f.xyz[0][k];
  for (int i = 1; i < n; ++i) {
    for (unsigned short k = 0; k < 3; ++k) {
      lo[k] = detail::Min(lo[k], f.xyz[i][k]);
      hi[k] = detail::Max(hi[k], f.xyz[i][k]);
    }
  }
  for (unsigned short k = 0; k < 3; ++k) {
    const double lenScale = hi[k] - lo[k];
    const double tol = detail::Max(1.e-25, 1.e-6 * lenScale);
    lo[k] -= tol;
    hi[k] += tol;
  }
}

SU2WALL_HOST_DEVICE inline bool Prefer(double d2, double lower2, double upper2, int index, double best2,
                                       double bestLower2, double bestUpper2, int bestIndex) {
  if (bestIndex < 0 || d2 < best2) return true;
  if (d2 > best2) return false;
  if (lower2 < bestLower2) return false;
  if (lower2 > bestLower2) return true;
  if (upper2 < bestUpper2) return false;
  if (upper2 > bestUpper2) return true;
  return index > bestIndex;
}

}  // namespace su2wall

#undef SU2WALL_HOST_DEVICE
