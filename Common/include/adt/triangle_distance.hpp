/*!
 * \file triangle_distance.hpp
 * \brief Shared projection for CPU ADT and CUDA cuBQL triangle queries.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

#include <cmath>

namespace su2adt {

/** Return false for a projection outside the triangle or a degenerate
 *  triangle. Both backends then minimize over the three finite edges. */
template <typename T>
#ifdef __CUDACC__
__host__ __device__
#endif
inline bool ProjectTriangle(const T* a, const T* b, const T* c, const T* coor, T& dist2Tria, T& r, T& s,
                            const T paramLowerBound, const T tolInsideElem) {
#ifdef SU2_ADT_LEGACY_TRIANGLE
  /*--- Original Gram projection, retained for reference builds. ---*/
  constexpr unsigned short nDim = 3;  // boundary triangles only exist in 3D

  /*--- The triangle is parametrized by X = X0 + (r+1)*(X1-X0)/2 + (s+1)*(X2-X0)/2,
        r, s >= -1, r+s <= 0. As a consequence the minimum distance is found where
        the expression |V0 - r*V1 - s*V2| has a minimum, where the vectors V0, V1
        and V2 are defined as: V0 = coor - (X1+X2)/2, V1 = (X1-X0)/2, V2 = (X2-X0)/2.
        First construct the vectors V0, V1 and V2. ---*/
  T V0[3], V1[3], V2[3];
  for (unsigned short k = 0; k < nDim; ++k) {
    V0[k] = coor[k] - 0.5 * (b[k] + c[k]);
    V1[k] = 0.5 * (b[k] - a[k]);
    V2[k] = 0.5 * (c[k] - a[k]);
  }

  /*--- For the values of r and s where the minimum occurs the dot products V0.V1,
        V0.V2, V1.V1, V1.V2 and V2.V2 are needed. Compute these values. ---*/
  T dotV0V1 = 0.0, dotV0V2 = 0, dotV1V1 = 0.0, dotV1V2 = 0.0, dotV2V2 = 0.0;
  for (unsigned short k = 0; k < nDim; ++k) {
    dotV0V1 += V0[k] * V1[k];
    dotV0V2 += V0[k] * V2[k];
    dotV1V1 += V1[k] * V1[k];
    dotV1V2 += V1[k] * V2[k];
    dotV2V2 += V2[k] * V2[k];
  }

  /*--- Solve the linear system for r and s. ---*/
  const T det = dotV1V1 * dotV2V2 - dotV1V2 * dotV1V2;
  if (det == 0.0) return false;
  const T detInv = 1.0 / det;

  r = detInv * (dotV0V1 * dotV2V2 - dotV0V2 * dotV1V2);
  s = detInv * (dotV0V2 * dotV1V1 - dotV0V1 * dotV1V2);

  /*--- Check if the projection is inside the triangle. ---*/
  if ((r >= paramLowerBound) && (s >= paramLowerBound) && ((r + s) <= tolInsideElem)) {
    /*--- The projection of the coordinate is inside the triangle. Compute the
          minimum distance squared and return true. ---*/
    dist2Tria = 0.0;
    for (unsigned short k = 0; k < nDim; ++k) {
      const T ds = V0[k] - r * V1[k] - s * V2[k];
      dist2Tria += ds * ds;
    }

    return true;
  }

  /*--- The projection of the coordinate is outside the triangle.
        Return false. ---*/
  return false;
#else
  /*--- With u = B-A, v = C-A and w = P-A the projected coordinates
        are scalar triple products divided by |u x v|^2. This avoids
        cancellation in the Gram determinant of thin triangles. ---*/
  struct Vec {
    T x, y, z;
  };
  auto diff = [](const T* p, const T* q) -> Vec {
    return {p[0] - q[0], p[1] - q[1], p[2] - q[2]};
  };
  auto cross = [](const Vec& p, const Vec& q) -> Vec {
    return {p.y * q.z - p.z * q.y, p.z * q.x - p.x * q.z, p.x * q.y - p.y * q.x};
  };
  auto dot = [](const Vec& p, const Vec& q) -> T { return p.x * q.x + p.y * q.y + p.z * q.z; };
  auto project = [&](const Vec& u, const Vec& v, const Vec& bc, const Vec& w) {
    Vec n = cross(u, v);
    T nn = dot(n, n);
    const T product = dot(u, u) * dot(v, v);
    if (nn <= 1.e-12 * product) {
      if (!(product > 0.0)) return false;
      /*--- AB x AC = AB x BC. Form BC from the input points when AB
            and AC are nearly parallel to protect the short edge. ---*/
      n = cross(u, bc);
      nn = dot(n, n);
      /*--- At roundoff level even collinear edges may give a nonzero
            normal with FMA. Let the caller check the three segments. ---*/
      if (!(nn > 1.e-30 * product)) return false;
    }
    const T inv = 1.0 / nn;
    r = 2.0 * dot(cross(w, v), n) * inv - 1.0;
    s = 2.0 * dot(cross(u, w), n) * inv - 1.0;
    if (r >= paramLowerBound && s >= paramLowerBound && r + s <= tolInsideElem) {
      const T height = dot(w, n);
      dist2Tria = height * height * inv;
      return true;
    }
    return false;
  };

  /*--- A shared wall vertex is exactly on the face. Avoid a residual
        from rounding in the scalar triple product in this case. ---*/
  if (coor[0] == b[0] && coor[1] == b[1] && coor[2] == b[2]) {
    r = 1.0;
    s = -1.0;
    dist2Tria = 0.0;
    return true;
  }
  if (coor[0] == c[0] && coor[1] == c[1] && coor[2] == c[2]) {
    r = -1.0;
    s = 1.0;
    dist2Tria = 0.0;
    return true;
  }
  const Vec u = diff(b, a), v = diff(c, a), bc = diff(c, b), w = diff(coor, a);
  const T uu = dot(u, u), vv = dot(v, v);
  const T size2 = uu > vv ? uu : vv;
  if (size2 > 1.e-80 && size2 < 1.e80) return project(u, v, bc, w);

  /*--- The squared cross product scales with length to the fourth power.
        Rescale exceptional inputs before taking its reciprocal. ---*/
  if (!(size2 > 0.0)) return false;
  const T invSize = 1.0 / sqrt(size2);
  auto scaled = [&](const Vec& p) -> Vec { return {p.x * invSize, p.y * invSize, p.z * invSize}; };
  if (!project(scaled(u), scaled(v), scaled(bc), scaled(w))) return false;
  dist2Tria *= size2;
  return true;
#endif
}

}  // namespace su2adt
