/*!
 * \file cuda_vector_tests.cpp
 * \brief Tests of device vector lifetime and tiled GPU dot products.
 * \version 8.6.0 "Harrier"
 *
 * SU2 Project Website: https://su2code.github.io
 *
 * The SU2 Project is maintained by the SU2 Foundation
 * (http://su2foundation.org)
 *
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 *
 * SU2 is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * SU2 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with SU2. If not, see <http://www.gnu.org/licenses/>.
 */

#include "catch.hpp"
#include "../../../Common/include/linear_algebra/CSysVector.hpp"

TEST_CASE("Host-only vectors never allocate device storage", "[LinearAlgebra][CUDA]") {
  CSysVector<su2mixedfloat> x(13, 1);
  x *= su2mixedfloat(2);
  CHECK(x.GetDevicePointer() == nullptr);
  x.Initialize(19, 19, 1);
  CHECK(x.GetDevicePointer() == nullptr);
}

/*--- Hidden from the default suite so a CUDA build can be tested without
 * a visible GPU. Run explicitly with test_driver "[CUDA]". ---*/
TEST_CASE("CUDA vector storage is reused and released on resize", "[.][LinearAlgebra][CUDA]") {
  CSysVector<su2mixedfloat> x(13, 1);
  x.HtDTransfer();
  const auto* original = x.GetDevicePointer();
  REQUIRE(original != nullptr);
  x.Initialize(13, 13, 1, su2mixedfloat(2));
  x.HtDTransfer();
  CHECK(x.GetDevicePointer() == original);
  x.Initialize(19, 19, 1);
  CHECK(x.GetDevicePointer() == nullptr);
  VecExpr::SetUseDeviceExpressions(true);
  x = su2mixedfloat(3);
  VecExpr::SetUseDeviceExpressions(false);
  x.DtHTransfer();
  CHECK(x[18] == 3);
}

TEST_CASE("CUDA multiDot covers long bases and partial tiles", "[.][LinearAlgebra][CUDA]") {
  using Vector = CSysVector<su2mixedfloat>;
  std::vector<Vector> basis(260);
  for (size_t i = 0; i < basis.size(); ++i) {
    auto& v = basis[i];
    v.Initialize(521, 517, 1);
    // Integer inputs keep dot products exact in both single and double precision.
    for (size_t k = 0; k < v.GetLocSize(); ++k) v[k] = int((i + 3 * k) % 13) - 6;
    v.HtDTransfer();
  }

  auto check = [&](size_t n, size_t m) {
    CAPTURE(n, m);
    const auto expected = Vector::multiDot(basis, 3, n, basis, m);
    VecExpr::SetUseDeviceExpressions(true);
    const auto& actual = Vector::multiDot(basis, 3, n, basis, m);
    VecExpr::SetUseDeviceExpressions(false);
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < m; ++j) CHECK(actual(i, j) == expected(i, j));
  };
  check(1, 257);
  check(257, 1);
  check(35, 33);
  check(5, 7);
}
