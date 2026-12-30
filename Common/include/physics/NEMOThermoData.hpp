/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Neutral AIR-5 thermal data in N2, O2, NO, N, O order.
 */
#pragma once

namespace su2::thermal {
struct Segment {
  double lo, hi, c[10];
};
struct Species {
  double mass, alantel, hRef;
  Segment fit[3];
};
struct Table {
  bool enabled = false;
  double ru = 0.;
  Species sp[5]{};
};
}  // namespace su2::thermal
