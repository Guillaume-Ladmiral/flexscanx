#pragma once
#include "flexscanx_core/static_precompute.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace flexscanx_core {

inline long double coordinate_distance(const Precompute &pre, int c, int idx) {
  const long double dx = static_cast<long double>(pre.x[c]) - static_cast<long double>(pre.x[idx]);
  const long double dy = static_cast<long double>(pre.y[c]) - static_cast<long double>(pre.y[idx]);
  return std::hypot(dx, dy);
}

// Window families.  Every window, primary or
// secondary, belongs to one family per centre: the centre's K nearest areas within the
// radius (knn_idx, distance-sorted with the centre first).  Excluding the areas of
// clusters already detected never admits a farther area.  A secondary cluster is
// therefore always a window the primary could have chosen that avoids the detected
// areas, so the secondary families are nested in the primary's: the default "full"
// null gives a valid, conservative secondary p-value and, on identical replicates,
// the conditional null's maxima never exceed the full-region maxima.
//
// K_REFILL's precomputed extended list is not consulted here: without exclusions its
// first K entries equal knn_idx (both come from the same exact (distance, index)
// ordering), and an exclusion never admits a farther area, so it changes no result.

// Flexible universe of centre c: its K nearest areas within the radius, minus any
// excluded area.
inline void build_universe(const Precompute &pre, int c, const std::vector<char> *excluded,
                           std::vector<char> &in_universe) {
  const int N = pre.N;
  if ((int)in_universe.size() < N)
    in_universe.assign(N, 0);
  std::fill(in_universe.begin(), in_universe.end(), 0);

  const bool finite_radius = (pre.radius < std::numeric_limits<double>::infinity());
  for (int idx : pre.knn_idx[c]) {
    if (finite_radius && coordinate_distance(pre, c, idx) > static_cast<long double>(pre.radius))
      break; // the list is distance-sorted; no farther entry is within the radius
    if (excluded && (*excluded)[idx])
      continue;
    in_universe[idx] = 1;
  }
}

// Circular order of centre c: the distance-ordered prefix of its K nearest areas
// within the radius.  An excluded (detected) area ends the order: a window that
// skipped it would not be a circle, and every window containing it overlaps a
// detected cluster.  This is the same stop rule the RESTRICTED gate applies to a
// failing area, and the one the vendored rflexscan applies to detected areas.
inline void build_knn_order(const Precompute &pre, int c, const std::vector<char> *excluded,
                            std::vector<int> &order) {
  order.clear();
  order.reserve(pre.K);

  const bool finite_radius = (pre.radius < std::numeric_limits<double>::infinity());
  for (int idx : pre.knn_idx[c]) {
    if (finite_radius && coordinate_distance(pre, c, idx) > static_cast<long double>(pre.radius))
      break;
    if (excluded && (*excluded)[idx])
      break;
    order.push_back(idx);
  }
}

} // namespace flexscanx_core
