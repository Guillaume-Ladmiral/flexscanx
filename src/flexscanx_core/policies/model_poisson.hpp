#pragma once
#include "flexscanx_core/llr_poisson.hpp"
#include "flexscanx_core/middle_p_poisson.hpp"
#include "flexscanx_core/policies/tail.hpp"
#include <cmath>
#include <numeric>
#include <type_traits>
#include <vector>

namespace flexscanx_core {

struct PoissonTraits {
  using DenomT = double; // expected

  // Precompute the constant baseline term once per simulation; pass to llr_with_baseline<Tail>
  // to skip the nG*log(nG/mG) recomputation at every DFS node.
  static inline double compute_baseline(double nG, double mG) {
    return poisson_baseline(nG, mG);
  }

  // Standard 4-parameter llr (computes baseline internally — backward compatible).
  template <class Tail> static inline double llr(double nZ, double mZ, double nG, double mG);

  // Baseline-aware 5-parameter llr (hot path — skips baseline recomputation).
  template <class Tail>
  static inline double llr_with_baseline(double nZ, double mZ, double nG, double mG, double b);

  // Gating p-values (restricted)
  static inline double pv_upper(int ax, double mean) {
    return poisson_middle_p_upper(ax, mean);
  }
  static inline double pv_lower(int ax, double mean) {
    return poisson_middle_p_lower(ax, mean);
  }
};

// Standard llr<Tail> — keeps backward compatibility for any caller without a precomputed baseline.
template <>
inline double PoissonTraits::llr<struct HotTag>(double nZ, double mZ, double nG, double mG) {
  return llr_poisson_original_hot(nZ, mZ, nG, mG);
}
template <>
inline double PoissonTraits::llr<struct ColdTag>(double nZ, double mZ, double nG, double mG) {
  return llr_poisson_original_cold(nZ, mZ, nG, mG);
}

// llr_with_baseline<Tail> — hot path for scan cores that precompute the baseline.
template <>
inline double PoissonTraits::llr_with_baseline<struct HotTag>(double nZ, double mZ, double nG,
                                                              double mG, double b) {
  return llr_poisson_original_hot_b(nZ, mZ, nG, mG, b);
}
template <>
inline double PoissonTraits::llr_with_baseline<struct ColdTag>(double nZ, double mZ, double nG,
                                                               double mG, double b) {
  return llr_poisson_original_cold_b(nZ, mZ, nG, mG, b);
}

// An expansion stores the rounding residuals separately from larger terms.
// This lets a window cancel matching exposures without losing smaller areas.
class ExposureSum {
  std::vector<long double> parts;

public:
  void operator+=(long double x) {
    size_t used = 0;
    for (long double y : parts) {
      if (std::abs(x) < std::abs(y))
        std::swap(x, y);
      const long double hi = x + y;
      const long double lo = y - (hi - x); // error-free FastTwoSum, |x| >= |y|
      if (lo != 0)
        parts[used++] = lo;
      x = hi;
    }
    parts.resize(used);
    if (x != 0)
      parts.push_back(x);
  }

  explicit operator long double() const {
    return std::accumulate(parts.begin(), parts.end(), 0.0L);
  }

  void add_scaled(const ExposureSum &other, long double scale) {
    for (long double term : other.parts) {
      const long double product = scale * term;
      *this += std::fma(scale, term, -product);
      *this += product;
    }
  }
};

struct PoissonExposureTotal {
  ExposureSum exact;
  long double mass;
  bool uniform;

  explicit PoissonExposureTotal(const std::vector<double> &denom)
      : mass(0), uniform(!denom.empty() && std::all_of(denom.begin(), denom.end(), [&](double m) {
          return m == denom.front();
        })) {
    if (uniform) {
      mass = static_cast<long double>(denom.front()) * denom.size();
    } else {
      for (double m : denom)
        exact += m;
      mass = static_cast<long double>(exact);
    }
  }

  explicit operator long double() const {
    return mass;
  }
};

template <class Traits>
using ScanExposureTotal =
    std::conditional_t<std::is_same_v<Traits, PoissonTraits>, PoissonExposureTotal, double>;

template <class Traits>
inline ScanExposureTotal<Traits>
scan_exposure_total(const std::vector<typename Traits::DenomT> &denom) {
  if constexpr (std::is_same_v<Traits, PoissonTraits>)
    return PoissonExposureTotal(denom);
  else
    return std::accumulate(denom.begin(), denom.end(), 0.0);
}

template <class Traits, class Tail, class Iter>
inline double window_score(double nZ, long double mZ, double nG,
                           const ScanExposureTotal<Traits> &total, double baseline,
                           const std::vector<typename Traits::DenomT> &denom, Iter first,
                           Iter last) {
  if constexpr (std::is_same_v<Traits, PoissonTraits>) {
    const auto size = static_cast<size_t>(last - first);
    if (nG == 0 || size == denom.size())
      return 0.0;
    // With equal positive exposure per area, the common unit cancels exactly.
    if (total.uniform && total.mass > 0)
      return poisson_group_score<std::is_same_v<Tail, HotTag>>(nZ, size, nG, denom.size() - size);
    const long double mG = total.mass;
    const long double outside = mG - mZ;
    const long double left = nZ * outside;
    const long double right = (nG - nZ) * mZ;
    // Refine dominant windows and near-equal rates, where rounding total or
    // window exposure can change the direction. Reuse the total across windows.
    const long double tolerance = std::sqrt(std::numeric_limits<double>::epsilon());
    if (outside <= mG * tolerance || std::abs(left - right) <= tolerance * std::max(left, right)) {
      ExposureSum inside, complement = total.exact;
      for (; first != last; ++first) {
        inside += denom[*first];
        complement += -denom[*first];
      }
      ExposureSum difference;
      difference.add_scaled(complement, nZ);
      difference.add_scaled(inside, -(nG - nZ));
      return poisson_group_deviance<std::is_same_v<Tail, HotTag>>(
          nZ, static_cast<long double>(inside), nG, static_cast<long double>(complement),
          static_cast<long double>(difference));
    }
    return poisson_group_score<std::is_same_v<Tail, HotTag>>(nZ, mZ, nG, outside);
  } else {
    return Traits::template llr_with_baseline<Tail>(nZ, mZ, nG, total, baseline);
  }
}

} // namespace flexscanx_core
