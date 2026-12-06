#pragma once
#include <algorithm>
#include <cmath>
#include <limits>

namespace flexscanx_core {

// One-time baseline: nG*log(nG/mG), guarded for degenerate inputs.
// Computed once per scan rather than inside every llr call.
inline double poisson_baseline(double nG, double mG) {
  return (nG > 0.0 && mG > 0.0)
             ? nG * static_cast<double>(std::log(static_cast<long double>(nG) / mG))
             : 0.0;
}

// Evaluate from the difference of cross-products, nZ*mOut - nOut*mZ.
template <bool IsHot>
inline double poisson_group_deviance(double nZ, long double mZ, double nG, long double mOut,
                                     long double difference) {
  const double nOut = nG - nZ;
  if (mZ <= 0 || mOut <= 0 || nG <= 0)
    return 0.0;
  if (IsHot ? difference <= 0 : difference >= 0)
    return 0.0;
  if (nOut == 0)
    return static_cast<double>(nZ * std::log1p(mOut / mZ));
  if (nZ == 0)
    return static_cast<double>(nOut * std::log1p(mZ / mOut));

  const long double t_in = difference / (nG * mZ);
  const long double t_out = -difference / (nG * mOut);
  if (std::max(std::abs(t_in), std::abs(t_out)) < 1e-4L) {
    // The linear terms cancel between groups. The expansion of
    // log1p(t) - t/(1+t) retains the quadratic signal near equal rates.
    auto deviance = [](double count, long double t) {
      return count * t * t * (0.5L + t * (-2.0L / 3 + t * (0.75L - 0.8L * t)));
    };
    return static_cast<double>(deviance(nZ, t_in) + deviance(nOut, t_out));
  }
  const long double total = mZ + mOut;
  auto contribution = [&](double count, long double exposure, long double t) {
    return count * (t < -0.5L ? std::log(count * total / (nG * exposure)) : std::log1p(t));
  };
  return static_cast<double>(contribution(nZ, mZ, t_in) + contribution(nOut, mOut, t_out));
}

template <bool IsHot>
inline double poisson_group_score(double nZ, long double mZ, double nG, long double mOut) {
  const double nOut = nG - nZ;
  // Products distinguish rates even when both quotients overflow. For nearly
  // equal products retain the residuals lost by their individual rounding.
  const long double left = nZ * mOut;
  const long double right = nOut * mZ;
  long double difference = left - right;
  if (nZ == nOut)
    difference = nZ * (mOut - mZ);
  else if (std::abs(difference) < 1e-8L * right)
    difference = std::fma(static_cast<long double>(nZ), mOut, -right) +
                 std::fma(-static_cast<long double>(nOut), mZ, right);
  return poisson_group_deviance<IsHot>(nZ, mZ, nG, mOut, difference);
}

template <bool IsHot>
inline double llr_poisson_original_impl(double nZ, double mZ, double nG, double mG,
                                        double /*baseline*/) {
  return poisson_group_score<IsHot>(nZ, mZ, nG, static_cast<long double>(mG) - mZ);
}

// Backward-compatible overload: computes baseline internally.
// Used by any caller that does not precompute the baseline.
template <bool IsHot>
inline double llr_poisson_original_impl(double nZ, double mZ, double nG, double mG) {
  return llr_poisson_original_impl<IsHot>(nZ, mZ, nG, mG, poisson_baseline(nG, mG));
}

// Named wrappers used by model policy dispatch.
inline double llr_poisson_original_hot(double nZ, double mZ, double nG, double mG) {
  return llr_poisson_original_impl<true>(nZ, mZ, nG, mG);
}
inline double llr_poisson_original_cold(double nZ, double mZ, double nG, double mG) {
  return llr_poisson_original_impl<false>(nZ, mZ, nG, mG);
}

// Baseline-aware named wrappers (hot path — avoids recomputing nG*log(nG/mG)).
inline double llr_poisson_original_hot_b(double nZ, double mZ, double nG, double mG, double b) {
  return llr_poisson_original_impl<true>(nZ, mZ, nG, mG, b);
}
inline double llr_poisson_original_cold_b(double nZ, double mZ, double nG, double mG, double b) {
  return llr_poisson_original_impl<false>(nZ, mZ, nG, mG, b);
}

} // namespace flexscanx_core
