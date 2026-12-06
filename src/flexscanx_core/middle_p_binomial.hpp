#pragma once
#include "middle_p_poisson.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace flexscanx_core {

namespace detail {

constexpr int kBetaMaxIterations = 100000;
constexpr long double kBetaEpsilon = 8.0L * std::numeric_limits<long double>::epsilon();
constexpr long double kBetaFpMin = std::numeric_limits<long double>::min() / kBetaEpsilon;

// Modified Lentz evaluation of the incomplete-beta continued fraction.  It
// avoids the O(n) loop required to sum individual binomial masses.
inline long double beta_continued_fraction(long double a, long double b, long double x) {
  const long double qab = a + b;
  const long double qap = a + 1.0L;
  const long double qam = a - 1.0L;
  long double c = 1.0L;
  long double d = 1.0L - qab * x / qap;
  if (std::fabs(d) < kBetaFpMin)
    d = kBetaFpMin;
  d = 1.0L / d;
  long double h = d;
  for (int m = 1; m <= kBetaMaxIterations; ++m) {
    const int m2 = 2 * m;
    long double aa = static_cast<long double>(m) * (b - static_cast<long double>(m)) * x /
                     ((qam + static_cast<long double>(m2)) * (a + static_cast<long double>(m2)));
    d = 1.0L + aa * d;
    if (std::fabs(d) < kBetaFpMin)
      d = kBetaFpMin;
    c = 1.0L + aa / c;
    if (std::fabs(c) < kBetaFpMin)
      c = kBetaFpMin;
    d = 1.0L / d;
    h *= d * c;

    aa = -(a + static_cast<long double>(m)) * (qab + static_cast<long double>(m)) * x /
         ((a + static_cast<long double>(m2)) * (qap + static_cast<long double>(m2)));
    d = 1.0L + aa * d;
    if (std::fabs(d) < kBetaFpMin)
      d = kBetaFpMin;
    c = 1.0L + aa / c;
    if (std::fabs(c) < kBetaFpMin)
      c = kBetaFpMin;
    d = 1.0L / d;
    const long double delta = d * c;
    h *= delta;
    if (std::fabs(delta - 1.0L) <= kBetaEpsilon)
      break;
  }
  return h;
}

// Log PMF with separate success and failure probabilities. Stirling remainders
// cancel analytically, and the deviance stays small near the mode.
inline long double binomial_log_mass(long double hits, long double misses, long double p,
                                     long double q) {
  const long double n = hits + misses;
  if (hits == 0)
    return n * (p < 0.5L ? std::log1p(-p) : std::log(q));
  if (misses == 0)
    return n * (q < 0.5L ? std::log1p(-q) : std::log(p));
  auto deviance = [](long double x, long double mean) {
    const long double delta = x - mean;
    const long double log_ratio =
        std::abs(delta) < mean / 2 ? std::log1p(delta / mean) : std::log(x / mean);
    return x * log_ratio - delta;
  };
  return stirlerr(n) - stirlerr(hits) - stirlerr(misses) - deviance(hits, n * p) -
         deviance(misses, n * q) - kLnSqrtTwoPi - 0.5L * std::log(hits * misses / n);
}

inline double regularized_beta_lower(long double a_ld, long double b_ld, long double x_ld,
                                     long double complement) {
  if (x_ld <= 0.0L)
    return 0.0;
  if (complement <= 0.0L)
    return 1.0;
  const long double front =
      a_ld * b_ld / (a_ld + b_ld) * std::exp(binomial_log_mass(a_ld, b_ld, x_ld, complement));
  long double result;
  if (x_ld < (a_ld + 1.0L) / (a_ld + b_ld + 2.0L)) {
    result = front * beta_continued_fraction(a_ld, b_ld, x_ld) / a_ld;
  } else {
    result = 1.0L - front * beta_continued_fraction(b_ld, a_ld, complement) / b_ld;
  }
  return static_cast<double>(std::min(1.0L, std::max(0.0L, result)));
}

// For a rare outcome, the continued fraction evaluated near 1 loses
// precision in its denominator. Sum masses away from the mode instead.
// With rare-outcome probability <= 0.001 and 32-bit n the standard
// deviation is at most 1466; central, broad distributions retain the CF.
inline double sparse_middle_p(int k, int n, long double p, bool upper) {
  if (p == 0.0L)
    return (k == 0) ? 0.5 : (upper ? 0.0 : 1.0);
  const long double q = 1.0L - p;
  long double mass = std::exp(binomial_log_mass(k, n - k, p, q));
  long double tail = 0.5L * mass;
  const bool sum_upper = k >= n * p;
  if (sum_upper) {
    for (int i = k; i < n; ++i) {
      mass *= (n - i) * p / ((i + 1.0L) * q);
      if (mass <= tail * std::numeric_limits<long double>::epsilon())
        break;
      tail += mass;
    }
  } else {
    for (int i = k; i > 0; --i) {
      mass *= i * q / ((n - i + 1.0L) * p);
      if (mass <= tail * std::numeric_limits<long double>::epsilon())
        break;
      tail += mass;
    }
  }
  return static_cast<double>(upper == sum_upper ? tail : 1.0L - tail);
}

} // namespace detail

inline double binom_pmf(int k, int n, double p) {
  if (k < 0 || k > n)
    return 0.0;
  if (n == 0)
    return (k == 0) ? 1.0 : 0.0;
  if (p <= 0.0)
    return (k == 0) ? 1.0 : 0.0;
  if (p >= 1.0)
    return (k == n) ? 1.0 : 0.0;
  return static_cast<double>(std::exp(detail::binomial_log_mass(k, n - k, p, 1.0L - p)));
}

// Upper-tail middle p (HOT): midp_upper(ax) = Pr{X > ax} + 0.5*Pr{X=ax}.
// For ax < 0, return 1.0 by convention so that all middle p-values lie in [0,1].
inline double binomial_middle_p_upper(int ax, int n, double p) {
  if (ax < 0)
    return 1.0; // by convention for middle p
  if (ax > n)
    return 0.0;
  if (p == 0.5 && ax == n - ax)
    return 0.5;
  if (p <= 0.001)
    return detail::sparse_middle_p(ax, n, p, true);
  if (1.0 - p <= 0.001)
    return detail::sparse_middle_p(n - ax, n, 1.0L - p, false);
  const double pmf = binom_pmf(ax, n, p);
  const double upper_strict =
      (ax < n) ? detail::regularized_beta_lower(static_cast<double>(ax) + 1.0,
                                                static_cast<double>(n - ax), p, 1.0L - p)
               : 0.0;
  double mid = upper_strict + 0.5 * pmf;
  if (mid > 0.5) {
    const double lower_strict =
        (ax > 0) ? detail::regularized_beta_lower(static_cast<double>(n - ax) + 1.0,
                                                  static_cast<double>(ax), 1.0L - p, p)
                 : 0.0;
    mid = 1.0 - (lower_strict + 0.5 * pmf);
  }
  if (mid < 0.0)
    mid = 0.0;
  if (mid > 1.0)
    mid = 1.0;
  return mid;
}

// Lower-tail middle p (COLD): F(ax) - 0.5*Pr{X=ax}.
// Identity: for all ax >= 0, midp_lower(ax) = 1 - midp_upper(ax).
// For ax < 0, return 0.0 by convention (gives midp_lower(0) = 0.5*Pr{X=0}).
inline double binomial_middle_p_lower(int ax, int n, double p) {
  if (ax < 0)
    return 0.0; // lower tail at x<0
  if (ax > n)
    return 1.0;
  if (p == 0.5 && ax == n - ax)
    return 0.5;
  if (p <= 0.001)
    return detail::sparse_middle_p(ax, n, p, false);
  if (1.0 - p <= 0.001)
    return detail::sparse_middle_p(n - ax, n, 1.0L - p, true);
  const double pmf = binom_pmf(ax, n, p);
  const double lower_strict =
      (ax > 0) ? detail::regularized_beta_lower(static_cast<double>(n - ax) + 1.0,
                                                static_cast<double>(ax), 1.0L - p, p)
               : 0.0;
  double low = lower_strict + 0.5 * pmf;
  if (low > 0.5) {
    const double upper_strict =
        (ax < n) ? detail::regularized_beta_lower(static_cast<double>(ax) + 1.0,
                                                  static_cast<double>(n - ax), p, 1.0L - p)
                 : 0.0;
    low = 1.0 - (upper_strict + 0.5 * pmf);
  }
  if (low < 0.0)
    low = 0.0;
  if (low > 1.0)
    low = 1.0;
  return low;
}

} // namespace flexscanx_core
