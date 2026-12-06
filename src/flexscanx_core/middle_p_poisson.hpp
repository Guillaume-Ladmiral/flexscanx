#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace flexscanx_core {

namespace detail {

constexpr int kGammaItMax = 100000;
constexpr double kGammaEps = 3e-14;
constexpr double kGammaFpMin = std::numeric_limits<double>::min() / kGammaEps;
constexpr double kLnSqrtTwoPi = 0.918938533204672741780329736405617640;

// Stirling-series remainder: lgamma(n + 1) - [(n + 0.5) log n - n + log sqrt(2 pi)]
// (Loader 2000, as in R's stirlerr).  Above 15 the series is accurate to double
// precision; below, the definition itself has no damaging cancellation.
inline double stirlerr(double n) {
  constexpr double S0 = 1.0 / 12.0;
  constexpr double S1 = 1.0 / 360.0;
  constexpr double S2 = 1.0 / 1260.0;
  constexpr double S3 = 1.0 / 1680.0;
  constexpr double S4 = 1.0 / 1188.0;
  if (n <= 15.0)
    return std::lgamma(n + 1.0) - (n + 0.5) * std::log(n) + n - kLnSqrtTwoPi;
  const double nn = n * n;
  if (n > 500.0)
    return (S0 - S1 / nn) / n;
  if (n > 80.0)
    return (S0 - (S1 - S2 / nn) / nn) / n;
  if (n > 35.0)
    return (S0 - (S1 - (S2 - S3 / nn) / nn) / nn) / n;
  return (S0 - (S1 - (S2 - (S3 - S4 / nn) / nn) / nn) / nn) / n;
}

// Deviance term x log(x / np) + np - x without cancellation (Loader 2000, R's bd0).
inline double bd0(double x, double np) {
  if (std::fabs(x - np) < 0.1 * (x + np)) {
    double v = (x - np) / (x + np);
    double s = (x - np) * v;
    double ej = 2.0 * x * v;
    v *= v;
    for (int j = 1; j < 1000; ++j) {
      ej *= v;
      const double s1 = s + ej / (2.0 * j + 1.0);
      if (s1 == s)
        return s1;
      s = s1;
    }
  }
  return x * std::log(x / np) + np - x;
}

// x^a exp(-x) / Gamma(a).  The direct form exp(a log x - x - lgamma a) cancels terms
// of size ~a log x: at a ~ 5e7 it lost ~1e-7 relative accuracy, which put mid-p
// errors of up to 4e-8 into the RESTRICTED gate.  The deviance form
// exp(-bd0(a, x) - stirlerr(a)) * sqrt(a / (2 pi)) has no such cancellation.
inline double gamma_prefactor(double a, double x) {
  return std::exp(-bd0(a, x) - stirlerr(a)) * std::sqrt(a) * std::exp(-kLnSqrtTwoPi);
}

// Iterations the series and continued fraction may need: both converge in
// O(sqrt(a)) steps near x ~ a, which exceeds a fixed cap for a ~ 2e9.
inline int gamma_iteration_limit(double a, double x) {
  const double scale = std::sqrt(std::max(a, x));
  return std::max(kGammaItMax, static_cast<int>(std::ceil(20.0 * scale)));
}

[[noreturn]] inline void gamma_did_not_converge(const char *what, double a, double x) {
  throw std::domain_error(std::string(what) + " for the Poisson middle p did not converge (a=" +
                          std::to_string(a) + ", x=" + std::to_string(x) + ")");
}

inline double regularized_gamma_p_series(double a, double x) {
  double sum = 1.0 / a;
  double del = sum;
  double ap = a;
  const int limit = gamma_iteration_limit(a, x);
  bool converged = false;
  for (int n = 1; n <= limit; ++n) {
    ap += 1.0;
    del *= x / ap;
    sum += del;
    // Stop when the remaining tail, bounded by the geometric series
    // del * r / (1 - r) with r = x / (ap + 1) < 1, is negligible.  Testing del
    // alone truncated ~4e3 terms' worth of tail at a ~ 2e9.
    const double r = x / (ap + 1.0);
    if (r < 1.0 && std::fabs(del) * r / (1.0 - r) <= std::fabs(sum) * kGammaEps) {
      converged = true;
      break;
    }
  }
  if (!converged)
    gamma_did_not_converge("incomplete-gamma series", a, x);
  return sum * gamma_prefactor(a, x);
}

inline double regularized_gamma_q_cf(double a, double x) {
  double b = x + 1.0 - a;
  double c = 1.0 / kGammaFpMin;
  if (std::fabs(b) < kGammaFpMin)
    b = (b < 0.0) ? -kGammaFpMin : kGammaFpMin;
  double d = 1.0 / b;
  double h = d;
  const int limit = gamma_iteration_limit(a, x);
  bool converged = false;
  for (int i = 1; i <= limit; ++i) {
    double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
    b += 2.0;
    d = an * d + b;
    if (std::fabs(d) < kGammaFpMin)
      d = kGammaFpMin;
    c = b + an / c;
    if (std::fabs(c) < kGammaFpMin)
      c = kGammaFpMin;
    d = 1.0 / d;
    double del = d * c;
    h *= del;
    if (std::fabs(del - 1.0) <= kGammaEps) {
      converged = true;
      break;
    }
  }
  if (!converged)
    gamma_did_not_converge("incomplete-gamma continued fraction", a, x);
  return gamma_prefactor(a, x) * h;
}

inline double regularized_gamma_p(double a, double x) {
  if (!(a > 0.0))
    return std::numeric_limits<double>::quiet_NaN();
  if (x <= 0.0)
    return 0.0;
  if (x < a + 1.0)
    return std::min(1.0, std::max(0.0, regularized_gamma_p_series(a, x)));
  double q = regularized_gamma_q_cf(a, x);
  return std::min(1.0, std::max(0.0, 1.0 - q));
}

inline double regularized_gamma_q(double a, double x) {
  if (!(a > 0.0))
    return std::numeric_limits<double>::quiet_NaN();
  if (x <= 0.0)
    return 1.0;
  if (x < a + 1.0) {
    double p = regularized_gamma_p_series(a, x);
    return std::min(1.0, std::max(0.0, 1.0 - p));
  }
  return std::min(1.0, std::max(0.0, regularized_gamma_q_cf(a, x)));
}

// The mid-p boundary removes the leading lattice correction; the Euler-Maclaurin
// term that remains at order 1/mean is included in poisson_midp_asymptotic.  The
// central window is blended in over [1e6, 2e6].  The independently pinned
// z<=6 high-mean regime is blended separately over [5e7, 1e8], replacing the
// legacy discontinuous 1e8 switch without applying the expansion prematurely
// in the off-centre intermediate regime.
inline double poisson_midp_asymptotic_weight(int k, double mean) {
  constexpr double kCentralTransitionStart = 1.0e6;
  constexpr double kCentralTransitionEnd = 2.0e6;
  constexpr double kCentralZLimit = 0.05;
  constexpr double kBroadTransitionStart = 5.0e7;
  constexpr double kBroadTransitionEnd = 1.0e8;
  constexpr double kBroadZLimit = 6.0;
  if (!(mean >= kCentralTransitionStart))
    return 0.0;
  const double z = (static_cast<double>(k) - mean) / std::sqrt(mean);
  const double abs_z = std::fabs(z);
  if (!(abs_z <= kBroadZLimit))
    return 0.0;
  if (abs_z <= kCentralZLimit) {
    if (mean >= kCentralTransitionEnd)
      return 1.0;
    const double t =
        (mean - kCentralTransitionStart) / (kCentralTransitionEnd - kCentralTransitionStart);
    return t * t * (3.0 - 2.0 * t);
  }
  if (!(mean > kBroadTransitionStart))
    return 0.0;
  if (mean >= kBroadTransitionEnd)
    return 1.0;
  const double t = (mean - kBroadTransitionStart) / (kBroadTransitionEnd - kBroadTransitionStart);
  return t * t * (3.0 - 2.0 * t);
}

// Upper mid-p = Phibar(z) + phi(z) * S with z = (k - mean) / sqrt(mean), from the
// Edgeworth expansion of the Poisson distribution (standardized cumulants
// kappa_r = mean^{-(r-2)/2}) summed over the lattice by the Euler-Maclaurin formula:
//   P(X > k) + P(X = k)/2 = integral_k^inf f - f'(k)/12 + O(mean^-2),
// where f is the local Edgeworth density.  In Hermite polynomials He_n:
//   S = He2/(6 sqrt(mean))
//     + (He3/24 + He5/72 + z/12)/mean                      [z/12: lattice term]
//     + (He4/45 + He6/144 + He8/1296)/mean^1.5            [He4/45 = He4/120 + He4/72]
// The z/12 and He4/72 terms are the Euler-Maclaurin -f'(k)/12 of the first two
// density orders; without z/12 the absolute error would be ~ z phi(z)/(12 mean),
// e.g. 5.6e-10 at mean 1.5e6, z = 0.05, and 2e-10 at mean 1e8, z = 1.
// Against 60-digit direct summation the truncation error of S is at most 1.4e-15
// absolute in both windows, and 7.9e-12 relative at |z| = 6, mean = 5e7.
inline double poisson_midp_asymptotic(int k, double mean, bool upper) {
  constexpr double kInvSqrtTwo = 0.707106781186547524400844362104849039;
  constexpr double kInvSqrtTwoPi = 0.398942280401432677939946059934381868;
  const double root_mean = std::sqrt(mean);
  const double z = (static_cast<double>(k) - mean) / root_mean;
  const double z2 = z * z;
  const double he2 = z2 - 1.0;
  const double he3 = z * (z2 - 3.0);
  const double he4 = (z2 - 6.0) * z2 + 3.0;
  const double he5 = z * ((z2 - 10.0) * z2 + 15.0);
  const double he6 = ((z2 - 15.0) * z2 + 45.0) * z2 - 15.0;
  const double he8 = (((z2 - 28.0) * z2 + 210.0) * z2 - 420.0) * z2 + 105.0;
  const double series = he2 / (6.0 * root_mean) + (he3 / 24.0 + he5 / 72.0 + z / 12.0) / mean +
                        (he4 / 45.0 + he6 / 144.0 + he8 / 1296.0) / (mean * root_mean);
  // The upper tail adds phi*S and the lower tail subtracts it (lower = 1 - upper).
  const double correction = -kInvSqrtTwoPi * std::exp(-0.5 * z2) * series;
  const double result = upper ? 0.5 * std::erfc(z * kInvSqrtTwo) - correction
                              : 0.5 * std::erfc(-z * kInvSqrtTwo) + correction;
  return std::min(1.0, std::max(0.0, result));
}

} // namespace detail

// Poisson PMF in Loader's deviance form (as R's dpois_raw): accurate to double
// precision for large counts and means, where k log(mean) - mean - lgamma(k + 1)
// cancels terms of size ~k log k.
inline double poisson_pmf(int k, double mean) {
  if (k < 0)
    return 0.0;
  if (!(mean >= 0.0) || !std::isfinite(mean))
    return 0.0;
  if (mean == 0.0)
    return (k == 0) ? 1.0 : 0.0;
  if (k == 0)
    return std::exp(-mean);
  const double kd = static_cast<double>(k);
  return std::exp(-detail::stirlerr(kd) - detail::bd0(kd, mean) - detail::kLnSqrtTwoPi) /
         std::sqrt(kd);
}

// Poisson CDF via the regularized upper incomplete gamma:
//   Pr{X <= k} = Q(k + 1, mean)
inline double poisson_cdf(int k, double mean) {
  if (k < 0)
    return 0.0;
  if (!(mean >= 0.0) || !std::isfinite(mean))
    return 0.0;
  if (mean == 0.0)
    return 1.0;
  double cdf = detail::regularized_gamma_q(static_cast<double>(k) + 1.0, mean);
  return std::min(std::max(cdf, 0.0), 1.0);
}

// Upper-tail middle p: midp_upper(ax) = Pr{X > ax} + 0.5*Pr{X=ax}
inline double poisson_middle_p_upper(int ax, double mean) {
  if (ax < 0)
    return 1.0; // x<0 corner case per spec
  const double asymptotic_weight = detail::poisson_midp_asymptotic_weight(ax, mean);
  if (asymptotic_weight == 1.0)
    return detail::poisson_midp_asymptotic(ax, mean, true);
  double pmf = poisson_pmf(ax, mean);
  if (mean == 0.0)
    return (ax == 0) ? 0.5 : 0.0;
  double upper_strict =
      detail::regularized_gamma_p(static_cast<double>(ax) + 1.0, mean); // Pr{X > ax}
  double mid = upper_strict + 0.5 * pmf;
  if (mid < 0.0)
    mid = 0.0;
  if (mid > 1.0)
    mid = 1.0;
  if (asymptotic_weight > 0.0) {
    const double asymptotic = detail::poisson_midp_asymptotic(ax, mean, true);
    mid += asymptotic_weight * (asymptotic - mid);
  }
  return mid;
}

// Lower-tail middle p (for COLD): F(ax) - 0.5*Pr{X=ax}
// Identity: for all ax >= 0, midp_lower(ax) = 1 - midp_upper(ax).
// Corner case ax < 0 returns 0.0 by convention, giving midp_lower(0) = 0.5 * Pr{X=0}.
// Some older notes may show 1 - Ppfm(ax-1); that is incorrect for mid-p and was a documentation
// typo.
inline double poisson_middle_p_lower(int ax, double mean) {
  if (ax < 0)
    return 0.0; // by convention for lower tail at x<0
  const double asymptotic_weight = detail::poisson_midp_asymptotic_weight(ax, mean);
  if (asymptotic_weight == 1.0)
    return detail::poisson_midp_asymptotic(ax, mean, false);
  double Fx = poisson_cdf(ax, mean);
  double pmf = poisson_pmf(ax, mean);
  double low = Fx - 0.5 * pmf;
  if (low < 0.0)
    low = 0.0;
  if (low > 1.0)
    low = 1.0;
  if (asymptotic_weight > 0.0) {
    const double asymptotic = detail::poisson_midp_asymptotic(ax, mean, false);
    low += asymptotic_weight * (asymptotic - low);
  }
  return low;
}

} // namespace flexscanx_core
