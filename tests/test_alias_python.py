import numpy as np

from flexscanx.validation import _alias_build, _alias_multinomial_counts

# IA-35 (tests A F9): the sampling checks used a fixed atol of 5e-3, about 7.5
# standard deviations for the 0.9 category, which a sampler off by 4 % on the 0.1
# category still passed.  The table is now checked exactly, and the samples per
# category within 4.5 binomial standard deviations (fixed seeds, so deterministic).


def _implied_distribution(prob: np.ndarray, alias: np.ndarray) -> np.ndarray:
    """The distribution an alias table encodes: column j gives prob[j] to j and
    1 - prob[j] to alias[j], each column drawn with probability 1/K."""
    prob = np.asarray(prob, dtype=float)
    alias = np.asarray(alias, dtype=int)
    k = prob.size
    implied = prob.copy()
    np.add.at(implied, alias, 1.0 - prob)
    return implied / k


def _assert_within_sd(counts: np.ndarray, p: np.ndarray, n: int, z: float = 4.5) -> None:
    counts = np.asarray(counts, dtype=float)
    sd = np.sqrt(n * p * (1.0 - p))
    assert np.all(counts[p == 0.0] == 0.0)
    live = p > 0.0
    assert np.all(np.abs(counts[live] - n * p[live]) <= z * sd[live]), (counts, n * p)


def test_alias_matches_probabilities_small_K():
    rng = np.random.default_rng(123)
    # Include zeros and skew to test edge handling
    p = np.array([0.0, 0.1, 0.0, 0.9], dtype=float)
    prob, alias = _alias_build(p)
    assert np.allclose(_implied_distribution(prob, alias), p, rtol=0.0, atol=1e-15)
    n = 200_000
    counts = np.asarray(_alias_multinomial_counts(prob, alias, n, rng))
    assert counts.sum() == n
    _assert_within_sd(counts, p, n)


def test_alias_large_K_sum_and_shape():
    rng = np.random.default_rng(1)
    K = 1000
    p = rng.random(K)
    p /= p.sum()
    prob, alias = _alias_build(p)
    assert np.all((0.0 <= prob) & (prob <= 1.0))
    assert np.all((0 <= alias) & (alias < K))
    assert np.allclose(_implied_distribution(prob, alias), p, rtol=0.0, atol=1e-15)
    n = 5000
    counts = _alias_multinomial_counts(prob, alias, n, rng)
    counts = np.asarray(counts)
    assert counts.shape == (K,)
    assert counts.sum() == n
    assert (counts >= 0).all()


def test_alias_vs_numpy_multinomial_mean():
    rng = np.random.default_rng(7)
    K = 20
    p = rng.random(K)
    p /= p.sum()
    prob, alias = _alias_build(p)
    assert np.allclose(_implied_distribution(prob, alias), p, rtol=0.0, atol=1e-15)
    n = 100_000
    counts_alias = np.asarray(_alias_multinomial_counts(prob, alias, n, rng))
    # Use a fresh RNG with the same seed for numpy multinomial comparison
    rng2 = np.random.default_rng(7)
    counts_np = rng2.multinomial(n, p, size=1)[0]
    # Both are draws from Multinomial(n, p): each within 4.5 sd of n p.
    _assert_within_sd(counts_alias, p, n)
    _assert_within_sd(counts_np, p, n)
