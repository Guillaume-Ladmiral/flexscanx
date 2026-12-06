"""Regression tests for the significance decisions of the 2026-11-22 integrated audit.

IA-01: the calibrated threshold must decide like the Monte Carlo rank rule.
IA-15: significance stars and ``filter_significant_clusters`` agree at p = alpha.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import flexscanx as flx
from flexscanx import calibrate_llr_threshold, filter_significant_clusters, summarize_result


def _monte_carlo_significant(stat: float, null: list[float], alpha: float) -> bool:
    """The package's Monte Carlo rule, written out independently of the code under test."""
    rank = 1 + sum(1 for value in null if value >= stat)
    return rank / (len(null) + 1) <= alpha


def test_threshold_rule_equals_monte_carlo_rule_on_the_same_null_sample():
    """IA-01: ``stats > tau`` and ``rank/(B+1) <= alpha`` agree for every statistic.

    The sample has ties at the decision boundary (two maxima of 4.0), which is
    where the earlier interpolated quantile with an inclusive ``>=`` rejected a
    statistic of 4.0 whose Monte Carlo p-value is 4/20 = 0.2 > 0.1.
    """
    from flexscanx._calibration import _monte_carlo_threshold

    null = [5.0, 4.0, 4.0, 1.0] + [0.0] * 15  # B = 19
    alpha = 0.1  # k = floor(0.1 * 20) = 2 null maxima may reach the statistic minus one
    tau, attainable = _monte_carlo_threshold(np.asarray(null), alpha)
    assert tau == 4.0
    assert attainable == pytest.approx(2 / 20)
    for stat in (0.0, 0.5, 1.0, 3.9, 4.0, 4.0 + 1e-12, 4.5, 5.0, 6.0):
        assert (stat > tau) is _monte_carlo_significant(stat, null, alpha), stat


def test_threshold_is_infinite_when_no_level_alpha_decision_exists():
    """IA-01: with alpha*(B+1) < 1 no statistic can reach level alpha."""
    from flexscanx._calibration import _monte_carlo_threshold

    tau, attainable = _monte_carlo_threshold(np.asarray([1.0, 2.0, 3.0]), 0.05)
    assert math.isinf(tau) and tau > 0
    assert attainable == 0.0


def _two_area_problem() -> dict:
    return {
        "coords": [[0.0, 0.0], [1.0, 0.0]],
        "adjacency": ([0, 1, 2], [1, 0]),
        "expected": [1.0, 1.0],
        "K": 2,
        "clustersize": 1,
        "stattype": "RESTRICTED",
    }


def test_two_area_exact_false_alarm_probability_is_at_most_alpha():
    """IA-01: the register's exact case, expected [1, 1], total 2, K=2, S=1, RESTRICTED.

    Under the multinomial null the outcomes (2,0), (1,1), (0,2) have exact
    probabilities 1/4, 1/2, 1/4.  The two extreme outcomes give the LLR 2*log(2),
    the null maximum's upper atom; the old inclusive rule rejected both, an exact
    false-alarm probability of 0.5 at nominal 0.05.
    """
    problem = _two_area_problem()
    cal = calibrate_llr_threshold(
        coords=problem["coords"],
        adjacency=problem["adjacency"],
        observed=[1, 1],
        expected=problem["expected"],
        K=problem["K"],
        clustersize=problem["clustersize"],
        stattype=problem["stattype"],
        n_sims=199,
        alpha=0.05,
        seed=3,
    )
    assert cal["alpha_attainable"] == pytest.approx(10 / 200)
    false_alarm = 0.0
    for outcome, probability in (([2, 0], 0.25), ([1, 1], 0.5), ([0, 2], 0.25)):
        result = flx.scan(
            coords=problem["coords"],
            adjacency=problem["adjacency"],
            observed=outcome,
            expected=problem["expected"],
            K=problem["K"],
            clustersize=problem["clustersize"],
            stattype=problem["stattype"],
            simcount=0,
        )
        if outcome != [1, 1]:
            assert result["stats"] == pytest.approx(2.0 * math.log(2.0))
        if filter_significant_clusters(result, alpha=None, tau=cal["tau"]):
            false_alarm += probability
    assert false_alarm <= 0.05


def test_calibration_reports_the_attainable_level():
    """IA-01: alpha_attainable = floor(alpha*(B+1))/(B+1) for the completed replicates."""
    problem = _two_area_problem()
    cal = calibrate_llr_threshold(
        coords=problem["coords"],
        adjacency=problem["adjacency"],
        observed=[3, 1],
        expected=problem["expected"],
        K=2,
        clustersize=1,
        stattype="ORIGINAL",
        n_sims=100,
        alpha=0.05,
        seed=5,
    )
    assert cal["alpha_attainable"] == pytest.approx(5 / 101)
    assert cal["alpha"] == pytest.approx(0.05)


def test_calibration_warns_and_returns_infinite_tau_when_level_is_unattainable():
    problem = _two_area_problem()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cal = calibrate_llr_threshold(
            coords=problem["coords"],
            adjacency=problem["adjacency"],
            observed=[3, 1],
            expected=problem["expected"],
            K=2,
            clustersize=1,
            n_sims=5,
            alpha=0.05,
            seed=5,
        )
    assert math.isinf(cal["tau"])
    assert cal["alpha_attainable"] == 0.0
    assert any("no statistic can be significant" in str(w.message) for w in caught)
    result = {"area": [1], "stats": 50.0, "pval": None}
    assert filter_significant_clusters(result, alpha=None, tau=cal["tau"]) == []


def test_filter_significant_clusters_excludes_a_statistic_equal_to_tau():
    """IA-01: a statistic tied with tau is not significant (tie-aware rule)."""
    result = {
        "area": [1],
        "stats": 8.0,
        "pval": 0.01,
        "secondaries": [{"area": [4], "stats": 8.0 + 1e-9, "pval": 0.01}],
    }
    assert filter_significant_clusters(result, alpha=None, tau=8.0) == [frozenset([4])]


def test_significance_star_and_filter_agree_at_p_equal_alpha():
    """IA-15: p = 50/1000 = 0.05 is reachable with 999 replicates; both say significant."""
    result = {
        "area": [1, 2],
        "stats": 7.5,
        "pval": 50 / 1000,
        "rank": 50,
        "secondaries": [],
    }
    frame = summarize_result(result)
    assert frame.loc[0, "Sig"] == "*"
    assert filter_significant_clusters(result, alpha=0.05) == [frozenset([1, 2])]
    result_001 = dict(result, pval=1 / 1000)
    assert summarize_result(result_001).loc[0, "Sig"] == "***"
    result_01 = dict(result, pval=10 / 1000)
    assert summarize_result(result_01).loc[0, "Sig"] == "**"
