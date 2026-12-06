"""Regression tests for sequence items of the 2026-11-22 integrated audit.

IA-07: ``extract_sequences`` encodes only significant clusters by default.
"""

from __future__ import annotations

import numpy as np
import pytest

import flexscanx as flx
from flexscanx.sequence import extract_sequences


def _null_series():
    """The audit's probe p03 null data: 16 areas, 4 slices, Poisson(5) everywhere."""
    rng = np.random.default_rng(5)
    n, t = 16, 4
    coords = rng.uniform(0, 10, size=(n, 2))
    rp, ci = flx.csr_knn_from_coords(coords, 3)
    expected = np.full((t, n), 5.0)
    observed = rng.poisson(expected)
    return flx.scan_series(
        coords=coords,
        adjacency=(rp, ci),
        observed=observed,
        expected=expected,
        K=4,
        clustersize=3,
        simcount=99,
        seed=3,
    )


def test_null_data_clusters_are_not_encoded_as_significant():
    """IA-07: chance clusters on pure null data give all-zero trajectories by default."""
    series = _null_series()
    pvals = [entry["pval"] for entry in series["per_time"]]
    assert all(p > 0.05 for p in pvals), pvals  # precondition: nothing significant
    seqs, ids = extract_sequences(series, area_ids=list(range(1, 17)))
    assert ids == list(range(1, 17))
    assert not np.any(seqs)
    with pytest.raises(ValueError, match="No significant cluster areas"):
        extract_sequences(series)


def test_alpha_none_encodes_every_detected_cluster():
    series = _null_series()
    seqs, _ = extract_sequences(series, area_ids=list(range(1, 17)), alpha=None)
    for t, entry in enumerate(series["per_time"]):
        for area in entry["area"]:
            assert seqs[area - 1, t] == 1


def test_significance_filter_keeps_only_clusters_with_p_at_most_alpha():
    result = {
        "per_time": [
            {
                "type": "HOT",
                "area": [1],
                "pval": 0.01,
                "secondaries": [{"area": [2], "pval": 0.2}, {"area": [3], "pval": 0.05}],
            },
            {"type": "HOT", "area": [2], "pval": None},  # untested (simcount=0)
        ]
    }
    seqs, ids = extract_sequences(result, area_ids=[1, 2, 3], include_type="hot")
    assert ids == [1, 2, 3]
    assert seqs.tolist() == [[1, 0], [0, 0], [1, 0]]


def test_both_slices_use_the_envelope_two_sided_p_value():
    """IA-07 with IA-05: a BOTH slice is judged by its two-sided envelope values."""
    hot = {"type": "HOT", "area": [1], "pval": 0.03, "secondaries": []}
    cold = {"type": "COLD", "area": [2], "pval": 0.01, "secondaries": []}
    passing = {
        "type": "BOTH",
        "primary_type": "COLD",
        "primary": dict(cold, pval=0.04),
        "hot": hot,
        "cold": cold,
    }
    failing = dict(passing, primary=dict(cold, pval=0.09))
    seqs, _ = extract_sequences({"per_time": [passing, failing]}, area_ids=[1, 2])
    # HOT's one-sided 0.03 never counts; COLD envelope passes at t=0 only.
    assert seqs.tolist() == [[0, 0], [-1, 0]]
    seqs_all, _ = extract_sequences({"per_time": [passing, failing]}, area_ids=[1, 2], alpha=None)
    assert seqs_all.tolist() == [[1, 1], [-1, -1]]


def test_invalid_alpha_is_rejected():
    result = {"per_time": [{"type": "HOT", "area": [1], "pval": 0.01}]}
    with pytest.raises(ValueError, match="alpha"):
        extract_sequences(result, alpha=1.5)


# ---------------------------------------------------------------------------
# IA-09 (owner decision A): all-missing rows are empty sequences and are dropped,
# as traminex's seqtab (and R's TraMineR) drop them.
# IA-40: tied patterns are ordered label by label, as traminex orders them.
# ---------------------------------------------------------------------------

from flexscanx.sequence import seq_freq  # noqa: E402


def test_seq_freq_drops_all_missing_rows():
    """IA-09: rows (0,1,0), (0,1,1), (missing x3) give two patterns at 1/2 each."""
    seqs = np.array([[0, 1, 0], [0, 1, 1], [np.nan, np.nan, np.nan]], dtype=float)
    freq = seq_freq(seqs, top_n=None)
    assert [tuple(s) for s in freq["sequence"]] == [(0.0, 1.0, 0.0), (0.0, 1.0, 1.0)]
    assert freq["count"].tolist() == [1.0, 1.0]
    assert freq["proportion"].tolist() == [0.5, 0.5]
    assert freq["cumulative"].tolist() == [0.5, 1.0]


def test_seq_freq_keeps_partly_missing_rows():
    seqs = np.array([[0, np.nan], [np.nan, np.nan], [0, np.nan]], dtype=float)
    freq = seq_freq(seqs, top_n=None)
    assert freq["count"].tolist() == [2.0]
    assert freq["proportion"].tolist() == [1.0]


def test_seq_freq_of_only_empty_sequences_is_an_empty_table():
    seqs = np.array([[np.nan, np.nan], [None, None]], dtype=object)
    freq = seq_freq(seqs, top_n=None)
    assert list(freq.columns) == ["sequence", "count", "proportion", "cumulative"]
    assert len(freq) == 0


def test_seq_freq_orders_ties_label_by_label():
    """IA-40: the register's rows (1,2), (10,1), (2,0), all with count 1."""
    freq = seq_freq(np.array([[1, 2], [10, 1], [2, 0]]), top_n=None)
    assert [tuple(s) for s in freq["sequence"]] == [(1, 2), (10, 1), (2, 0)]
    assert [
        tuple(s) for s in seq_freq(np.array([[1, 2], [10, 1], [2, 0]]), top_n=1)["sequence"]
    ] == [(1, 2)]


def test_seq_freq_places_missing_labels_like_traminex():
    """traminex's "*" sorts after labels that begin with "-" and before all others."""
    seqs = np.array([[1, np.nan], [0, 0], [np.nan, 0], [-1, 0]], dtype=float)
    freq = seq_freq(seqs, top_n=None)
    assert [repr(tuple(s)) for s in freq["sequence"]] == [
        repr((-1.0, 0.0)),
        repr((np.nan, 0.0)),
        repr((0.0, 0.0)),
        repr((1.0, np.nan)),
    ]


# ---------------------------------------------------------------------------
# IA-28 (sequence parts), IA-30 (FX-12), IA-42 / IA-38 docstrings.
# ---------------------------------------------------------------------------
from flexscanx.sequence import seq_dist_hamming, seq_dplot, seq_trans  # noqa: E402


def test_huge_hamming_weights_keep_the_normalised_distance():
    """IA-28: weights [1e308, 1e308] gave distance 0 instead of 0.5."""
    seqs = np.array([[0, 1], [0, 0]])
    d = seq_dist_hamming(seqs, weights=[1e308, 1e308], norm=True)
    assert d[0, 1] == pytest.approx(0.5)
    assert seq_dist_hamming(seqs, weights=[1e308, 1e308], norm=True, condensed=True)[0] == (
        pytest.approx(0.5)
    )


def test_raw_hamming_distance_that_overflows_is_an_error():
    with pytest.raises(ValueError, match="overflow"):
        seq_dist_hamming(np.array([[0, 1], [1, 0]]), weights=[1e308, 1e308], norm=False)


def test_ordinary_weights_give_bit_identical_distances():
    seqs = np.array([[0, 1, 1], [0, 0, 1], [1, 0, 0]])
    w = np.array([0.5, 1.5, 2.0])
    d = seq_dist_hamming(seqs, weights=w, norm=True)
    assert d[0, 1] == 1.5 / 4.0
    assert d[0, 2] == 4.0 / 4.0


@pytest.mark.parametrize("state", [float(2**63), -float(2**63) * 2.0, 1e19])
def test_float_states_outside_int64_are_rejected(state):
    """IA-28: a float state of 2**63 wrapped to -2**63 with only a RuntimeWarning."""
    with pytest.raises(ValueError, match="64-bit"):
        seq_trans(np.array([[0.0, state]]))


def test_largest_exact_int64_float_state_is_accepted():
    state = float(2**63 - 1024)  # the largest float below 2**63
    trans = seq_trans(np.array([[0.0, state]]), normalize=False)
    assert list(trans.index) == [0, int(state)]


def test_seq_dplot_rejects_an_empty_matrix():
    """IA-30 (FX-12)."""
    pytest.importorskip("matplotlib")
    with pytest.raises(ValueError, match="at least one sequence"):
        seq_dplot(np.empty((0, 3)))
    with pytest.raises(ValueError, match="at least one time point"):
        seq_dplot(np.empty((3, 0)))


def test_seq_trans_docstring_example_matches_the_function():
    """IA-38 (FD-10): the example's from-0 and from-1 rows were wrong."""
    seqs = np.array([[0, 1, 1, 0], [0, 1, 0, 0], [1, 0, -1, -1]])
    trans = seq_trans(seqs, lag=1, normalize=True)
    assert trans.loc[0].tolist() == [0.25, 0.25, 0.5]
    assert trans.loc[1].tolist() == [0.0, 0.75, 0.25]
    assert trans.loc[-1].tolist() == [1.0, 0.0, 0.0]
    doc = seq_trans.__doc__
    assert " 0    0.25  0.25  0.50" in doc
    assert " 1    0.00  0.75  0.25" in doc


def test_seq_entropy_of_identical_sequences_is_positive_zero():
    """Final review: the documented example shows 0.0, the code returned -0.0."""
    import math

    from flexscanx.sequence import seq_entropy

    identical = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
    overall = seq_entropy(identical)
    assert overall == 0.0 and math.copysign(1.0, overall) == 1.0
    per_position = seq_entropy(identical, by_time=True)
    assert all(math.copysign(1.0, v) == 1.0 for v in per_position)


def test_seq_entropy_counts_an_all_missing_row_as_a_pattern_unlike_seq_freq():
    """Final review: the documented difference between the two functions."""
    from flexscanx.sequence import seq_entropy, seq_freq

    rows = np.array([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [np.nan, np.nan]])
    assert seq_entropy(rows) == pytest.approx(1.5)  # patterns 2, 1, 1 of 4 rows
    assert seq_entropy(rows[:3]) == pytest.approx(
        -(2 / 3) * np.log2(2 / 3) - (1 / 3) * np.log2(1 / 3)
    )
    assert list(seq_freq(rows)["count"]) == [2.0, 1.0]
