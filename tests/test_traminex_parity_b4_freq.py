"""B4 parity: flexscanx.sequence.seq_freq vs traminex.seqtab (Phase 3).

Both build a frequency table of distinct whole-sequence patterns sorted by
descending count. flexscanx labels each pattern with a tuple of integer states;
traminex.seqtab labels it with a delimited string over the (stringified) state
alphabet. The parity check maps the flexscanx tuple to the same safe "|"-joined key
(a missing cell is traminex's "*") and compares per-pattern counts and proportions as
dicts; ``test_order_matches_seqtab`` separately pins the row order, including the
order of tied patterns (IA-40). The fixtures include an all-missing row, which both
sides drop as an empty sequence (IA-09, owner decision A of 2026-11-23).

traminex is used at test time only (skips when absent).
"""

from __future__ import annotations

import numpy as np

from flexscanx.sequence.analysis import seq_freq

from .traminex_parity_utils import to_traminex_sts, traminex_seqtab_sts

# Repeated patterns with ties (three patterns at count 2) plus singletons.
SYMMETRIC = np.array(
    [
        [0, 1, 1, 0],
        [0, 1, 0, 0],
        [0, 1, 1, 0],
        [1, 0, -1, -1],
        [0, 1, 0, 0],
        [1, 0, -1, -1],
        [1, 1, 1, 1],
    ],
    dtype=int,
)

# Asymmetric: distinct, unequal counts (one dominant pattern) and N=7.
ASYMMETRIC = np.array(
    [
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [1, 1, -1, 0, 1, 0],
        [-1, 0, 0, 1, 1, 1],
        [1, 1, -1, 0, 1, 0],
        [0, 1, -1, -1, 0, 1],
    ],
    dtype=int,
)

# An all-missing row is an empty sequence (IA-09); partly missing rows are kept.
WITH_MISSING = np.array(
    [
        [0, 1, 0],
        [0, 1, 1],
        [np.nan, np.nan, np.nan],
        [np.nan, 1, 0],
        [0, 1, 0],
        [-1, np.nan, 0],
    ],
    dtype=float,
)

FIXTURES = {"symmetric": SYMMETRIC, "asymmetric": ASYMMETRIC, "with_missing": WITH_MISSING}

# Tied patterns whose order differs between label-by-label and joined-string
# comparison (IA-40), plus negative codes and missing cells.
TIE_FIXTURES = {
    "register_case": np.array([[1, 2], [10, 1], [2, 0]], dtype=int),
    "negative_codes": np.array([[-1, 2], [-10, 1], [2, 0], [10, -1]], dtype=int),
    "missing_cells": np.array([[1, np.nan], [0, 0], [np.nan, 0], [-1, 0]], dtype=float),
    "symmetric": SYMMETRIC,
}


def _label(value) -> str:
    """traminex's state label for one flexscanx cell."""
    if isinstance(value, float):
        if np.isnan(value):
            return "*"
        if value.is_integer():
            return str(int(value))
    return str(value)


def _key(seq) -> str:
    return "|".join(_label(v) for v in seq)


def _fx_key_to_count(df):
    return {_key(seq): float(c) for seq, c in zip(df["sequence"], df["count"])}


class TestB4Freq:
    def test_counts_match_seqtab(self, traminex_mod):
        for name, seqs in FIXTURES.items():
            sts = to_traminex_sts(traminex_mod, seqs)
            fx = _fx_key_to_count(seq_freq(seqs, top_n=None, normalize=True))
            tx_df = traminex_seqtab_sts(traminex_mod, sts, sort=True, normalize=True)
            tx = dict(zip(tx_df["sequence"], tx_df["count"].astype(float)))
            assert set(fx) == set(tx), name
            for k in fx:
                # Counts are the same integer arithmetic on both sides; pin tight
                # (rtol=0, atol=1e-12) rather than np.isclose's loose 1e-5 default.
                assert np.isclose(fx[k], tx[k], rtol=0, atol=1e-12), f"{name}:{k}"

    def test_proportions_match_seqtab(self, traminex_mod):
        for name, seqs in FIXTURES.items():
            sts = to_traminex_sts(traminex_mod, seqs)
            fx_df = seq_freq(seqs, top_n=None, normalize=True)
            fx = {_key(seq): float(p) for seq, p in zip(fx_df["sequence"], fx_df["proportion"])}
            tx_df = traminex_seqtab_sts(traminex_mod, sts, sort=True, normalize=True)
            tx = dict(zip(tx_df["sequence"], tx_df["prop"].astype(float)))
            for k in fx:
                # count/total on both sides -> pin tight, not the 1e-5 default.
                assert np.isclose(fx[k], tx[k], rtol=0, atol=1e-12), f"{name}:{k}"
            # cumulative ends at 1.0 and counts are sorted descending
            assert np.isclose(fx_df["cumulative"].iloc[-1], 1.0, rtol=0, atol=1e-12), name
            assert np.all(np.diff(fx_df["count"].values) <= 0), name

    def test_top_n_matches_seqtab_head(self, traminex_mod):
        """top_n truncation keeps the same highest-count patterns as seqtab, ties included."""
        for name, seqs in {"asymmetric": ASYMMETRIC, **TIE_FIXTURES}.items():
            sts = to_traminex_sts(traminex_mod, seqs)
            tx_df = traminex_seqtab_sts(traminex_mod, sts, sort=True, normalize=True)
            for top_n in (1, 2):
                fx = seq_freq(seqs, top_n=top_n, normalize=True)
                assert len(fx) == top_n, name
                assert [_key(seq) for seq in fx["sequence"]] == list(tx_df["sequence"][:top_n]), (
                    name,
                    top_n,
                )
                np.testing.assert_allclose(
                    fx["count"].values, tx_df["count"].astype(float).values[:top_n], atol=1e-12
                )

    def test_order_matches_seqtab(self, traminex_mod):
        """IA-40: the full row order, including tied patterns, equals seqtab's."""
        for name, seqs in {**FIXTURES, **TIE_FIXTURES}.items():
            sts = to_traminex_sts(traminex_mod, seqs)
            tx_df = traminex_seqtab_sts(traminex_mod, sts, sort=True, normalize=True)
            fx = seq_freq(seqs, top_n=None, normalize=True)
            assert [_key(seq) for seq in fx["sequence"]] == list(tx_df["sequence"]), name

    def test_register_tie_case_order(self, traminex_mod):
        """IA-40: the register's case gives 1|2, 10|1, 2|0 on both sides."""
        seqs = TIE_FIXTURES["register_case"]
        tx_df = traminex_seqtab_sts(traminex_mod, to_traminex_sts(traminex_mod, seqs), sort=True)
        assert list(tx_df["sequence"]) == ["1|2", "10|1", "2|0"]
        fx = seq_freq(seqs, top_n=None)
        assert [_key(seq) for seq in fx["sequence"]] == ["1|2", "10|1", "2|0"]
