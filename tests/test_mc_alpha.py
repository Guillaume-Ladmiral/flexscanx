import numpy as np

import flexscanx as p


def test_mc_alpha_smoke(monkeypatch):
    """mc_alpha is the level the early-stop rule tests against, so it changes
    where the Monte Carlo loop stops (IA-35, FX-27: the old body guarded every
    assertion with `if rank is not None` and passed if mc_alpha were ignored)."""
    monkeypatch.setenv("FLEXSCANX_MC_ALIAS", "0")
    x = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    row_ptr = [0, 1, 3, 4]
    col_idx = [1, 0, 2, 1]
    observed = [10, 5, 5]
    expected = [5.0, 5.0, 5.0]

    def run(mc_alpha: float) -> dict:
        return p.scan(
            coords=x,
            adjacency=(row_ptr, col_idx),
            observed=observed,
            expected=expected,
            model="POISSON",
            scanmethod="FLEXIBLE",
            stattype="RESTRICTED",
            clustertype="HOT",
            clustersize=2,
            ralpha=0.2,
            K=3,
            simcount=250,
            mc_early_stop=True,
            mc_alpha=mc_alpha,
            seed=42,
        )

    used = {}
    for mc_alpha in (0.1, 0.3):
        res = run(mc_alpha)
        assert res["scan_settings"]["mc_alpha"] == mc_alpha
        rank, pval = int(res["rank"]), float(res["pval"])
        replicates = round(rank / pval) - 1
        assert pval == rank / (replicates + 1)
        assert replicates < 250 and replicates % 25 == 0  # stopped early, on the cadence
        used[mc_alpha] = replicates
    assert used[0.1] != used[0.3]
