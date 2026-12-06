# Migrating from rflexscan — why flexscanx results can differ

<!-- BEGIN GENERATED: maintained_last_updated -->
**Last Updated:** 2026-12-07
<!-- END GENERATED: maintained_last_updated -->

This note explains, for a user moving from **rflexscan** (the R/FleXScan family) to
**flexscanx**, why the two engines can report different clusters and Monte Carlo p-values for
COLD, BOTH, RESTRICTED, BINOMIAL and secondary-cluster scans.

## Parity and correctness

The source of truth is the method papers — Tango & Takahashi's flexible scan statistic and
Otani & Takahashi's restricted and secondary-cluster definitions — not rflexscan's output.
Where flexscanx differs because rflexscan departs from the papers, the difference is a
correction. Agreement with rflexscan is evidence, not the goal.

## 1. Where rflexscan departs from the papers

| Topic | What rflexscan does | Effect | What flexscanx does |
|---|---|---|---|
| RESTRICTED COLD gating | COLD and BOTH centres are gated by the HOT tail; the COLD per-region middle p is off by one; at zero counts it leaves `[0, 1]`, so every zero-count region passes the cold gate. | Genuinely cold clusters are never enumerated, while sparse or zero-count cold areas are over-admitted. | Gates each tail with its own middle p, so pure-cold clusters are found and sparse cold areas are screened correctly. |
| Zero-case cold windows | A COLD or BOTH window with no cases evaluates to `NaN` and is dropped, both from the observed search and from every Monte Carlo replicate. | COLD and BOTH p-values are too small, and the reported cold cluster is wrong when the coldest window has no cases. | Evaluates such windows to the finite likelihood ratio of the paper. |
| Binomial radius | With `model="BINOMIAL"`, a finite `clusterradius` is ignored. | Clusters larger than requested, and biased p-values. | Honours `clusterradius` for every model. |
| Binomial null | The default binomial null is a clamped multinomial; the independent-binomial null is reachable only through `rantype="POISSON"`. | Binomial p-values come from a mismatched reference distribution. | Uses the independent-binomial null and rejects `MULTINOMIAL` and `POISSON` for BINOMIAL. For a like-for-like comparison, run rflexscan with `rantype="POISSON"`. |
| Latitude and longitude | Great-circle distances by the spherical law of cosines, which loses precision for nearby points and can reorder neighbours. | Neighbour order depends on geometry at fine resolution. | Has no great-circle path and requires projected coordinates. `scan_from_geodataframe` raises on a geographic CRS; `scan` takes bare coordinates and cannot check them; `ensure_projected` is an optional helper for GeoDataFrames. Project your coordinates first, as rflexscan also advises. |
| Reproducibility | An unstable sort on distance ties makes the neighbour sets platform-dependent, and there is no internal seed. | Results can differ across platforms and runs. | Reproducible from `seed` alone, across thread counts and scheduler backends on one build. Bit-for-bit agreement across machines holds for identical builds only: the null draws use `std::poisson_distribution`, `std::binomial_distribution` and `std::discrete_distribution`, whose algorithms each C++ standard library defines, and exact-tie handling depends on the compiler's `long double` width. |

The vendored rflexscan source in `RFLEXSCAN_ORIGINAL/` is kept read-only for reference.

## 2. Definitions that differ from rflexscan's defaults

### BOTH is a two-sided test

`clustertype="BOTH"` ranks the primary cluster and its secondaries against one combined
two-sided null: the per-replicate maximum of the HOT and COLD null maxima (Tango 2008, p. 81).
At the same observed threshold the combined null has at least as many exceedances as
either directional null. The winning direction uses that threshold. The losing direction
uses its own observed score. For example, one four-area scan gives HOT 0.020, COLD 0.690
and BOTH 0.025 on 199 paired replicates. The directional values remain available under
the result's `hot` and `cold` keys.

### Secondary clusters

- **Null.** Each secondary is ranked against the full-region null computed for the primary,
  "as if it were the primary cluster" (Otani & Takahashi 2021). `secondary_null="conditional"`
  recomputes the null over the windows that avoid detected areas; its p-values are never
  larger than the full ones on identical replicates (exactly so without `mc_early_stop`).
- **Windows.** A secondary is the best window of the primary's own family that avoids every
  detected area: for `FLEXIBLE`, a connected set inside the centre's K nearest areas; for
  `CIRCULAR`, a distance-ordered prefix of those areas that stops before the first detected
  area (rflexscan's stop rule). `knn_mode="K_REFILL"` and `"K_FIXED"` give the same results.
- Under BOTH, the envelope's secondaries always use the combined two-sided null.

### RESTRICTED BOTH screens each tail at α₁/2

With `clustertype="BOTH"` and `stattype="RESTRICTED"`, each one-sided sub-scan screens areas at
`ralpha/2` (Tango 2008, p. 81: a Bonferroni split across the two tails). The merged result
reports the configured `ralpha`; each sub-scan records the value applied.

### RESTRICTED gate mean

For the Poisson model, each area's middle p uses its mean under the selected null:
`expected[i] * sum(observed) / sum(expected)` under the default `rantype="MULTINOMIAL"`, and
`expected[i]` under `rantype="POISSON"`.

## Quick reference

| You are running… | Expect compared with rflexscan |
|---|---|
| RESTRICTED COLD or BOTH | cold clusters rflexscan misses; sparse cold areas screened correctly |
| COLD or BOTH with zero-case areas | larger, correct p-values (rflexscan's are too small) |
| BOTH | a true two-sided p-value |
| BINOMIAL with a finite `clusterradius` | the radius is respected |
| BINOMIAL p-values | the independent-binomial null; use rflexscan's `rantype="POISSON"` to compare |
| Secondary clusters | the full-region null; `secondary_null="conditional"` for the conditional one |
| Latitude and longitude | project first |
| Reproducibility | from `seed` alone on one build; across machines only for identical builds |
