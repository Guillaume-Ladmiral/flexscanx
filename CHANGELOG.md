# Changelog

> The package version is `[project].version` in `pyproject.toml` (currently **0.4.1**), mirrored
> by `flexscanx.__version__`. Each entry summarises the user-visible changes of a release; the
> commit history holds the detail.

## Unreleased

## v0.4.1 — 2026-12-07

Patch release (owner-approved brief of 2026-12-07 on portable wheels). The functions and their results are those
of 0.4.0; the compiled wheels now load on older Linux systems, and the parity tests pin the traminex 0.3.1
release.

- **Portable compiled wheels.** `[tool.cibuildwheel]` in `pyproject.toml` builds one wheel per CPython version,
  3.10 to 3.15, in a `manylinux_2_28` container, each repaired by `auditwheel` and its core loaded in a fresh
  environment (`docs/DEVELOPER_GUIDE.md`). The 0.4.0 wheel (`linux_x86_64`, built on Ubuntu 24.04) needed
  glibc 2.34 and `GLIBCXX_3.4.32`; its compiled core did not load on Debian 11, Debian 12 or AlmaLinux 8.
- **README install check.** It now stops with an error when the compiled core cannot load; before, it printed
  `core: unavailable` and succeeded.
- **Tested Python versions.** The full suite passed with Python 3.11, 3.12, 3.13 and 3.14; the classifiers name
  them. The floor stays 3.10, where the suite cannot run because its parity tests need traminex (3.11 or
  later).
- Advance the test-time traminex pin to `31c0c841dde3a9bf13bc3dfb430cc76d7c3ad9ae`, the traminex 0.3.1
  release; it changes two files of `traminex/distances/` (cached Numba kernels, same results).

## v0.4.0 — 2026-12-07

Minor release, by the maintainer's decision of 2026-12-07. Some results change and some inputs that 0.3.3
accepted are now refused (below), so the minor version moves. The parity tests pin the traminex 0.3.0 release.

- **Significance.** `calibrate_llr_threshold` returns a tie-aware Monte Carlo threshold:
  `stats > tau` implements the add-one rank rule. At a fixed budget,
  `alpha_attainable` bounds the false-alarm rate for exchangeable scores. The Binomial
  null uses the fitted common probability and gives an approximate test. When `n_sims` is too small for alpha, `tau` is
  `+inf` with a warning. `filter_significant_clusters(tau=...)` uses the same strict rule, and
  `summarize_result` marks `p <= 0.05`, `0.01` and `0.001`. Plots and reports of BOTH results
  judge significance by the two-sided p-values.
- **Secondary clusters** use only windows of the primary's own family; an excluded area is never
  replaced by a farther one, so `knn_mode="K_REFILL"` and `"K_FIXED"` give identical results. Under
  BOTH, the envelope's secondaries stop at the first two-sided p above `secondary_p_stop`.
- **RESTRICTED gate.** For Poisson scans each area's middle p uses its mean under the selected
  null: `expected[i] * sum(observed) / sum(expected)` under MULTINOMIAL, `expected[i]` under
  `rantype="POISSON"`.
- **Sequences.** `extract_sequences(alpha=0.05)` encodes only significant clusters (`alpha=None`
  encodes all). `seq_freq` drops all-missing rows and orders tied patterns as traminex does.
- **Metrics.** `boundary_contrast` is oriented inside minus outside.
- **Numerics.** The Poisson middle p is accurate for large means; exposure totals that overflow,
  and Poisson means too large for exact integer draws, are rejected. Corrected complementary
  exposures and rate comparisons can recover previously missing Poisson clusters. The Binomial
  middle-p calculation can change a restricted window near its gate. Seeded calibration caches
  are versioned for these score and gate changes. Small exposure terms survive cancellation
  between multi-area Poisson groups. Empirical-Bayes rate ratios and intervals support
  extreme common exposure units. Predictive Poisson CV computes paired gains even when an
  individual log likelihood exceeds the binary64 range.
- Binomial trial counts retain their supplied precision through the integrality check.
  Translating a Euclidean coordinate axis preserves the scale of the nearest-neighbor index.
  The vignette renderer checks the Manhattan report at its project-relative output path
  when an output directory is supplied.
- **Validation.** Stricter, earlier checks with clear messages: names, area-ID columns,
  membership vectors, result payloads, `mc_progress`, observed length, `consensus_sweep` grids,
  model names in the series tuner, booleans in plotting controls. Calibration and
  `consensus_sweep` return `clustersize_effective`. The calibration cache key includes the
  alias-sampler switch, and an unreadable cache is skipped with a warning.
- **Tuning.** `grid_search_stable` takes `coverage_floor`; `trend_level_slope` reports time
  labels; `cluster_pool` pools both branches of BOTH series entries.
- **Repository.** Bare `pytest` collects only `tests/`. The `archive/` folder of earlier audit
  records was removed (it remains in the git history), and the documentation describes the
  current behaviour only.
- Advance the test-time traminex pin to `e3d17bd2e4d1b8282a25d356c71acdec6b502a64` (traminex
  0.2.3 with its unreleased repairs of 17 and 22 November 2026; package files of `5ecc8d89`).
- Advance the test-time traminex pin to `2a66be25350d32e219e28599b28f6ee2e0781f06` (traminex
  0.2.3 with its unreleased repairs of 17, 22 and 27-28 November 2026; package files of `13419564`),
  under the owner's rule of 2026-12-06 that the family follows the latest traminex.
- Advance the test-time traminex pin to `5dc4f395e3446e9cd62c0fdc0308f6e1b411cf10`, which adds only
  documentation to `2a66be25`; the package files are unchanged.
- Advance the test-time traminex pin to `d391c3e4a149916c0c15bf6601d6f760af6286a8`, the traminex 0.3.0
  release (first `02c5ca76`, before traminex completed its 0.3.0 changelog); its package files are those
  of `2a66be25`.

## v0.3.3 — 2026-11-08

Patch release. The README gains an "Install a release" section, and the parity tests pin
traminex 0.2.3 (`2cbb3472`). No change under `src/` apart from the version.

## v0.3.2 — 2026-11-08

Patch release for publishing the repository: published files name no local user folder, and the
parity tests pin traminex 0.2.2 (`2ed89d77`). No change under `src/` apart from the version.

## v0.3.1 — 2026-11-08

Patch release: the parity tests pin traminex 0.2.1 (`7bebb7a4`), after the traminex 0.2.0 fixes
of 2026-11-07. No change under `src/` apart from the version.

## v0.3.0 — 2026-11-07

- A reused `handle=` rejects a caller-supplied `coords=` or `adjacency=`.
- `csr_from_dense` accepts only symmetric 0/1 matrices.
- Contiguity builders evaluate queen and rook predicates with shapely on every installation, so
  the graph no longer depends on whether libpysal is installed.
- Enabling a pruning heuristic warns that results may be suboptimal; a tied K-th neighbour on a
  regular lattice warns that results can depend on row order.
- Running scans can be interrupted (Ctrl-C).
- The calibration cache directory is private and its entries are integrity-protected.
- Real-valued controls are validated with messages that name the parameter; `scan_series` stores
  `times` as strict-JSON scalars; each secondary cluster reports its `simcount_actual`.
- Zero expected counts are rejected for Poisson scans; graph metrics define their
  disconnected-graph conventions; plotting and reporting reject unsupported result shapes.
- New vignette reproducing every worked example of the rflexscan 1.1.0 manual.

## v0.0.2 — 2026-07-30

- `clustertype="BOTH"` is a two-sided test: the primary is ranked against the per-replicate
  maximum of the HOT and COLD null maxima.
- Secondary clusters are ranked against the full-region null; `secondary_null="conditional"`
  selects the conditional one.
- RESTRICTED BOTH scans screen each tail at `ralpha/2`.
- Default scans are exact: the pruning heuristics are opt-in, and parallel scans break exact
  ties deterministically.
- `seq_entropy(by_time=True)` is normalised by default; the sequence helpers are tested against
  traminex.
- `export_cluster_report` is available at the package root; `seq_dist_hamming` gains a condensed
  output and a memory warning; `seq_dist_gower` was removed; importing flexscanx no longer loads
  pandas.
- Binomial middle p is accurate for large n and for p near 1; the circular radius check uses
  double precision.
- Linux-native tooling: `scripts/render_all.py`, `scripts/verify_release_artifacts.py` and
  clean-room verification.

## v0.0.1 — 2026-05-30

First release: flexible and circular spatial scan statistics for Poisson and binomial data;
HOT, COLD and BOTH clusters; restricted and original likelihood ratios; time-slice scans with
common random numbers; secondary clusters; validation, tuning, plotting and reporting helpers;
a C++17 core through pybind11.
