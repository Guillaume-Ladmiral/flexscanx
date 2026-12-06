# flexscanx vs rflexscan

<!-- BEGIN GENERATED: maintained_last_updated -->
**Last Updated:** 2026-12-07
<!-- END GENERATED: maintained_last_updated -->

A short comparison of the original `rflexscan` R package with `flexscanx`. The item-by-item
account of why results differ is in [`MIGRATION_FROM_RFLEXSCAN.md`](MIGRATION_FROM_RFLEXSCAN.md).

rflexscan is the starting point, not the source of truth (`ECOSYSTEM.md`, "Source of truth";
`DUPLICATES.md`, fact 4). Correctness is judged against the method papers; where rflexscan is
wrong, flexscanx's behaviour is the intended correction, and flexscanx is never adjusted to
reproduce an rflexscan error.

## Summary

- `flexscanx` is a reimplementation, not a port or wrapper: a Python API (`src/flexscanx/`) over
  a C++17 core (`src/flexscanx_core/`, pybind11).
- It targets the same flexible spatial scan statistic (Tango & Takahashi; Otani & Takahashi).
- It adds time-slice scans (`scan_series`), sequence analysis (`flexscanx.sequence`), plotting
  and reports (`flexscanx.plotting`, `flexscanx.report`), and validation and tuning helpers
  (`flexscanx.validation`, `flexscanx.tuning`).
- The original rflexscan source is kept read-only in `RFLEXSCAN_ORIGINAL/`.

## Differences by design

- **BOTH.** flexscanx ranks the BOTH primary against one combined two-sided null, the
  per-replicate maximum of the HOT and COLD null maxima (Tango 2008, p. 81). The one-sided
  values remain under `hot` and `cold`.
- **COLD and RESTRICTED.** flexscanx uses the lower-tail middle p of Tango (2008) and screens
  COLD and BOTH centres and nodes by the scan direction, and it keeps zero-case cold windows in
  the null. COLD, BOTH and RESTRICTED results therefore differ from rflexscan.
- **Secondary clusters** are ranked against the full-region null and use only windows of the
  primary's family.

## Measured agreement

On identical synthetic inputs across POISSON/BINOMIAL × FLEXIBLE/CIRCULAR × ORIGINAL/RESTRICTED
× HOT/COLD/BOTH, 20 of 24 configurations returned the same primary cluster as rflexscan, with
relative differences in the likelihood ratio of at most 4.4e-13 (measured 2026-06-12, with the
default exact search). The four other configurations are RESTRICTED COLD, where flexscanx's
corrected gate applies. HOT Monte Carlo p-values agree within simulation error. COLD and BOTH
p-values differ because rflexscan drops zero-case cold windows from its null.

## Where to look

1. `API_REFERENCE.md` for the contracts;
2. `README.md` and the vignettes in `vignettes/` for usage;
3. the tests and `scripts/bench.py` or `scripts/perf_curves.py` for current behaviour and
   timings;
4. `vignettes/notes/HOT_ORIGINAL_Parity_Otani_Takahashi_2021.qmd` for a parity example.
