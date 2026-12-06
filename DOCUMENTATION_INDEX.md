# Documentation Index

<!-- BEGIN GENERATED: maintained_last_updated -->
**Last Updated:** 2026-12-07
<!-- END GENERATED: maintained_last_updated -->

Map of the documentation of `PROJECT_FLEXSCANX`.

## User documentation

- `README.md`: installation, quick start and practical usage.
- `API_REFERENCE.md`: the public API contract.
- `CHANGELOG.md`: release notes.
- `docs/README.md`: hub for the guides, the API reference and the vignettes.
- `docs/ADVANCED_USAGE.md`: runtime guidance beyond the first scan.
- `docs/MIGRATION_FROM_RFLEXSCAN.md`: why flexscanx results can differ from rflexscan.
- `docs/COMPARATIVE_AUDIT_RFLEXSCAN_VS_FLEXSCANX.md`: high-level comparison with rflexscan.
- `vignettes/README.md`: index of the workflows and method notes.
- `vignettes/workflows/*.qmd`: runnable workflows, including
  `vignettes/workflows/rflexscan_manual_examples.qmd`, which reproduces every worked example of
  the rflexscan 1.1.0 manual.
- `vignettes/notes/*.qmd`: validation, parity and method notes.

## Project family and governance

- `AGENTS.md`: environment policy and this project's role (read first).
- `ECOSYSTEM.md`: points to the four-project family charter (master copy in PROJECT_TRAMINEX) and
  holds this project's source-of-truth rule.
- `DUPLICATES.md`: function-by-function duplicate inventory (master copy in PROJECT_TRAMINEX).
- `MIGRATION_PLAN.md`: cross-project convergence plan (master copy in PROJECT_TRAMINEX).
- `docs/SUPERVISOR_NOTES.md`: dated notes from the family supervisor.

## Reference material

- `DOCUMENTATION/README.md`: the method papers and citation guidance.
- `RFLEXSCAN_ORIGINAL/README.md`: the vendored rflexscan source, read-only.
- `docs/TRAMINEX_SEQUENCE_PROVENANCE.md`: provenance of the `sequence` sub-package.

## Developer notes

- `docs/DEVELOPER_GUIDE.md`: build, test, architecture and release validation.
- `src/flexscanx_core/DEVELOPER.md`: C++ core notes.
- `src/flexscanx/sequence/NOTICE.txt`: attribution notice for the `sequence` sub-package.
- `scripts/README.md`: supported scripts.

Local audit runs write their records under `archive/`, which git ignores; those records are not
part of the documentation.
