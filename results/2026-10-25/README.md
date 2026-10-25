# Clean-clone verification and reduced fallback

Completed October 25, 2026, on an Apple M2 GPU / MPS with 24 GB unified memory,
float32, Python 3.11.12, and the same pinned direct dependencies as the original
experiment. Source commit: `39d4bb5f23daf36fac0761816762ef91354b9aad`.
Every experiment recorded a clean checkout at launch.

| Run | Images | Model predictions | Pipeline time | Outcome |
| --- | ---: | ---: | ---: | --- |
| Smoke repeat | 20 | 20 | 15.01 s | Exact original scientific outputs |
| Full repeat | 6,000 | 12,000 | 1,031.21 s | Exact original scientific outputs |
| Reduced fallback | 3,000 | 3,000 | 52.34 s | Complete and correct; under two hours |

These are observed wall-clock times using cached official checkpoints and
exclude dependency installation. The clean clone used a new virtual
environment; cached package downloads were reused. No installation/source
fixes were required. All eight tests passed. The only package change relative
to the original environment was transitive `wcwidth` 0.9.3 to 0.9.4.

Full reproduction is exact on this machine: all 6,000 image hashes, manifest
bytes, 12,000 prediction rows, 60,000 cosine scores, 14 scientific CSVs, summary
JSON, and readable result tables match the original. The post hoc report
statistics are unchanged. This does not establish equality across other devices.

The fallback uses the first 50 indices per count/condition/seed and batch size
16, rather than the full dataset's 100 indices and batch size 64. Its results
are a separate validation, not a replacement for the main report. B/16 remains
untested; this is the reduced-data/B/32 fallback.

## Contents

- `setup/`: installation logs, exact commands, and setup outcome.
- `smoke/`, `full/`, `fallback/`: resolved configurations, run/environment/VCS
  records, compressed manifest and score files, completed checkpoint metadata,
  and scientific analysis tables.
- `checks/`: independent audits; 534 smoke checks, 151,089 full checks, and
  33,442 fallback checks, all with zero failures.
- `SHA256SUMS`: SHA-256 of every other file in this snapshot.

Raw PNG datasets, model weights, source snapshots, and plot galleries remain
outside Git in the local clone at `../Project_repro_2026-10-25/`. Recreate data
and predictions with the README commands; no external image dataset is needed.
Read compressed files with `gzip.open(path, "rt")`.

[The detailed reproduction record](../../docs/REPRODUCIBILITY.md) explains the
commands, comparison policy, cache scope, source versions, and remaining
publication/student-review tasks. The reusable checker is
[check_reproduction.py](../../scripts/check_reproduction.py).

This is a local clean-clone verification from the committed Git repository,
not a test of a published GitHub/GitLab URL or grader access permissions.
