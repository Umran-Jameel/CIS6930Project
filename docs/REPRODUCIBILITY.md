# Clean-clone reproducibility and reduced fallback

Validation completed October 25, 2026, on the same Apple M2 / 24 GB machine as
the original experiment. This is a new clone and virtual environment; it is
not a claim of reproduction on another operating system or accelerator.

## Clone and installation

The source was cloned from the local Git repository using `git clone --no-local`.
No GitHub remote exists yet, so this validates the committed repository
contents, not a published GitHub URL or its access permissions.

- Source commit: `39d4bb5f23daf36fac0761816762ef91354b9aad`.
- Clean clone: `../Project_repro_2026-10-25/` beside the main project folder.
- A new `.venv` was created with Python 3.11.12.
- Both README installation commands succeeded without editing source or pins.
- `pip check`: no broken requirements found.
- All eight unit tests passed (0.263 seconds).
- Cached package downloads and the official checkpoint cache were reused.
  The clone did not copy the original `.venv` or generated experiment outputs.
- Direct pins and the CLIP VCS revision match the original environment.
  The sole transitive-package change was `wcwidth` 0.9.3 to 0.9.4.
- Run records report a clean working tree at launch. Installation timing was
  not measured; pipeline timings exclude installation.

The full commands, install logs, and setup outcome are saved under the clone's
`outputs/validation/`.

## Smoke reproduction

The README command `python run.py --config configs/smoke.json` completed on
MPS in **15.01 seconds**, using cached weights. It meets the ten-minute target.
Independent comparison found identical manifest bytes, all 20 PNG hashes, all
20 prediction rows / 100 cosine scores, every analysis CSV, summary JSON, and
readable result tables. Maximum cosine-score difference was zero.

## Full reproduction

The unchanged README command `python run.py --config configs/full.json`
completed in **1,031.21 seconds (17 minutes 11.21 seconds)**, using cached
checkpoints, batch size 64, and MPS. The same 6,000 images were evaluated with
both frozen checkpoints.

The independent checker passed **151,089 checks with zero failures**:

- All 6,000 regenerated PNG hashes and manifest bytes are identical.
- Both 6,000-row prediction CSVs are byte-identical: 12,000 decisions and
  all 60,000 cosine values are unchanged, with maximum score difference zero.
- All 14 scientific analysis CSVs, summary JSON, and readable result tables are
  byte-identical. Primary/paired/per-count/confusion metrics were also
  recomputed with independent standard-library arithmetic.
- The report's explicitly post hoc counts-2–5 statistics and selected examples
  reproduce exactly, including L/14's positive layout effect in that slice.
- Completed metadata, source/config/checkpoint hashes, and the clean launch
  commit are valid. Timestamps, runtimes, clone paths, code-history revisions,
  and the single transitive package update are recorded separately from
  scientific equivalence.

This repeats the original experiment on the same machine. It is not a new
independent dataset replicate or evidence for a broader scientific hypothesis.
Different hardware/software may yield floating-point differences; exact
agreement here does not promise exact equality on all devices.

## Reduced fallback

The unmodified command `python run.py --config configs/fallback.json` completed
in **52.34 seconds**, meeting the under-two-hour target. It used 3,000 images,
50 per count/condition/seed, seeds 17/29/43, ViT-B/32 only, batch size 16,
float32, and the Apple M2 GPU through MPS. Weights were cached.

A separate independent audit passed **33,442 checks with zero failures**.
All records and PNG hashes match the indices-0–49 subset of the original
full dataset. All 15,000 cosine values are finite, argmax/correctness labels
are valid, frozen-checkpoint metadata is complete, and all scientific tables
were independently recomputed. The fallback's baseline accuracy is
42.80 +/- 1.39% across its three dataset seeds.

The reduced dataset and batch size differ from the full configuration.
Fallback results are preserved as a separate validation run and do not replace
the report's main 6,000-image results. The separate B/16 backbone fallback
was not needed and remains untested.

## Commands and preserved evidence

The local source clone command was:

```bash
git clone --no-local "/Users/umranrazack02/Documents/USF/Fall 2026/CIS6930/Project" \
  "/Users/umranrazack02/Documents/USF/Fall 2026/CIS6930/Project_repro_2026-10-25"
```

Inside that clone, the README installation and commands were followed:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-build.txt
python -m pip install --no-build-isolation -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
python run.py --config configs/smoke.json
python run.py --config configs/full.json
python run.py --config configs/fallback.json
python report/prepare_report.py
```

The final command rebuilds report assets from tracked evidence without running
CLIP. It passed, including all 600 sampled image hashes and visible counts.
The clone remained free of tracked-file changes. Models ran sequentially;
the fallback was launched after the full repeat. The CPU-only report-asset
check ran during the fallback; no other model used the GPU. The timings above
are observed wall-clock pipeline times, not isolated performance benchmarks.

The reusable [comparison checker](../scripts/check_reproduction.py) imports no
pipeline code or machine-learning libraries. From the main repository:

```bash
python scripts/check_reproduction.py . ../Project_repro_2026-10-25 \
  --run full --output outputs/reproducibility_2026-10-25/full_audit.json
```

Use `--run smoke` for the corresponding smoke comparison; that reference is
the original local `outputs/smoke` directory. Its checker passed 534 checks.
Plot/PDF byte equality is not required because creation metadata is
nonsemantic; scientific tables and raw scores are checked exactly.

The [tracked snapshot](../results/2026-10-25/README.md) contains setup logs,
resolved configurations, completed run/model metadata, compressed manifests
and predictions, all scientific tables, and independent audit JSON files.
`SHA256SUMS` identifies its exact bytes. The full source snapshots, PNGs,
plots, and virtual environment remain in the clean clone's `outputs/` and
`.venv/` directories. The original October 22 run is preserved unchanged.
