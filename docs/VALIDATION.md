# Validation record

Validated locally on **October 22, 2026** (America/New_York). Run files retain UTC timestamps. This records installation, automated checks, and actual pipeline execution; it is not the final course report.

## Environment

| Item | Observed environment |
| --- | --- |
| Computer | Apple M2, 24 GB unified memory |
| OS | macOS 26.6.2, arm64 |
| Python | 3.11.12 in `.venv` |
| PyTorch / torchvision | 2.6.0 / 0.21.0 |
| Evaluation device | Apple M2 integrated GPU through PyTorch MPS |
| Model parameter type | float32 |
| CLIP source revision | `a1d071733d7111c9c014f024669f959182114e33` |

The installed CLIP VCS revision is saved in each run's `package_sources.json`; installed package versions are in `environment.txt`. The full run additionally records the named Apple M2 chip/GPU in its metadata. The earlier smoke metadata identifies the same machine more generically as `arm`/`arm64`.

## Installation and checks

The first requirements installation failed while pip's isolated build environment prepared the pinned CLIP package: `Getting requirements to build wheel` ended with `ModuleNotFoundError: No module named 'pkg_resources'`. CLIP's setup code imports that module, which was unavailable in the isolated build environment.

The fix, committed as `ebce580`, pins the build tools and installs requirements using those tools:

```bash
.venv/bin/python -m pip install -r requirements-build.txt
.venv/bin/python -m pip install --no-build-isolation -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m unittest discover -s tests -v
```

Installation then succeeded. `pip check` reported **no broken requirements**, and **all 8 tests passed**. The tests cover deterministic generation and paired controls; known-answer accuracy, sample SD, and paired differences; and rejection of incomplete, mismatched, or incorrectly scored prediction files. They do not load CLIP or substitute synthetic test scores for experimental results.

## Completed smoke run

```bash
.venv/bin/python run.py --config configs/smoke.json
```

| Item | Recorded result |
| --- | --- |
| Code commit | `ebce58010156fb51b73d04ef2b29dcc6698e0478` |
| Working tree at launch | Clean |
| Data | 20 images; counts 1-5; conditions A-D; seed 17 |
| Model / batch size | ViT-B/32 / 4 |
| Device | MPS |
| Total pipeline time | **32.08 seconds**, including the initial model download |
| Model loading | 19.06 seconds, including download |
| Inference | 2.14 seconds |
| Predictions | 20 completed rows |
| Analysis | Completed; tables, figures, confusion matrices, and example galleries produced |

The pretrained checkpoint's actual SHA-256 matched the expected official checksum. The elapsed time is taken from `outputs/smoke/run.json`; model loading and inference are from `outputs/smoke/predictions/vit_b_32.metadata.json`. These timings exclude installing Python packages. This run meets the smoke target of under 10 minutes on the machine above; its tiny one-seed accuracy is not the main research result.

The standalone analysis command also completed successfully:

```bash
.venv/bin/python analyze.py outputs/smoke
```

It regenerated an identical `analysis/summary.json`, with SHA-256 `1d5e7399220c6686d72462190d15e40a9e27d8bc0225df77b0ae9edd973ec9f0`.

## Completed full run

```bash
.venv/bin/python run.py --config configs/full.json
```

Launched from clean commit `db008dd4432f729627a7471753805b51460be101` with batch size 64 and automatic device selection, which selected MPS. The experiment completed with **6,000 images and 12,000 image-model predictions**, using dataset seeds 17/29/43 and both proposed backbones. Its output directory is `outputs/full`.

| Stage | Observed time | Completed predictions |
| --- | ---: | ---: |
| Full pipeline: generation, both models, and analysis | **827.70 seconds (13 minutes 47.70 seconds)** | 12,000 |
| ViT-B/32 model stage | 48.95 seconds | 6,000 |
| ViT-L/14 model stage | 761.79 seconds | 6,000 |

ViT-B/32 loading took 1.80 seconds and inference 45.68 seconds, using its checkpoint cached by the smoke run. ViT-L/14 loading took 64.67 seconds, including its initial download, and inference 696.65 seconds. Model-stage times also include verification and other overhead; they are not inference-only benchmarks. Package installation is excluded.

Both model metadata files report `completed`, exactly 6,000 completed images, and actual checkpoint SHA-256 values matching their expected official values. The analysis status reports `completed` with 12,000 prediction rows, and `run.json` reports overall completion.

The main measured comparisons are below. Values are mean +/- **sample SD over the three dataset seeds**; effect sizes use percentage points (pp).

| Model | Baseline A accuracy (%) | Layout B-A (pp) | Size C-A (pp) |
| --- | ---: | ---: | ---: |
| ViT-B/32 | 43.60 +/- 1.56 | -18.53 +/- 1.45 | -6.20 +/- 1.56 |
| ViT-L/14 | 46.07 +/- 1.10 | -6.60 +/- 3.67 | -1.00 +/- 0.20 |

Both primary changes were negative in every dataset seed for both models. This supports the predicted direction on this probe; it is not a statistical-significance claim. The saved analysis contains all A-D accuracies, per-seed and per-count tables, confusion matrices, exploratory interactions, and traceable examples.

## Checks after the run

An independent audit recomputed results directly from the 12,000 raw prediction rows and checked all 14 analysis CSVs, including eight confusion tables and the selected examples, plus the JSON summary. It passed **15,866 checks with zero mismatches** at a numerical tolerance of `1e-12`.

Figure review found clipped bottom axis labels in confusion-matrix exports. Commit `9fdb208` adds export margins, labels the unavailable one-seed SD explicitly, and records the analysis source SHA-256 and configuration fingerprint in `analysis/status.json`. The smoke and full analyses were regenerated successfully after this fix, without rerunning CLIP or changing predictions. Their summary hashes stayed unchanged; the full summary SHA-256 is `c227117f726e1176a013fcc44db89e3e4bce9409aa77773d360e06e65be51bb4`.

The full inference source and timings remain those of **`db008dd`**; the regenerated analysis and figures use **`9fdb208`**. The stored launch snapshot and current analysis status preserve that distinction. The full pipeline time above is the original completed run and excludes this subsequent standalone analysis regeneration.

## Independent dataset audit

The separate [full dataset audit](DATA_AUDIT.md) checked the saved images used by the full run, without regenerating them. It confirmed all 6,000 image hashes, dimensions, balanced cells, paired controls, circle bounds/separation, and continuous-area targets. An image-based connected-component check recovered the labeled count in all **600 sampled images**. Raster area is approximate: the maximum A-D within-group pixel-area spread was **2.3003%** of target continuous area. The audit also records the expected count-one duplicates and two additional B/D pairs that rasterized identically.

## Saved evidence

- `outputs/<run>/run.json`: code commit, clean/dirty state, resolved configuration, hardware, status, and total runtime.
- `outputs/<run>/source/`: source snapshot and Git diff from the launch revision.
- `outputs/<run>/dataset/`: generated images, hashed manifest, and dataset settings.
- `outputs/<run>/predictions/`: model/checkpoint metadata and complete per-image scores.
- `outputs/<run>/analysis/`: validated tables, figures, example selections, and readable results.

Generated run directories and the virtual environment are excluded from Git. Preserve the run directories when collecting the final submission evidence.

A compact [tracked results snapshot](../results/2026-10-22/) is retained separately from the generated run directories.

## Subsequent clean-clone verification and fallback

On October 25, 2026, a new clone at clean commit `39d4bb5` installed directly
from the README and passed all eight tests. Its smoke run took 15.01 seconds,
and its full run took 1,031.21 seconds, with cached official checkpoints.
All 6,000 images, 12,000 predictions, 60,000 cosine values, and scientific
result tables reproduced exactly. The reduced 3,000-image fallback completed
in 52.34 seconds. These timings exclude dependency installation.

See [the complete reproduction record](REPRODUCIBILITY.md) and the
[tracked verification snapshot](../results/2026-10-25/README.md) for exact
commands, independent comparisons, environment differences, and provenance.
The original October 22 records above remain unchanged.
