# Does spatial arrangement affect CLIP's ability to count?

**Umran Jameel's CIS6930 project, Fall 2026**.
The code creates a controlled circle-counting dataset, evaluates frozen OpenAI
CLIP models, and produces tables and figures for two ablations: layout and size.

The [evaluated dataset](data/clip-counting-probe.zip) contains all 6,000 original
images and their labels. See [Dataset download and inspection](#dataset-download-and-inspection)
for extraction instructions.

**Validated locally on October 22, 2026:** installation, all 8 tests, the
20-image smoke pipeline, and the full experiment passed on an Apple M2. The full run
evaluated 6,000 images with both models in **13 minutes 48 seconds**. The smoke
run took 32.08 seconds, including its first checkpoint download.
See [the measured results](results/2026-10-22/README.md) and
[the validation record](docs/VALIDATION.md) for hardware, timings, and code revisions,
and [the data audit](docs/DATA_AUDIT.md) for checks on the actual 6,000-image dataset.

**Clean-clone verification completed October 25, 2026:** the README installation
and all eight tests passed in a new virtual environment. The repeated full run
took **17 minutes 11 seconds** and reproduced all 12,000 predictions, 60,000
cosine scores, and scientific result tables exactly. The smoke run took
**15.01 seconds**, and the 3,000-image fallback took **52.34 seconds**, using
cached official checkpoints on the same Apple M2 GPU.
See [the reproducibility record](docs/REPRODUCIBILITY.md) and
[the saved verification evidence](results/2026-10-25/README.md).

**Report prepared October 24, 2026:** [read the report PDF](output/pdf/jameel_report.pdf)
or edit its [LaTeX source](report/jameel_report.tex). It contains six pages of
main text plus references, the literature review, results, ablations, and
failure analysis. [Report build instructions](report/README.md) and
[source-reading notes](report/LITERATURE_NOTES.md) accompany it.
The report highlights a post hoc finding: ViT-L/14's layout effect changes from
negative to positive when true count one is excluded. The original main result
and all saved predictions remain unchanged.

**Presentation prepared November 29, 2026:** [open the slides PDF](output/pdf/jameel_slides.pdf).
It has 12 slides allocated 10 minutes.
The [pacing guide and editable source](slides/README.md) explain how to rehearse
and rebuild it from the saved evidence.

## What the experiment does

CLIP turns an image and text into numerical representations called embeddings.
For each generated image, we compare the image embedding with five caption
embeddings: `one circle`, `two circles`, `three circles`, `four circles`, and
`five circles`. The caption with the greatest cosine similarity supplies the
predicted count. All pretrained weights stay frozen: **there is no training**.

Every base example produces a matched group of four images:

| Condition | Positions | Sizes |
| --- | --- | --- |
| A: baseline | Fixed grid | Constant |
| B: layout ablation | Random | Constant |
| C: size ablation | Fixed grid | Variable |
| D: combined | Random | Variable |

The four images share the count, colors, and total geometric circle area.
A/C share positions, B/D share positions, A/B share radii, and C/D share radii.
Circles do not overlap or cross image boundaries. Colors vary independently of
count. At count one, area preservation makes A=C and B=D; this is intentional.
Pixel areas may differ slightly after drawing and antialiasing.

The full run generates `5 counts × 4 conditions × 100 examples × 3 seeds = 6,000`
images. Both ViT-B/32 and ViT-L/14 evaluate those same images. The two primary
comparisons are **B-A** and **C-A**, computed separately for each model and seed.
Uniform random prediction provides an analytic 20% reference.

Read [the experiment walkthrough](docs/EXPERIMENT.md) for explanations of the
concepts, controls, seed uncertainty, hypothesis, and limitations.

## Dataset download and inspection

Download [clip-counting-probe.zip](data/clip-counting-probe.zip) (19.5 MB) or
clone this repository to get it. Extract the ZIP with your file manager or run
this command from the repository root:

```bash
python3 -m zipfile -e data/clip-counting-probe.zip outputs/published_probe
```

The archive contains `dataset/images/`, `dataset/manifest.jsonl` with the
ground-truth counts and image hashes, `dataset/metadata.json` with the settings,
and a README and CC0 license notice. Image paths in the manifest are relative
to the extraction directory. Each PNG was verified against the October 22
evaluation manifest. The ZIP's SHA-256 is
`5fd2c3726bc8bddeae8b6674f180a5b9d5009bc40fad6f5eda75399635761c9f`.

You can inspect the pictures and labels after extracting the archive. The
reproduction command below generates the dataset again from the recorded
settings and downloads the official CLIP checkpoints on its first run.

## Installation

Use **Python 3.11**, Git, and an internet connection for package installation and
the initial checkpoint downloads. On macOS/Linux, start in this repository:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-build.txt
python -m pip install --no-build-isolation -r requirements.txt
```

Direct dependencies are pinned in `requirements.txt`, including the exact
[OpenAI CLIP source revision](https://github.com/openai/CLIP/tree/a1d071733d7111c9c014f024669f959182114e33).
The PyTorch/torchvision pair follows the
[official version pairing](https://pytorch.org/get-started/previous-versions/#v260).
The source code uses the official CLIP loader, tokenizer, and preprocessing.
The separate build-tool step is required because this CLIP revision imports
`pkg_resources` in its setup script. Disabling build isolation lets that script
use the pinned setuptools version instead of an incompatible newer build tool.

For Colab, use a Python 3.11 environment matching these pins and a GPU runtime;
copy or clone the repository, then install the requirements. Colab's preinstalled
packages are not assumed to match this environment. A local CPU can run the tiny
configuration, subject to the timing check below. Full-run CPU timing is unknown.

## Run the experiment

The **smoke command** runs the complete pipeline on 20 images with ViT-B/32:

```bash
python run.py --config configs/smoke.json
```

The measured smoke run took **32.08 seconds on the Apple M2 GPU**, meeting the
10-minute target and including its first checkpoint download. CPU timing has not
been measured. The first run downloads weights into `~/.cache/clip`; download
time depends on the connection and is included in the model-loading time.

The fresh-clone smoke run completed in 15.01 seconds with cached weights.
The reduced fallback below was also measured end to end: 52.34 seconds for
3,000 images, ViT-B/32, batch size 16, and all three dataset seeds on MPS.

The **headline reproduction command** generates the full dataset, evaluates both
models sequentially, and produces all analysis:

```bash
python run.py --config configs/full.json
```

Other explicit configurations:

```bash
# Reduced single-backbone experiment: 3,000 images, all three seeds.
python run.py --config configs/fallback.json

# Proposed alternative second backbone if ViT-L/14 is impractical.
python run.py --config configs/backbone_fallback.json
```

Device selection tries CUDA (NVIDIA), then MPS (Apple), then CPU. Choose a device
or a smaller batch explicitly if needed; overrides are saved in the run record:

```bash
python run.py --config configs/smoke.json --device cpu --batch-size 4 --output outputs/smoke_cpu
```

Every run requires a fresh or empty output directory. To repeat a run, choose a
new `--output` path, for example `outputs/full_repeat`. Existing experiments are
preserved. Completed model CSVs survive interruptions; partial model results end
in `.partial.csv` and are rejected by analysis. Automatic resume is not implemented;
use a fresh output directory after a failed run. Cached weights are reused.

The geometry and metric checks run without loading CLIP:

```bash
python -m unittest discover -s tests -v
```

Those tests use temporary fixtures to check pairing, geometry, reproducibility,
seed SD, paired differences, and saved-prediction validation. **All 8 tests passed.**

## Files to read

| File | Responsibility |
| --- | --- |
| `run.py` | Reads config, records provenance, calls the three stages |
| `generate.py` | Draws paired circles and saves geometry, labels, and hashes |
| `evaluate.py` | Validates data, loads frozen CLIP, saves every prediction and score |
| `analyze.py` | Validates saved predictions; computes metrics, plots, and example galleries |
| `common.py` | Configuration validation, JSON writing, checksums, shared names |
| `configs/` | Full, smoke, compute fallback, and backbone fallback settings |
| `tests/` | Scientific control and metric checks |

Comments explain why each scientific step is needed, including normalization,
caption selection, matched controls, and dataset seeds. Start with `run.py`, then
read the three stages in the order shown.

## Outputs after a successful run

The full configuration writes under `outputs/full/` (excluded from Git):

```text
config.json                     Resolved settings, including CLI overrides
run.json                        Status, code commit, configuration, timing, result
environment.txt                 Installed package names and versions
package_sources.json            Installed VCS/direct-URL package provenance
source/                         Source snapshot, hashes in run.json, local Git diff
dataset/images/                 Generated PNGs
dataset/manifest.jsonl          Per-image labels, pairing, geometry, colors, hashes
dataset/metadata.json            Generator settings and manifest checksum
dataset/README.md                Data schema, controls, and limitations
dataset/LICENSE-CC0.txt          Generated data license notice
predictions/*.csv               Per-image predictions and all five cosine scores
predictions/*.metadata.json     Device/hardware, checkpoint hash, progress, timing
analysis/results.md             Readable result and ablation tables
analysis/summary.json           Machine-readable headline metrics
analysis/*.csv                  Per-seed/count accuracy, effects, confusion counts, examples
analysis/*.png                  Accuracy, confusion, per-count plots, example galleries
analysis/*.pdf                  Vector accuracy and confusion figures for a report
analysis/status.json            Analysis completion status
```

CSV accuracies and effects are fractions. Multiply by 100 for accuracy percentages
or effect sizes in percentage points. Error bars represent **sample SD across
dataset seeds**, not a confidence interval. A one-seed smoke result reports SD
as unavailable. Confusion rows are true counts and columns are predictions.

Regenerate analysis from saved predictions without loading CLIP:

```bash
python analyze.py outputs/full
```

This overwrites analysis artifacts in that run directory. It checks that every
configured model has complete predictions matching the dataset and configuration.
Read the example-selection rule in `analysis/results.md` before using galleries
in a report. Do not infer general counting ability from this synthetic probe.

## Provenance, licensing, and final submission

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for upstream attribution and an accurate
AI assistance declaration. Project code uses MIT; synthetic images and labels
use CC0. Third-party libraries and weights retain their own terms.

The original probe dataset is versioned in [the dataset ZIP](data/clip-counting-probe.zip).
The [results snapshot](results/2026-10-22/README.md) contains the corresponding
per-image scores and run records. Local run directories and model checkpoints
are kept outside Git.

The [submission checklist](docs/SUBMISSION_CHECKLIST.md) tracks the remaining
course deliverables. The report, clean-clone verification, and reduced fallback
are complete. Publish the repository with grader access and submit its URL and
the report PDF on Canvas.
