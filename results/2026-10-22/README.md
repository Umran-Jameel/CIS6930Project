# First full counting-probe run

Completed locally on October 22, 2026 (America/New_York), on an Apple M2 GPU
with 24 GB unified memory. The full pipeline took **827.70 seconds
(13 minutes 47.70 seconds)**, including the first ViT-L/14 checkpoint download.
It evaluated 6,000 images with each of two frozen models: **12,000 predictions**.

| Model | Baseline A accuracy (%) | Layout B-A (percentage points) | Size C-A (percentage points) |
| --- | ---: | ---: | ---: |
| ViT-B/32 | 43.60 +/- 1.56 | -18.53 +/- 1.45 | -6.20 +/- 1.56 |
| ViT-L/14 | 46.07 +/- 1.10 | -6.60 +/- 3.67 | -1.00 +/- 0.20 |

Values are means +/- sample SD across dataset seeds 17, 29, and 43. Both primary
effects are negative in every seed for both models. These results support the
predicted direction on this synthetic probe; they do not establish statistical
significance or counting ability on other image types. The combined condition is
not always worse than both individual manipulations. See the
[complete result tables](analysis/results.md), [validation record](../../docs/VALIDATION.md),
and [data audit](../../docs/DATA_AUDIT.md) for context.

![Accuracy by model and condition](analysis/accuracy.png)

## Provenance

- Original generation, inference, and analysis ran from clean commit
  `db008dd4432f729627a7471753805b51460be101`. `run.json` retains that original
  code version, source hashes, timings, and resolved configuration.
- The exported confusion plots were subsequently corrected to include clipped
  axis labels. Analysis was regenerated with commit `9fdb208` from the same
  predictions, with identical numeric summary hashes. `analysis/status.json`
  identifies the rendering source by SHA-256. The original inference was not
  repeated for this presentation-only change.
- Model metadata records actual hardware, official checkpoint hashes, captions,
  inference settings, and completion status. Package versions and the installed
  CLIP VCS revision are preserved in the environment files.
- The dataset manifest checksum is
  `ed51dac36edb93f6b05803390d3ff1592c6df7fb0a57e416feb878435c49079a`.
- `SHA256SUMS` identifies every file in this compact snapshot except itself.

## Contents and reproduction

The compressed files in `predictions/` contain every per-image prediction and
all five cosine scores. `dataset/manifest.jsonl.gz` contains labels, pairing,
geometry, colors, and original PNG checksums. Read them using `gzip.open(path,
"rt")` in Python or a standard gzip tool. Their `image_path` values are relative
to the original run directory.

`analysis/` contains the complete numeric tables, selected-example index, summary,
and principal PNG/PDF figures. The original PNG dataset, example galleries,
source snapshot, and complete run directory remain under `outputs/full/` locally.
Model checkpoints remain in the configured cache. Those larger assets are not
part of this compact snapshot.

Reproduce the full pipeline from the repository root after following the README's
installation steps:

```bash
.venv/bin/python run.py --config configs/full.json --output outputs/full_repeat
```

Exact results can depend on hardware and package versions; the saved records
identify the environment used here. Code and data licensing are described in the
repository's `LICENSE` and `DATA_LICENSE.md`.
