# Understanding the CLIP counting experiment

**Execution status:** installation, automated checks, the smoke run, and the full
two-model experiment passed. See [the validation record](VALIDATION.md)
for completed runs and measured timings, and [the dataset audit](DATA_AUDIT.md)
for the actual image checks, and [the results snapshot](../results/2026-10-22/README.md)
for measured findings. This document describes the prespecified design;
its proposal estimates and fallback targets are distinct from measured runtimes.

This plan follows `jameel_proposal.pdf`. The course requirements come from `CIS6930_Project_Guidelines (1).pdf` and its companion slides. Those documents describe the proposed experiment and grading requirements; they do not establish that a run has happened or that proposal approval has been received.

## The question

Does CLIP's accuracy at choosing a circle count decrease when the circles have random positions or different sizes, compared with a fixed grid of equal-size circles?

The hypothesis predicts lower accuracy for each manipulation. A negative result is useful: if either manipulation does not consistently lower accuracy across the dataset seeds, the full hypothesis is unsupported by this probe. We must report the measured direction even if it contradicts the prediction.

The contribution is a new controlled evaluation. We use the existing model and its official preprocessing rather than implement the counting-aware training method in the primary paper.

## What CLIP does here

CLIP contains an **image encoder** and a **text encoder**. An encoder turns an input into a list of numbers, called an **embedding**. CLIP was pretrained so that matching images and captions tend to have compatible embeddings.

For each image, this project compares exactly five captions:

| Count label | Caption |
| --- | --- |
| 1 | `one circle` |
| 2 | `two circles` |
| 3 | `three circles` |
| 4 | `four circles` |
| 5 | `five circles` |

The steps are:

1. Apply the preprocessing returned by the official CLIP model loader. The same procedure is used for all conditions within a model.
2. Encode the image and captions. The five text embeddings can be computed once and reused for that model.
3. Divide each embedding by its length. This makes it a unit vector, so its direction determines the comparison.
4. Take the dot product of the image vector with each text vector. For unit vectors, this is cosine similarity.
5. Choose the caption with the largest similarity. Its associated count is the prediction.

In symbols, for image embedding `v` and caption embedding `t_k`, the score is:

```text
score(k) = (v / ||v||) dot (t_k / ||t_k||)
prediction = count label with the largest score
```

The similarities are comparison scores, not calibrated probabilities that a count is correct. Choosing the best of these five captions also does not prove that CLIP has an explicit counting procedure inside it.

**Frozen** means the pretrained model weights are never updated. There is no new loss, optimizer, training loop, or training split. CLIP's original training used a symmetric contrastive cross-entropy objective: matching image-text pairs should score higher than mismatched pairs. Here we only use the pretrained encoders to make predictions. We evaluate `ViT-B/32` and `ViT-L/14` sequentially so both need not occupy device memory together.

## The paired dataset

Each base example has a known count, a dataset seed, an example index, a foreground/background color pair, and circle geometry. The generator produces four related images:

| Condition | Positions | Circle sizes | Purpose |
| --- | --- | --- | --- |
| A | Fixed grid | Equal | Baseline |
| B | Random | Equal | Layout ablation |
| C | Fixed grid | Variable | Size ablation |
| D | Random | Variable | Combined manipulation |

An **ablation** is a controlled comparison that changes one intended factor. The primary comparisons are B minus A for layout and C minus A for size. D helps inspect their combined effect.

Pairing matters. The four images share the count, colors, and intended total circle area. A and C share grid positions; B and D share random positions. A and B use the same equal radii; C and D use the same variable radii. A difference between a pair should therefore reflect its intended manipulation rather than a new color or unrelated redraw.

The images are 224 by 224 pixels. Circles must remain inside the image and must not overlap. The generator provides labels directly, so no human annotator or external dataset is required. Colors vary across examples using a distribution independent of count and are reused within each A-D group. This adds variation to the grid baseline without intentionally making color a count cue. The geometry of a fixed grid can itself provide an arrangement cue; the conclusions therefore concern these specified layouts.

The supplied full configuration uses dataset seeds `17`, `29`, and `43`, a baseline radius of 16 pixels, at least 4 pixels between circle boundaries, and drawing at four times the image resolution before downsampling. Variable-size sampling draws weights from `[0.65, 1.35]` and then rescales them to preserve area; this interval describes the **weights before normalization**, not a hard interval for final radius-to-baseline ratios. Foreground RGB channels are sampled from integers 20-160 and background channels from 225-255. For a given seed and example index, the same color pair is used across all five counts as well as all four conditions.

Fixed centers use a 3 by 3 grid with axis coordinates at 25%, 50%, and 75% of
the image width or height. One circle uses the center; two use the left and right
middle positions; three fill the middle row; four use the corners; five use the
corners and center. These templates are fixed across examples and seeds.

### Preserving area does not mean preserving each radius

For equal radius `r` and count `n`, the total geometric circle area is `n * pi * r^2`. For variable radii `r_1` through `r_n`, the generator preserves:

```text
r_1^2 + ... + r_n^2 = n * r^2
```

Some circles become larger and others smaller while the sum of their geometric areas stays the same. This reduces a simple area confound within each pair. It does **not** hold area constant across different counts, so it does not remove every possible shortcut for distinguishing counts.

For **count 1**, preserving total area forces the only circle to keep the same radius. The size manipulation cannot change that example: A and C coincide, as do B and D. Keep count 1 in the prespecified main result, and explain this when reading the per-count results. An additional counts-2-through-5 analysis would need to be labeled as secondary rather than silently replacing the main result.

The area equality is geometric. Drawing circles onto a pixel grid and applying antialiasing can produce slightly different rasterized foreground areas. Do not claim that the final PNGs contain exactly the same number of foreground pixels. Metadata and visual checks should be used to assess this limitation before interpreting a small effect.

## Dataset sizes and run modes

| Configuration | Samples per count, condition, and seed | Seeds | Images | Models |
| --- | ---: | ---: | ---: | --- |
| `configs/full.json` | 100 | 3 | 6,000 | ViT-B/32, ViT-L/14 |
| `configs/fallback.json` | 50 | 3 | 3,000 | ViT-B/32 |
| `configs/smoke.json` | 1 | 1 | 20 | ViT-B/32 |
| `configs/backbone_fallback.json` | 100 | 3 | 6,000 | ViT-B/32, ViT-B/16 |

The full image count is `5 counts * 4 conditions * 100 samples * 3 seeds = 6,000`. Each of the two models evaluates the same 6,000 images, giving **12,000 image-model predictions**, not 12,000 distinct images. There are 1,500 matched A-D groups in the full dataset.

The smoke configuration checks the complete path on a tiny dataset. Its accuracy is not evidence for the research question, and its single seed cannot estimate seed variability. The smoke pipeline completed in 32.08 seconds on an Apple M2 GPU, including its first model download. The October 25 clean-clone smoke run took 15.01 seconds with cached weights. The separate 3,000-image fallback completed in 52.34 seconds on the Apple M2 GPU, below its two-hour target; see [the reproducibility record](REPRODUCIBILITY.md). Initial weight downloads can add substantial setup time.

The separate backbone-fallback configuration is available for the proposal's dated ViT-L/14 reliability decision. It is an explicit alternative study configuration, not an automatic retry after a failure.

The entry points are:

```bash
python run.py --config configs/smoke.json
python run.py --config configs/full.json
python run.py --config configs/fallback.json
python analyze.py outputs/full
```

Use the README for installation and the supported `--device`, `--batch-size`, and `--output` overrides. Record any overrides with the run. A run directory should preserve its resolved configuration, dataset metadata, predictions, hardware/device information, dependency versions, seed settings, code commit, and analysis artifacts. Model downloads and generated results belong outside Git.

## Reading the metrics

- **Top-1 accuracy:** correct predicted counts divided by all evaluated images in that group.
- **Per-count accuracy:** the same calculation separately for true counts 1 through 5.
- **Confusion matrix:** a 5 by 5 table whose rows are true counts and columns are predicted counts. Diagonal entries are correct; off-diagonal entries show which counts are confused.
- **Uniform-random baseline:** choosing one of five labels uniformly has expected accuracy `1 / 5 = 20%`. This is an analytic reference, not a measured model result.
- **Condition A baselines:** report each frozen CLIP backbone on the baseline images. Evaluate every condition with that model's same official preprocessing and caption set.

Compute accuracy separately for each model, condition, and seed before summarizing across seeds. Report the arithmetic mean and **sample standard deviation** (`ddof=1`) across the three dataset seeds. With fewer than two seeds, standard deviation is undefined; do not present zero as evidence of no variability.

For the main effects, first compute paired seed-level differences:

```text
layout effect for seed s = accuracy(B, s) - accuracy(A, s)
size effect for seed s   = accuracy(C, s) - accuracy(A, s)
```

Then summarize those differences across seeds. A negative difference supports the predicted direction for that seed; a positive difference contradicts it. A difference of `-0.05` is a reduction of **5 percentage points**. It is not automatically a 5% relative reduction.

The analysis also reports D-A and the exploratory interaction `D-B-C+A`, calculated from seed-level accuracies. The interaction asks whether the combined change equals the sum of the two individual changes on the accuracy scale. A negative interaction means the combined effect is more negative than that sum; it does not by itself mean D has lower accuracy than A. These supplementary comparisons do not replace the two primary tests.

These seeds create different synthetic datasets; they do not train three different models. Their spread measures sensitivity to these dataset realizations, not training uncertainty. Three seeds and their standard deviation also do not establish statistical significance or a confidence interval. Do not treat paired A-D images or the two predictions on the same image as independent datasets.

## Limits and failure analysis

Inspect representative mistakes across counts, models, and conditions. Keep the saved source image, correct count, predicted count, and five scores together so a visual example can be traced back to its run. Describe how examples were chosen; a few striking mistakes do not describe the entire dataset.

Possible limitations to consider after the run include synthetic circles differing from CLIP's pretraining images, the fixed caption wording, color/contrast choices, arrangement cues, rasterized area differences, and near-chance performance leaving little room for an ablation to lower accuracy. These are questions to investigate, not explanations already established by results.

There is no training/test split because no model is trained. Nevertheless, inspecting final results and then selecting better colors, captions, or geometry would tune the probe to those results. Any design revision must be documented and followed by fresh evaluation seeds. Keep pilot and final artifacts separate. The conclusions apply to this controlled circle dataset and these checkpoints; they do not establish general counting ability on photographs or every vision-language model.

## Milestones and manual fallback decisions

These dates are the proposal's plan, not a record of completed work.

| Dates in 2026 | Proposed milestone |
| --- | --- |
| October 12-16 | Set up repository after approval; pin dependencies; verify generator. |
| October 19-23 | Run smoke test and ViT-B/32 baseline; measure runtime. |
| October 26-30 | Evaluate both models on all three seeds; save configurations and scores. |
| November 2-6 | Analyze layout and size ablations, confusion matrices, and failures. |
| November 9-13 | Reproduce results; prepare slides and Q&A; target November 13 slot. |

The proposal estimates `(94 batches * 1 second/batch / 3,600) * 2 models = 0.052 GPU-hours`, based on batch size 64 and 6,000 images per model. This is an unmeasured planning estimate and excludes setup, downloads, generation, analysis, and other overhead. Measure actual runtime before repeating it as a performance claim.

The proposal names two decision triggers:

- If ViT-B/32 baseline accuracy is at most 30% by **October 23**, pilot more distinctive colored shapes, check object recognition, and report the original probe's domain limitation.
- If ViT-L/14 is unreliable by **October 30**, consider ViT-B/16 as the second backbone.

These require an explicit, documented research decision. The program must not silently change the dataset, switch backbones, or present fallback results as if they came from the original full configuration. Preserve original results, record why the plan changed, use fresh seeds for a revised probe, and follow the course's topic-change approval rules where applicable.

## Starting literature from the proposal

These are references named in the supplied proposal; the repository does not claim that reading or verification has been completed. Read the papers before citing their detailed findings. The graduate final-report requirement is broader than this starting list; see [the submission checklist](SUBMISSION_CHECKLIST.md).

1. Paiss et al., *Teaching CLIP to Count to Ten*, ICCV 2023. Primary paper. [Paper](https://openaccess.thecvf.com/content/ICCV2023/html/Paiss_Teaching_CLIP_to_Count_to_Ten_ICCV_2023_paper.html).
2. Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021. CLIP background. [Paper](https://proceedings.mlr.press/v139/radford21a.html).
3. Yuksekgonul et al., *When and Why Vision-Language Models Behave like Bags-of-Words, and What to Do About It?*, ICLR 2023. Compositionality background. [Preprint](https://arxiv.org/abs/2210.01936).
4. Thrush et al., *Winoground: Probing Vision and Language Models for Visio-Linguistic Compositionality*, CVPR 2022. Controlled evaluation background. [Paper](https://openaccess.thecvf.com/content/CVPR2022/html/Thrush_Winoground_Probing_Vision_and_Language_Models_for_Visio-Linguistic_Compositionality_CVPR_2022_paper.html).
5. OpenAI, *CLIP official implementation and pretrained checkpoints*. The dependency must identify an exact upstream commit. [Repository](https://github.com/openai/CLIP).
