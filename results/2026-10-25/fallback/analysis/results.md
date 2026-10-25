# Results from this run

All accuracies are percentages. +/- denotes sample SD across dataset seeds.
One seed has no estimated SD. These are frozen-model evaluation seeds, not training seeds.

| Model | Condition | Seeds | Accuracy (%) |
| --- | --- | --- | --- |
| ViT-B/32 | A (Grid, constant) | 3 | 42.80 +/- 1.39 |
| ViT-B/32 | B (Random, constant) | 3 | 24.40 +/- 0.40 |
| ViT-B/32 | C (Grid, variable) | 3 | 36.53 +/- 0.83 |
| ViT-B/32 | D (Random, variable) | 3 | 25.87 +/- 0.92 |

Uniform random prediction has expected accuracy 20% on five balanced classes.

| Model | Comparison | Mean +/- SD (percentage points) | Negative in every seed? |
| --- | --- | --- | --- |
| ViT-B/32 | layout_B_minus_A | -18.40 +/- 1.06 | True |
| ViT-B/32 | size_C_minus_A | -6.27 +/- 1.01 | True |
| ViT-B/32 | combined_D_minus_A | -16.93 +/- 2.31 | True |
| ViT-B/32 | interaction_D_minus_B_minus_C_plus_A | 7.73 +/- 0.61 | False |

Primary comparisons are B-A (layout) and C-A (size). SD is computed on the paired
per-seed differences, not by combining the two conditions' SDs. The interaction is
D-B-C+A; it is exploratory. For B-A, C-A, and D-A, negative values mean lower
accuracy than A. A negative interaction means the combined effect is more negative
than the sum of the separate layout and size effects.

Inspect per_seed.csv and the primary effects before interpreting the hypothesis.
A negative mean alone does not establish a consistent effect or statistical significance.
For count one, preserving total circle area makes the size manipulation identical.
Continuous circle area is controlled; rasterized pixel areas can differ slightly.
The conclusions apply to this synthetic circle probe, not all visual counting tasks.

Confusion CSVs contain counts; heatmaps show row percentages, pooled across dataset seeds.
examples.csv and the galleries select examples deterministically by ID within each
model/condition/count/correctness group. They illustrate errors rather than estimate their frequency.
