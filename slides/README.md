# Ten-minute presentation

The submission file is [jameel_slides.pdf](../output/pdf/jameel_slides.pdf), a
16:9 PDF with **12 slides allocated 10 minutes**. Finish the timed talk at slide 12.
These allocations are a rehearsal target; actual speaking time needs practice.

## Pacing and rehearsal outline

This is an outline for preparation. The course guidelines prohibit notes/scripts
during the presentation and AI assistance during live Q&A. Learn the reasoning
and practice explaining it independently.

| Slide | Time | Finish by | Main point to explain |
| --- | ---: | ---: | --- |
| 1. Can CLIP count when the picture changes? | 0:20 | 0:20 | Introduce the question and the synthetic circle-counting probe. |
| 2. Does changing geometry lower counting accuracy? | 0:40 | 1:00 | Counting limitations are known; this project tests a specific geometry hypothesis with frozen models. |
| 3. CLIP ranks five captions for each image | 1:05 | 2:05 | Image/text encoders create vectors; normalized dot products rank five captions without training. |
| 4. Four matched images separate layout and size | 1:05 | 3:10 | Explain A-D, what stays matched, and why B-A and C-A answer different questions. |
| 5. 6,000 images and three dataset seeds | 0:45 | 3:55 | Explain the dataset arithmetic, two checkpoints, accuracy, and the 20% random reference. |
| 6. Moving the circles can change the winning caption | 0:50 | 4:45 | Walk through two actual evaluated pairs without treating examples as an error-rate estimate. |
| 7. Both models lose accuracy under the manipulations | 1:00 | 5:45 | Read the aggregate results and define the sample SD across generated datasets. |
| 8. Moving circles hurt more than mixing sizes | 0:55 | 6:40 | Compare the accuracy drops and use the B/32 example to explain percentage points. |
| 9. Moving circles hurt each model on different counts | 1:00 | 7:40 | Walk through the two large drops and point out where moving circles helped. |
| 10. One-circle pictures drove L/14's overall drop | 1:05 | 8:45 | Explain how the one-circle pictures pulled down the overall average. Identify counts 2 to 5 as a follow-up. |
| 11. What this circle test can tell us | 0:45 | 9:30 | Explain the clues CLIP might use, what the test covers, and how to test one-circle placement next. |
| 12. What we learned about CLIP's counting | 0:30 | 10:00 | State the three takeaways and invite questions. |

For questions about execution and fallback timing, see the
[reproducibility record](../docs/REPRODUCIBILITY.md). The
[report source](../report/jameel_report.tex) and
[contribution record](../CONTRIBUTIONS.md) cover references and AI assistance.

## Terms to understand before presenting

- **Frozen:** the pretrained model weights stay unchanged. There is no new
  optimizer, loss, or training loop in this project.
- **Embedding:** the numeric vector an encoder produces for an image or text.
  Dividing by its length makes it a unit vector; the dot product of two unit
  vectors equals their cosine similarity.
- **Checkpoint:** saved pretrained model weights. ViT-B/32 and ViT-L/14 are two
  different CLIP vision-transformer checkpoints, not two training seeds.
- **Ablation:** a controlled change used to examine an experimental factor.
  Here B-A changes layout and C-A changes radii while matching the other controls.
- **Percentage points (pp):** a subtraction of percentages. For example,
  43.60% to 25.07% is a drop of 18.53 pp.
- **Sample SD:** variation across the three dataset seeds. For an effect, first
  subtract matched conditions within each seed, then calculate the SD of those
  three differences. It is not a confidence interval or a significance test.
- **Post hoc:** an analysis chosen after examining results. Excluding count one
  helps interpret L/14's aggregate result; it does not replace the prespecified
  five-count comparison. All five captions remain candidates in that slice.

See [the experiment walkthrough](../docs/EXPERIMENT.md) and the
[report](../output/pdf/jameel_report.pdf) for the full scientific explanation.

## Evidence and editing

The editable source is [build_slides.py](build_slides.py). It uses saved evidence;
it does not run models. It verifies the original archive's checksums, reads
`results/2026-10-22/analysis/summary.csv`, `effects_summary.csv`, and
`per_count.csv`, and uses `report/evidence.json` for the documented post hoc slice.
The five mechanism-example scores come from the archived per-image predictions.

The ten PNGs in `assets/` are original evaluated images, not reconstructed
illustrations. Each is checked against the archived dataset manifest's SHA-256
hash. Selected IDs and records, displayed text, pacing, statistics, source hashes,
and the final PDF fingerprint are saved in
[slide_content.json](slide_content.json).

The PDF contains vector text and charts with embedded fonts. ReportLab is an
optional authoring dependency, kept separate from model-experiment requirements:

```bash
python -m pip install -r slides/requirements.txt
python slides/build_slides.py
```

Run from the repository root. The builder uses the experiment environment's
Matplotlib DejaVu fonts when available, otherwise ReportLab's bundled Vera fonts.
A font change can change the PDF fingerprint and line wrapping; check the
rendered pages after rebuilding. The checked-in assets allow rebuilding without
regenerating the dataset or downloading checkpoints.

## Preparation checks completed November 29, 2026

The original deck was rendered and visually inspected. An independent delegated
audit checked 70 numeric/provenance comparisons, including the selected image
hashes, example scores, effect calculations, and 600-second allocation. The
final version says 6,000 **generated** images: intentional matching controls
mean not every image record has a distinct PNG hash. Per-count SD bars are
available in the [archived results](../results/2026-10-22/README.md). The
presentation uses direct comparisons on slides 8-10. The archive and the
[report evidence](../report/evidence.json) retain the detailed results.

No new model inference or changes to the scientific results were made to create
the slides. Personal rehearsal, understanding, and Canvas submission remain
the author's responsibility; see the
[submission checklist](../docs/SUBMISSION_CHECKLIST.md).
