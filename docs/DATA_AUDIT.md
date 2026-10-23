# Full dataset audit

Audited on October 22, 2026, using the repository's `.venv` (Python 3.11.12,
Pillow 11.1.0). This audit read the actual `outputs/full/dataset` artifacts used
for model evaluation; it did not regenerate or modify them.

Manifest SHA-256 (`outputs/full/dataset/manifest.jsonl`):

```text
ed51dac36edb93f6b05803390d3ff1592c6df7fb0a57e416feb878435c49079a
```

## Checks and results

- **Completeness:** 6,000 images in 1,500 matched groups. All 60 combinations of
  dataset seed (17, 29, 43), count (1–5), and condition (A–D) contain exactly
  100 images. Image IDs are unique; every group contains all four conditions.
- **Saved images:** recomputed SHA-256 matches every image's manifest entry.
  Every image decodes as a 224 × 224 RGB PNG.
- **Matched controls:** A/C centers, B/D centers, A/B radii, and C/D radii match
  exactly. Colors match within each group and across counts for the same
  seed/example index, so the color distribution is independent of count.
- **Geometry:** all recorded circles lie inside the image and satisfy the
  configured 4-pixel separation. The smallest measured circle-to-circle gap is
  **4.027910 pixels**; the smallest distance from a circle edge to an image
  boundary is **0.014223 pixels**.
- **Continuous area:** recomputed `π × sum(radius²)` matches
  `π × count × 16²` in every image, with maximum relative error
  **4.24 × 10⁻¹⁶** (floating-point roundoff).
- **Visible counts:** a separate image-level check found exactly the labeled
  number of connected foreground regions in **600 of 600 sampled images**.
  The sample uses indices 0, 10, …, 90 for every seed/count/condition. Foreground
  coverage was estimated from saved RGB pixels and their recorded foreground
  and background colors, thresholded at 50%, then counted with a four-neighbor
  flood fill. This check uses the rendered images rather than circle metadata.

## Raster area

Circle edges fall between pixels, so equal continuous areas do not imply equal
pixel counts. The generator records foreground pixels using a 50% coverage
threshold before coloring. For each image, the relative raster error below is
`(foreground_pixels − target_area) / target_area`.

| Measure | Observed value |
| --- | ---: |
| Mean raster error, all images | +1.3536% |
| Minimum / maximum raster error | −0.4038% / +3.4507% |
| Mean raster error, A / B / C / D | +1.3369% / +1.2736% / +1.4216% / +1.3824% |
| Mean within-group raster spread | 0.5924% |
| Maximum within-group raster spread | 2.3003% |

Within-group spread is `(largest_pixel_area − smallest_pixel_area) / target_area`
across A–D. These measurements support an exact continuous-area control and an
approximate raster-area control; they do not support claiming exact pixel-area
matching.

## Duplicates and interpretation limits

There are **5,398 distinct image hashes** among the 6,000 images. Count one
necessarily produces 600 duplicate pairs: A=C and B=D in every count-one group,
because a single circle cannot change size while preserving its area. Two
additional B/D pairs rasterize identically because their sampled variable radii
are nearly equal to the constant radius:

- `seed17_count2_example0048`: variable radii approximately 16.0006 and 15.9994.
- `seed29_count2_example0027`: variable radii approximately 16.0276 and 15.9723.

These were retained as outcomes of the specified random sampling protocol.
Total foreground area still increases with count, and fixed layouts give each
count a repeated spatial pattern. Results therefore measure sensitivity to
these layout/size changes on this synthetic dataset; they cannot establish that
CLIP counts objects independently of area or spatial-pattern cues.
