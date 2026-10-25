# Report validation

Report preparation completed October 24, 2026. These checks concern the report
and its evidence. A subsequent clean-clone reproduction and reduced fallback
completed on October 25, 2026; see [the measured record](../docs/REPRODUCIBILITY.md).
Publication and independent student review are not established by these checks.

- All archived snapshot checksums pass before report evidence is computed.
- The report builder validates all 12,000 saved argmax decisions and correctness
  labels and independently reproduces the committed main accuracy means/SD.
- An independent read-only review passed 143 comparisons of report evidence
  against saved predictions, including primary and post hoc seed accuracies,
  per-count means, baseline confusion matrices, and all selected example rows.
- Report tables retain percentages for accuracy and percentage points for
  paired differences. SD is sample SD over three dataset seeds.
- The additional image check reproduced all 600 sampled PNG hashes and visible
  connected-component counts, and reproduced the reported continuous/raster
  area statistics. The exact results are in `evidence.json`.
- Separate primary-source reviews checked both groups of seven research papers.
  Titles, authors, venues, and supported claims were verified. The reading
  notes distinguish these AI-assisted checks from the author's own reading.
- The counts-2–5 analysis is explicitly post hoc, retains five caption
  candidates, and does not replace the original result. Its L/14 layout
  reversal and the single-circle contribution are discussed in the abstract,
  ablations, limitations, and conclusion.
- The PDF compiles with Tectonic 0.17.0. The final document has six content
  pages and one reference page, resolved citations, and no overfull-box warnings.
- Every rendered page was visually inspected for text, math, table, figure,
  citation, and page-number placement. Figure plots use actual saved
  predictions; the circle illustrations reproduce original PNG bytes.

No model training, new model inference, prompt tuning, or changes to the
original result snapshot were performed during report preparation.
A later fresh-clone run reproduced all original scores and report statistics
exactly, and its report-asset builder passed. The reduced fallback completed in
52.34 seconds. The report's provenance text and PDF were updated accordingly;
the original result tables and figures were preserved. Public hosting, student
review, and final submission remain to be completed separately.
