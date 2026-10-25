# Course report

The completed writing package is [the report PDF](../output/pdf/jameel_report.pdf):
**six pages of main text plus one page of references**, in two-column CVPR
style. It contains every required report section, 14 research-paper references
plus the official CLIP implementation, three tables, four figures, a
contribution table, and an explicit AI-assistance declaration.

Prepared October 24, 2026, from the original October 22 experiment. The report
is ready for the author's review; it does not claim that the author has already
independently read the papers or verified every function. Clean-clone reproduction and the
reduced fallback were verified on October 25, 2026; see
[the reproducibility record](../docs/REPRODUCIBILITY.md).
Repository publication/access, personal review, and submission remain separate
finalization tasks.

## Files to edit and inspect

- `jameel_report.tex`: report text, equations, captions, and document structure.
- `references.bib`: verified citation metadata with clickable primary-source links.
- `LITERATURE_NOTES.md`: what was read, why each source is relevant, and limits on its use.
- `prepare_report.py`: generates report figures/tables and checks saved evidence.
- `evidence.json`: primary and secondary seed values, per-count summaries,
  baseline confusion counts, example IDs/scores, and report audit results.
- `secondary_per_seed.csv`: the explicitly post hoc counts-2–5 calculation.
- `tables/` and `figures/`: generated assets used by LaTeX; PDFs retain vector
  chart labels, and PNGs provide convenient previews.
- `VALIDATION.md`: report-specific checks and scope.

## Rebuild report evidence

From the repository root, using the existing project environment:

```bash
.venv/bin/python report/prepare_report.py
```

This reads the tracked `results/2026-10-22/` snapshot, verifies its checksums,
checks all 12,000 saved score/label decisions, and independently reproduces the
main summary. It also reconstructs 600 sampled images from saved geometry,
verifies their original PNG hashes, checks visible component counts, and
recomputes the area statistics quoted in the report. It does not load CLIP,
download model weights, or run new inference.

Use the recorded Python/Pillow versions for exact PNG-byte comparison. The
report illustrations are rendered with the original generator and verified
against the evaluated images; they are not AI-generated replacements.

The counts-2–5 calculation filters **true counts only**. All five original
caption candidates and predictions remain unchanged. This descriptive slice
was added after seeing the results, and is labeled post hoc in the report.
It does not replace the planned five-count analysis.

## Compile the PDF

Compilation uses LaTeX separately from the model environment. The supplied
source is a multi-file project because it includes a bibliography, template,
tables, and figures. It was compiled with
[Tectonic 0.17.0](https://github.com/tectonic-typesetting/tectonic/releases/tag/tectonic%400.17.0).
Once Tectonic is available on your PATH:

```bash
cd report
tectonic --outdir ../output/pdf jameel_report.tex
```

Tectonic downloads its required TeX packages on first use. The local tool used
during authoring is under ignored `tmp/pdfs/tools/`; it is not a repository
dependency or a file the grader needs to run the experiments. The complete
source can also be used with a normal LaTeX/BibTeX installation or uploaded as
a folder to a LaTeX editor.

After edits, check that the main content remains within 4–6 pages, every figure
is legible, every citation resolves, and numeric claims still match the evidence.
The main report ends before the explicit reference-page break.

## Template and result provenance

`cvpr.sty`, `ieeenat_fullname.bst`, and `CVPR_TEMPLATE_README.md` are unmodified
files from the [official CVPR author kit](https://github.com/cvpr-org/author-kit/tree/291758547e923160eb4d37079b7b9f0dfce82355),
revision `291758547e923160eb4d37079b7b9f0dfce82355`.
Their upstream authorship is retained; they are not original project code.
The source enables page numbers and T1 font encoding and uses the template's
10-point, two-column layout without changing its margins.

Generation/inference provenance remains project commit `db008dd`; the earlier
plot-export correction remains `9fdb208`. This report adds presentation assets
and a disclosed descriptive analysis without changing that archived run.
The original snapshot and its `SHA256SUMS` file are preserved.
