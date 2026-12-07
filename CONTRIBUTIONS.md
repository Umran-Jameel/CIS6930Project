# Provenance and AI assistance

Project author: **Umran Jameel**, CIS6930, Fall 2026.

The base dependency is [OpenAI CLIP](https://github.com/openai/CLIP), pinned to
[`a1d071733d7111c9c014f024669f959182114e33`](https://github.com/openai/CLIP/tree/a1d071733d7111c9c014f024669f959182114e33)
in `requirements.txt`. This repository imports that package; it is not a fork of
CLIP and does not copy or modify its model implementation. The official loader,
tokenizer, image transforms, and pretrained weights remain unchanged.

| Component | Origin | Project changes / contribution |
| --- | --- | --- |
| Image and text encoders | OpenAI CLIP at the commit above | Frozen pretrained inference; no training or new loss |
| Tokenization and preprocessing | Same OpenAI CLIP revision | Uses the official tokenizer and model-specific transforms |
| Synthetic probe | Project-specific design in the submitted proposal | Paired layout/size manipulations, area control, colors, automatic labels |
| Evaluation harness | New project code, AI-assisted | Five fixed caption candidates, cosine scores and per-image predictions |
| Analysis | New project code, AI-assisted | Per-seed metrics, paired condition deltas, sample SD, figures and examples |
| Reproduction and documentation | New project code and text, AI-assisted | Configurations, run provenance, smoke/fallback commands, explanations |
| Final report and literature review | New project text and analysis, AI-assisted | Primary-source research, scientific interpretation, count-specific failure analysis, post hoc counts-2–5 slice, tables and figures |
| Presentation | New project slides and build source, AI-assisted | Ten-minute narrative, evidence-backed charts and evaluated-image examples, pacing outline, PDF layout and verification |
| Report typesetting template | Official CVPR author kit, revision recorded in `report/README.md` | Upstream style files used for the course report; report text and figures are project-specific |

The scientific contribution is the controlled synthetic probe and its evaluation
protocol. Comparing checkpoint sizes alone is not claimed as an original method.
The primary paper's counting-aware training method is not reproduced here.

## AI tool declaration

ChatGPT helped scope the question, design the experiment, and draft the proposal.
OpenAI Codex, including its delegated coding agents, wrote the initial generator,
inference harness, analysis code, configurations, and documentation. With the
author's authorization, Codex also installed dependencies, ran automated checks
and model evaluation locally, fixed installation/provenance issues, and audited
generated data and saved predictions. This assistance includes the evaluation
code and its validation.

For the report, Codex and delegated agents researched primary papers, drafted
and reviewed the literature synthesis and scientific interpretation, computed
the explicitly post hoc counts-2–5 slice from saved predictions, created figures
and tables, and typeset and visually checked the PDF. No new model inference
was performed during report preparation. See [report sources and build notes](report/README.md)
and [literature reading notes](report/LITERATURE_NOTES.md).

On October 25, 2026, Codex created a clean local clone and a fresh environment,
followed the README installation, ran the tests/smoke/full/fallback commands,
and independently compared regenerated artifacts with the original evidence.
Codex added a standard-library comparison checker, preserved the run/audit
records, and updated documentation and report provenance. The full repeat
matched the original model scores exactly; the fallback was a separate timing
and correctness validation. This remains AI-assisted execution and verification,
not a claim of independent student review.

On November 29, 2026, Codex created the presentation PDF and editable builder,
selected original evaluated images with manifest-hash verification, drew charts
from the saved result tables, added pacing allocations, and
visually checked the slides. A delegated agent independently audited the
numeric claims and provenance. This did not involve new model inference or
altering the saved results. See [the slide source and preparation guide](slides/README.md).

For the final repository, Codex packaged the original synthetic probe images,
manifest, and CC0 notice. It verified all 6,000 image checksums against the
evaluation records and documented how to download and extract the archive.

**Execution and verification:** see [the validation record](docs/VALIDATION.md)
for measured runs and [the data audit](docs/DATA_AUDIT.md) for image checks.
Recorded model scores come from actual frozen CLIP inference, not generated
example numbers. Synthetic known-answer scores exist only in temporary unit-test
fixtures. The author still needs to read and understand every function, review
the evidence and AI-assisted interpretation, and explain the work independently. Update
this declaration as that review and later experiments occur; do not describe
AI-written evaluation code as unaided work.

The commits describe actual implementation stages. They do not imply development
over multiple weeks. Future runs and revisions should be committed as they occur.
