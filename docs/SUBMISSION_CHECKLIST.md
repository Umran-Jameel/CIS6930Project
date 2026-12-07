# Submission checklist

This checklist records the supplied Fall 2026 course requirements. Approval,
submission, and a presentation-slot reservation are not established here.
Installation, tests, and pipeline execution are recorded in [VALIDATION.md](VALIDATION.md).
Unchecked items remain to be completed or verified.

The report writing package was completed on October 24, 2026; see
[the PDF](../output/pdf/jameel_report.pdf), [source/build notes](../report/README.md),
and [report validation](../report/VALIDATION.md). Checked report items reflect
AI-assisted drafting and verification, not completed independent student review.

The presentation PDF was prepared on November 29, 2026; see
[the slides](../output/pdf/jameel_slides.pdf) and
[pacing/source notes](../slides/README.md). It has 12 slides allocated
10 minutes. Preparation does not establish rehearsal
or submission.

Sources: `CIS6930_Project_Guidelines (1).pdf`, especially Sections 1.4-1.5, 3, and 4; the companion `Project-guidelines-slides (1).pdf`; and `jameel_proposal.pdf` for this experiment's particular plan. If Canvas or the instructor announces a change, update this checklist from that announcement.

## Deliverables and dates

Dates below are in **2026**, with deadlines at **11:59 PM** unless otherwise stated.

| Deliverable | Where and format | Deadline in the guidelines | Points |
| --- | --- | --- | ---: |
| Proposal | Canvas, PDF, at most 2 pages excluding references | October 5 | 5 |
| Revised proposal, if requested | Canvas, PDF | October 12 | Included above |
| Presentation slides | Canvas, PDF; present from that submitted file | Night before the assigned slot | Part of 65 |
| Presentation and live Q&A | In class | November 13, November 20, or December 4 | 65 |
| Final report | Canvas, PDF, 4-6 pages excluding references | December 11 | 15 |
| Code | Repository link on Canvas; ZIP if GitHub/GitLab cannot be used | December 11 | 15 |

- [ ] Confirm that the proposal was approved, including any conditions. The guidelines require approval; its status is not established by the files supplied here.
- [ ] Confirm the actual presentation slot. The proposal targets November 13 but does not establish a reservation. Sign-up is October 13-23; the guidelines assign students without a selection to Slot C.
- [ ] If presenting November 13, submit slides by November 12; for November 20, by November 19; for December 4, by December 3.
- [ ] Confirm deadlines against the current Canvas announcements before submitting.

## Proposal record

The existing `jameel_proposal.pdf` is two content pages plus references and declares CIS6930. Preserve the approved version and any written conditions.

- [ ] PDF is named `jameel_proposal.pdf`, using the student's actual submission surname if different.
- [ ] Header gives title, student name, and graduate enrollment (6930).
- [ ] Research question is explicit and falsifiable.
- [ ] Primary paper and 2-4 supporting references are named and positioned.
- [ ] Method names model, original loss, and explicitly frozen inference with no new training.
- [ ] Data size, labeling, distribution rights, and planned code/image licenses are stated.
- [ ] Metrics, baselines, controlled comparisons, and an outcome that would undermine the hypothesis are stated.
- [ ] Compute location/access, GPU-hour arithmetic, and a single-GPU fallback under two hours are stated.
- [ ] Weekly dated milestones and dated fallback triggers are stated.
- [ ] Base implementation, contribution table, and AI assistance are declared.
- [ ] Any topic change after approval follows the instructor's documented-blocker and prior-email rule. Do not silently substitute a different study.

## Code before final submission

- [x] A clean clone installs using the README and pinned dependency file; verified October 25, 2026.
- [x] The exact upstream CLIP commit is pinned and accurately named in `CONTRIBUTIONS.md`.
- [x] One documented command reproduces the headline result, including any required analysis.
- [x] The smoke command runs end to end, produces predictions and analysis artifacts, and is **measured** to finish under 10 minutes on the stated CPU or single GPU. Note first-run setup/download time separately.
- [x] The reduced fallback runs end to end on one GPU in under two hours: 52.34 seconds on MPS, October 25, 2026 (cached weights).
- [x] The full configuration evaluates 6,000 generated images with both proposed backbones; any omission or model substitution is explained.
- [x] Configurable seeds are set and saved. Each reported run records its resolved configuration, seed, Git commit, actual hardware/GPU, package versions, and result.
- [x] Counts, A-D pairing, non-overlap, image bounds, colors, geometric area preservation, and generated metadata have been checked.
- [x] Evaluation matches the documented cosine-score rule, caption labels, official preprocessing, and confusion-matrix orientation.
- [ ] There is no tuning on the final reported dataset. Any revised probe uses fresh evaluation seeds and retains the original run record.
- [ ] `CONTRIBUTIONS.md` distinguishes upstream work, student work, and AI assistance accurately. Do not claim AI-assisted implementation was written unaided.
- [ ] The repository has genuine, meaningful commits. Continue recording work as it occurs; do not fabricate a history across weeks.
- [x] The original 6,000-image probe is included with the code as a 19.5 MB ZIP. The README explains how to extract it and regenerate it. Model checkpoints remain outside Git.
- [x] Saved predictions, metrics, and run records needed to audit the report are included in the repository.
- [ ] Include GAIVI/Slurm job scripts **if** the cluster was actually used; otherwise do not imply it was.
- [ ] Code, configuration, and documentation are organized with clear names and no unused root notebooks or dead code.
- [ ] Push the local repository to GitHub or GitLab, confirm grader access, and submit its URL and the report PDF on Canvas.

## Experimental evidence for CIS6930

The graduate bar requires multiple baselines where they exist, at least **two ablations**, at least **three seeds with variance**, and a reason for comparisons omitted.

- [x] Report condition A for each backbone and the analytic uniform-random reference of 20%.
- [x] Report layout B-A and size C-A separately for each model and seed, plus means and sample standard deviations across seeds.
- [x] Report condition D, overall and per-count accuracy, and 5 by 5 confusion matrices.
- [x] Explain that the seeds vary generated data, not model training, and that size cannot vary for count 1 while preserving area.
- [x] State which results support or contradict the hypothesis without describing an untested significance claim.
- [x] Include traceable representative failure examples and a technically credible explanation of limits.
- [x] Explain comparisons not run, including any proposed second backbone or fallback that was dropped.
- [x] Keep final numbers consistent across the saved outputs, report, and slides. Every claimed result comes from recorded inference and saved analysis; slide audit completed November 29, 2026.


## Final report

- [x] Name the PDF `jameel_report.pdf`, using the student's actual submission surname if different.
- [x] Use 4-6 pages excluding references, in two-column CVPR or NeurIPS style. Additional appendices are useful only if the main text points to them; the guidelines do not promise independent grading of appendices.
- [x] Include Abstract; Introduction and research question; Related work; Method; Experimental setup; Results; Ablations; Limitations and failure analysis; Conclusion; References; Contribution table; AI tool declaration.
- [x] State the question precisely in the first half page.
- [x] Explain the method and notation well enough for another student to reimplement it.
- [x] Specify all dataset settings, seeds, captions, model checkpoints, preprocessing, batch size, hardware, and code version needed to reproduce results.
- [x] Position the work against **12-20 references**, including competing approaches, as required for graduate students. The report contains 14 research papers plus the official CLIP implementation.
- [x] Verify cited sources against primary publications or author manuscripts; AI-assisted reading notes are in report/LITERATURE_NOTES.md.
- [ ] Personally read and understand the cited papers and review the report before submitting; the assistant's source checks do not establish the student's independent reading.
- [x] Define axes, units, metrics, and uncertainty; provide readable standalone captions and reference every figure in the text.
- [x] Cite borrowed ideas, code, and images. Include an accurate contribution table and AI tool declaration.
- [x] Explain synthetic-domain, caption, area/rasterization, seed-count, and count-1 limitations as applicable to the observed results.
- [x] Report negative findings and failures honestly. Avoid claiming general counting ability from this synthetic probe.

## Slides and live understanding

The guidelines allocate 30 points to live Q&A/fundamentals, 15 to technical exposition, 12 to results/evidence, and 8 to delivery/discussion. The planned format is 10 minutes of presentation plus 6 minutes of open questions; check announced adjustments.

- [x] Slides explain the question, CLIP mechanism, paired design, fair baselines, measured results, uncertainty, contribution, and limitations.
- [ ] Match the actual slot's evidence bar: Slot A needs a working pipeline, main result, and one baseline; Slot B also needs a completed ablation; Slot C needs the full ablations and failure analysis. Planned or preliminary results are labeled clearly.
- [ ] Submit the PDF the night before and present from that file. A live demo is optional.
- [ ] Rehearse within the allotted time. Readable slides and accurate explanations matter more than decorative polish.
- [ ] Open every source file and explain what it does, why it exists, and which result depends on it.
- [ ] Explain unit normalization, cosine similarity, frozen encoders, CLIP's original contrastive objective, and why there is no optimizer here.
- [ ] Defend the paired controls, area limitation, baseline choice, dataset seeds, metric calculations, possible shortcuts, and next experiment.
- [ ] Trace a slide number back to its configuration, seed, commit, hardware, and saved run artifact.
- [ ] Practice the seven question types: code, design choices, fundamentals, counterfactuals, data, numbers, and limits.
- [ ] Follow the no-notes/no-script and no-AI-assistance rules during live Q&A. Participate seriously in classmates' discussions.

Completing files alone cannot guarantee a grade: the course explicitly assesses whether the student understands and can defend the submitted work.
