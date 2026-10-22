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

The scientific contribution is the controlled synthetic probe and its evaluation
protocol. Comparing checkpoint sizes alone is not claimed as an original method.
The primary paper's counting-aware training method is not reproduced here.

## AI tool declaration

ChatGPT helped scope the question, design the experiment, and draft the proposal.
OpenAI Codex, including its delegated coding agents, wrote the initial generator,
inference harness, analysis code, configurations, and documentation, and performed
a static code review. This assistance includes the evaluation code itself.

**Initial implementation status:** the project has not been executed, dependencies
have not been installed, and no experiments or tests have been run. There are no
measured results or verified runtime claims. The author still needs to read and
understand every function, run and verify the pipeline, inspect generated labels
and controls, and interpret the actual results. Update this declaration when those
steps happen; do not describe AI-written evaluation code as unaided work.

The commits describe actual implementation stages. They do not imply development
over multiple weeks. Future runs and revisions should be committed as they occur.
