# Verified literature and how it supports the report

Prepared with Codex assistance for the October 24, 2026 report draft. These are
reading notes for the author, not a claim that the author has independently
read or endorsed every paper. Relevant methods/evaluation sections were checked
against primary publications or author manuscripts. The report contains
**14 research papers plus the official CLIP implementation**.

The argument is: counting weakness is already known; dedicated counting methods
add supervision or spatial machinery; controlled diagnostics reveal when a
frozen model's behavior changes. This project's contribution is the paired
geometry experiment and its count-specific qualification, not a new counter.

| Reference | Material checked | Supported role and boundary |
| --- | --- | --- |
| [Radford et al., ICML 2021](https://proceedings.mlr.press/v139/radford21a.html), *Learning Transferable Visual Models From Natural Language Supervision* | Sections 2 and 3.2 | Defines CLIP's contrastive image/text alignment and zero-shot caption classification. Already identifies weakness on CLEVRCounts; do not claim this project discovered counting failure. |
| [Dosovitskiy et al., ICLR 2021](https://arxiv.org/abs/2010.11929), *An Image is Worth 16x16 Words* | Section 3.1 | Image patches and positional embeddings explain why geometry is relevant. Does not prove patch size causes our checkpoint differences. The text encoder is not a Vision Transformer. |
| [Paiss et al., ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Paiss_Teaching_CLIP_to_Count_to_Ten_ICCV_2023_paper.html), *Teaching CLIP to Count to Ten* | Sections 3–5.1 | Closest predecessor: number-swapped counterfactual captions and counting-aware fine-tuning. CountBench has 540 pairs, counts 2–10, nine candidates. Our five-caption circle experiment is not that training method or benchmark. CVF supplies pages 3170–3180. |
| [Jiang et al., ACM Multimedia 2023](https://arxiv.org/abs/2305.07304), *CLIP-Count* | Sections 3.2–3.4, architecture and experiments | Learns prompts, patch/text interaction, and density prediction using density supervision while keeping original CLIP encoder parameters frozen. “Zero-shot” does not mean no counting-specific training. Venue is ACM Multimedia, not ICCV. |
| [Liu et al., BMVC 2022](https://arxiv.org/abs/2208.13721), *CounTR* | Sections 3.1–3.4 and 4.1–4.4 | Transformer-based density prediction with exemplars or a learned token when exemplars are absent; trained with image pretraining and counting supervision. Its exemplar-free mode is not unchanged CLIP inference. |
| [Ranjan et al., CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Ranjan_Learning_To_Count_Everything_CVPR_2021_paper.html), *Learning To Count Everything* | Sections 3.1–3.3 and dataset construction | FamNet uses image/exemplar correlation and density maps, introduces FSC-147, and supports test-time adaptation. Exemplar inputs, training, and MAE/RMSE differ from our task. |
| [Xu et al., CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Xu_Zero-Shot_Object_Counting_CVPR_2023_paper.html), *Zero-Shot Object Counting* | Section 3, especially 3.2.1–3.2.2 | Class-name guidance automatically selects candidate exemplars for a trained counting model. Removing manual boxes at inference is different from removing all task-specific learning. |
| [Amini-Naieni et al., NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/57c56985d9afe89bf78a8264c91071aa-Abstract-Conference.html), *CountGD* | Sections 3.2–3.4 and 4.1 | Grounding-based counting with text, visual exemplars, or both; frozen encoders plus trained projection/enhancement/decoder components. Relevant future comparator, not an evaluated baseline here. Venue is NeurIPS, not ECCV. |
| [Zhang et al., ICLR 2018](https://openreview.net/forum?id=B12Js_yRb), *Learning to Count Objects in Natural Images for Visual Question Answering* | Sections 3–4 and toy task in 5.1 | Explains loss of multiplicity through normalized attention pooling in its VQA setup and proposes a counting component. This does not establish the cause of our CLIP errors. |
| [Thrush et al., CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Thrush_Winoground_Probing_Vision_and_Language_Models_for_Visio-Linguistic_Compositionality_CVPR_2022_paper.html), *Winoground* | Sections 3 and 5 | Paired images and captions with reordered words motivate controlled contrasts. Our geometry probe does not evaluate general word-order understanding or reproduce Winoground. |
| [Yuksekgonul et al., ICLR 2023](https://arxiv.org/abs/2210.01936), *When and why vision-language models behave like bags-of-words, and what to do about it?* | Sections 2–3 | ARO separates attribute, relation, and order evaluation; retrieval scores can hide weaknesses. Our results cannot identify bag-of-words behavior or which encoder caused an error. |
| [Hsieh et al., NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/hash/63461de0b4cb760fc498e85b18a7fe81-Abstract-Datasets_and_Benchmarks.html), *SugarCrepe* | Sections 3–4 | Distractor plausibility/fluency artifacts can distort diagnostic benchmarks. This motivates caution about shortcuts, not a claim that our controlled data are bias-free. |
| [Zhao et al., EMNLP System Demonstrations 2022](https://aclanthology.org/2022.emnlp-demos.4/), *An Explainable Toolbox for Evaluating Pre-trained Vision-Language Models* | Section 3 | VL-CheckList organizes object/attribute/relation diagnostics, including object size and location. The conference title differs from the arXiv title; the report uses the published title and pp.30–37. |
| [Johnson et al., CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Johnson_CLEVR_A_Diagnostic_CVPR_2017_paper.html), *CLEVR* | Introduction and Section 3 | Synthetic scenes and executable question programs support controlled reasoning diagnostics. Our simpler 2D task is not a CLEVR evaluation and does not inherit natural-image generalization. |
| [OpenAI CLIP implementation](https://github.com/openai/CLIP/tree/a1d071733d7111c9c014f024669f959182114e33) | Installed pinned loader, tokenizer, model and preprocessing; requirements and run metadata | Unchanged pretrained source dependency. Full revision and checkpoint hashes are recorded. The project is an evaluation harness, not a fork or reimplementation of the encoders. |

## How to read the results alongside the papers

The headline comparisons support the proposal's **aggregate directional**
hypothesis on the specified five-count task. They do not establish statistical
significance, a mechanism inside CLIP, or a ranking against trained counting
systems. The strongest qualification is L/14's post hoc counts-2–5 reversal:
its aggregate layout loss is driven by moving a single circle away from the
center. The hypothesis about all five counts and the restricted descriptive
slice answer different questions; both belong in the report.

The literature does not establish the cause of that reversal. A prespecified
position sweep on fresh data would test the proposed explanation. No such
follow-up run has been performed.
