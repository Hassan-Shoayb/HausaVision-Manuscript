# Methods, disclosure and limitations

## Evidence and experimental design

- Evaluate the pinned HaVQA release at revision `6aafa4bc724afbc7a804f5ed50fed370b074ee79`. Retain 602 bilingual QA pairs from 253 distinct candidate test images. The original official validation and test splits shared 63 exact image identities involving 82 test questions. The prepared splits are disjoint by the SHA-256 of EXIF-upright RGB pixels and dimensions. The 20 documented pilot images did not intersect the test set at that exact-identity level. Unknown prior access, near-duplicates and foundation-model pretraining exposure remain limitations. HaVQA’s Hausa questions are translated and each condition has one reference. [Dataset verification](DATASET_VERIFICATION.md) · [Approval and design](APPROVED_PROTOCOL.md)
- Keep the same image and QA identity across baseline conditions. E01 requests English answers to English questions and E02 requests Hausa answers to Hausa questions. This combines question language, requested answer language and corresponding reference language.
- Use each of the three pinned pretrained checkpoints with native image preprocessing, batch one, greedy decoding, a 48-new-token limit, and unquantized FP16 on Tesla T4. Extraction replays from the raw model continuation. There were 3,720 successful requests, zero errors or empty extracted answers, and six flagged baseline truncations. The full records, environment and continuation evidence are sealed. [Model verification](../results/production-execution-aggregate.json) · [Analysis release preflight](../results/production-execution-aggregate.json)

| Checkpoint | Immutable revision |
| --- | --- |
| `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| `google/gemma-4-E2B-it` | `4adf15748de9e1a0097b6274cee9c15836c41c37` |
| `OpenGVLab/InternVL3_5-4B-Instruct` | `a3fd3158be4027880d91ccee80ea8089559e0896` |

## Exploratory robustness and annotation

- The robustness draw selected one QA per image from 20 images using deterministic hashing with seed 42. Both families used the same source cohort. Authors developed machine-assisted candidates and cross-validated the other author's drafts for equivalence, naturalness, answerability and reference preservation. One rejected and one uncertain draft in each family reduced the benchmark to 18 orthographic variants and 18 paraphrases on the same 18 images. Orthography includes 13 ordinary and five hooked-letter variants. The exclusions were on two shared original images and were kept without replacement. The recorded reasons for the four exclusions are undocumented. [Robustness workflow](APPROVED_PROTOCOL.md)
- A separate deterministic draw with seed 1042 selected 20 bilingual image–question pairs for the baseline answer audit. The initial draws shared two images. Hassan and Jibrin separately reviewed all six answers per image while model and metric identities were hidden. Record semantic correctness and requested-language compliance separately. Language-indeterminate covers forms for which the language cannot be judged under the rubric. Both authors signed off on the exact consensus export for 22 disputed cards. This is a coauthor audit. It provides no third-party adjudication and no human assessment of generated answers to variants. [Review procedure](STATISTICAL_METHODS.md)

## Scoring and statistical reporting

Use exact match, normalized exact match with NFC, lowercase and whitespace normalization, and multiset token F1 against the single reference. The lexical comparisons use paired QA weighting and image-level percentile bootstrap intervals with 5,000 draws and seed 42 where at least 20 effective image groups contribute. The operational exact-match contrast is baseline minus comparison. Robustness is descriptive at 18 images. Conditional semantic and language rates use pointwise Wilson intervals with the eligible and determinate denominators reported. Report the first-pass agreement as recorded. No significance claims or equivalence claims are supported by the approved plan. [Scorer](STATISTICAL_METHODS.md) · [Frozen analysis settings](approved-design-record.json)

## Approved AI-assistance disclosure

Hassan reported independently making his initial judgments for one answer before consulting ChatGPT. It recommended a different language label and suggested a note. The submitted language label matched the recommendation, and the influence on the final label and note is unknown. Jibrin declared no AI use in his first pass. Both authors preserved all submitted records and approved treating the affected language decision as uncertain in the primary audit, with the submitted decision retained in a sensitivity analysis. The semantic decision was preserved. Disclose the separate use of AI assistance in variant drafting. [Joint disclosure and primary treatment](../ethics/final-author-approval-record.json)

## Boundaries on interpretation and release

These results describe three pinned model configurations and the approved test cohort. A single reference and strict string matching can miss semantically acceptable answers, especially where word order, inflection or verbosity differs. Prompt and checkpoint effects are combined, and the robustness and semantic subsets have limited precision. Preserve the observed floor in exact-match scores when interpreting zero robustness effects. Report consent, cohort and license constraints in the manuscript. Resolve the release-license discrepancy noted in the dataset verification before redistributing images or derived variants. Keep private judgments and raw audit evidence in the local research archive. [Dataset and release notes](DATASET_VERIFICATION.md)
