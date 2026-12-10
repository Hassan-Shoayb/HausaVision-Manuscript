# HausaVision

**Beyond English: A Cross-Lingual Evaluation of Multimodal Large Language Models for Hausa Visual Question Answering**

[**Read the final preprint (PDF)**](final-publication/manuscript.pdf) · [LaTeX source and figure assets](final-publication/) · [Verified results](results/RESULTS_BRIEF.md) · [Reproduce the analysis](reproducibility/README.md)

[**Research code and implementation**](https://github.com/Hassan-Shoayb/HausaVision)

This is the official publication repository for the HausaVision preprint and its public research artifacts. The linked research repository hosts the implementation, experimental and evaluation code, and supporting development materials.

**Authors**

| Author | Affiliation | ORCID and contact |
| --- | --- | --- |
| Shaibu Hassan | Yobe State Information Technology Development Agency (YITDA), Center for Artificial Intelligence & Robotics (CAIR), Damaturu, Nigeria | [ORCID 0009-0004-8283-462X](https://orcid.org/0009-0004-8283-462X) · [Email](mailto:engrshoayb@gmail.com) |
| Jibrin Abdullahi Dallatu | Faculty of Artificial Intelligence Technologies, ITMO University, Saint Petersburg, Russia | [ORCID 0009-0000-0084-5140](https://orcid.org/0009-0000-0084-5140) · [Email](mailto:dallatuh@itmo.ru) |

**Status:** Author-approved preprint.

## Abstract

Visual question answering benchmarks that provide one reference answer can conflate correctness with wording and punctuation. HausaVision evaluates three pretrained vision-language checkpoints zero-shot on 602 paired English–Hausa questions across 253 HaVQA test images. Under the frozen evaluation, English normalized exact match exceeded Hausa for all three checkpoints, and scores stayed below 4% in every model–language group. In a separate 20-image audit, the authors judged 50 of 55 determinate English answers and 8 of 58 determinate Hausa answers correct. Strict exact match credited only 4 of the 58 answers judged correct. A post-hoc terminal punctuation rescore raised English normalized exact match to 22–37%, recovered 13 additional normalized matches among the judged-correct answers, and left 41 unmatched. Small, floor-limited comparisons of orthographic and paraphrased questions leave robustness unresolved. The study documents exact image overlap between the official validation and test splits and shows why multilingual evaluations should report lexical results alongside semantic judgments and scoring-rule sensitivity.

## Research questions and contributions

A model can answer an image question correctly in Hausa while differing from a single reference in spelling, wording or punctuation. A score comparison across languages must therefore account for both how the models answer and what the scoring rule recognizes.

| Research question | Contribution |
| --- | --- |
| **RQ1.** How do frozen lexical scores differ between the English and Hausa task conditions? | An exact-image audit of the pinned HaVQA release and a three-checkpoint paired bilingual baseline with image-clustered intervals. |
| **RQ2.** How do lexical scores change under orthographic variants of Hausa questions? | An exploratory comparison on 18 matched images with meaning-preserving variants. |
| **RQ3.** How do lexical scores change under Hausa paraphrases? | An exploratory comparison on the same 18 images with meaning-preserving paraphrases. |
| **RQ4.** How do lexical scores relate to semantic correctness and requested-language compliance? | A two-author audit of 120 baseline answers on 20 images, with blinded first-pass judgments and documented consensus. A separate post-hoc analysis tests score sensitivity to terminal punctuation. |

## Experiment and data

- **Dataset.** The pinned HaVQA release contains 4,816 training, 602 validation and 602 test records. Each record has one English and one Hausa reference. The official validation and test splits share 63 exact images, affecting 82 test records. The official train and test splits share zero exact images. Image grouping kept all 602 test questions while excluding the corresponding exact images from the prepared development pool. [Dataset audit](methodology/DATASET_VERIFICATION.md) · [Data availability](DATA_AVAILABILITY.md)
- **Checkpoints.** Qwen3.5-4B, Gemma 4 E2B IT and InternVL3.5-4B Instruct were evaluated with their native image processing and chat templates. Production used FP16 on Tesla T4 GPUs, batch size one, sampling disabled and a 48-new-token cap. All 3,720 scheduled requests yielded scorable answers, including six responses that reached the cap. [Pinned revisions, configuration and runtime](results/production-execution-aggregate.json)
- **Conditions.** The bilingual comparison holds image and question identity fixed while changing the question, requested answer and reference language together. Both conditions use an English task instruction. Variant comparisons hold the image and reference fixed. The study uses zero-shot inference. [Approved protocol](methodology/APPROVED_PROTOCOL.md)
- **Statistics.** The primary metrics are strict exact match, normalized exact match (NEM) and mean token F1. Bilingual gaps use 5,000 paired image-cluster bootstrap draws and pointwise 95% percentile intervals. The author audit reports rates on determinate decisions with Wilson intervals. The primary evaluation preserves punctuation. [Statistical methods](methodology/STATISTICAL_METHODS.md)

## Main findings

| Checkpoint | English NEM | Hausa NEM | English − Hausa NEM, pp (95% CI) | Mean token F1, English / Hausa (0–100) |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 2.16% | 0.66% | +1.50 (0.48 to 2.72) | 10.39 / 3.93 |
| Gemma 4 E2B IT | 1.33% | 0.50% | +0.83 (−0.17 to 1.94) | 12.13 / 4.97 |
| InternVL3.5-4B Instruct | 3.99% | 0.00% | +3.99 (2.56 to 5.56) | 15.76 / 0.42 |

These are the frozen baseline scores. The post-hoc punctuation analysis and the semantic audit have separate denominators or comparison rules. The exploratory variant comparisons were floor-limited, and each had too few effective image groups for the prespecified intervals. [Results brief](results/RESULTS_BRIEF.md) · [Aggregate tables](results/) · [Archived table source map](documentation/SOURCES.md)

![Paired English-minus-Hausa normalized exact-match differences for three checkpoints, with pointwise 95% intervals](figures/confidence_intervals.png)

*Primary paired estimate on 602 questions across 253 images. Positive values favor the English condition.*

![Frozen and terminal-punctuation-stripped normalized exact match by language and checkpoint](figures/posthoc-punctuation-nem.png)

*The punctuation sensitivity analysis is post hoc. It shows the same scheduled baseline requests under a second scoring rule.* [All figures and captions](figures/FIGURE_CAPTIONS.md)

## Limitations and research ethics

The bilingual contrast combines question, requested-answer and reference language. It cannot isolate comprehension, answer generation or visual grounding. The exact-image audit cannot detect near duplicates or establish whether images appeared in model pretraining. The human audit covers 20 images and two author-raters. HaVQA uses translated questions and single references, so the results should be interpreted within that benchmark and the evaluated model configurations. [Methods and limitations](methodology/METHODS_AND_LIMITATIONS.md)

The authors documented AI assistance in Hausa variant drafting, software development, manuscript preparation and one disclosed audit consultation. The disclosure explains the handling of the affected judgment. Both authors authorized public disclosure of their approval extracts and associated provenance records. [AI-assistance disclosure](ethics/AI_ASSISTANCE_DISCLOSURE.md) · [Author approval extracts](ethics/FINAL_AUTHOR_APPROVAL.md)

## Reproducibility and setup

The aggregate verification script and scoring modules use the Python standard library. Use Python 3.11–3.13 for the supplied reproducibility tools.

```sh
git clone https://github.com/Hassan-Shoayb/HausaVision-Manuscript.git
cd HausaVision-Manuscript
python3 -B reproducibility/verify_results.py
```

The verifier checks file hashes, archived tables against approved aggregates, figure and bibliography assets, and local links. The final manuscript builds with pdfLaTeX and BibTeX. Record-level replay and full model inference also require the archived runs and authorized access to HaVQA inputs. [Build and verification instructions](reproducibility/README.md) · [Environment requirements](reproducibility/requirements.txt) · [Final verification report](final-publication/VERIFICATION_REPORT.md) · [Checksums](SHA256SUMS)

| Directory | Contents |
| --- | --- |
| [`final-publication/`](final-publication/) | Final PDF, LaTeX, bibliography, figure PDFs and verification report. |
| [`figures/`](figures/) and [`tables/`](tables/) | Six approved scientific figures in PDF, PNG and SVG, with captions and archived table sources. |
| [`methodology/`](methodology/) and [`results/`](results/) | Data audit, evaluation protocol, aggregate results and statistical analysis. |
| [`reproducibility/`](reproducibility/) | Portable scorer and verifier, [production source and configurations](reproducibility/production/), analysis modules and environment instructions. |
| [`ethics/`](ethics/) and [`documentation/`](documentation/) | Disclosures, approval extracts, source bindings and inventory. |
| [`manuscript/`](manuscript/) | Earlier v3 PDF, manuscript sources and bibliography. |

## Citation and licensing

Cite the preprint using [CITATION.cff](CITATION.cff) or the following entry.

```bibtex
@unpublished{hassan-dallatu-2026-hausavision,
  author = {Hassan, Shaibu and {Jibrin Abdullahi Dallatu}},
  title  = {Beyond English: A Cross-Lingual Evaluation of Multimodal Large Language Models for Hausa Visual Question Answering},
  note   = {Author-approved preprint},
  year   = {2026},
  url    = {https://github.com/Hassan-Shoayb/HausaVision-Manuscript/blob/main/final-publication/manuscript.pdf}
}
```

The release provides code, documentation and verified aggregate artifacts. Original HaVQA examples and item-level research records remain in the research archive. Separate terms apply to software, manuscript content and third-party dependencies. [Licensing information](LICENSE) · [Contributor guidance](CONTRIBUTING.md)
