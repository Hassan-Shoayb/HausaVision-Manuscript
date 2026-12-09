# HaVQA release verification

## Release and schema

The audit targets the `default` configuration of `HausaNLP/HausaVQA` at commit `6aafa4bc724afbc7a804f5ed50fed370b074ee79`. The configured release has 4,816 training rows, 602 validation rows and 602 test rows, for a total of 6,020 bilingual question–answer records. Its fields are `image` (Hugging Face `Image`, represented as Parquet `struct<bytes: binary, path: string>`), `qa_id` (`int32`), and `ques_en`, `ans_en`, `ques_ha`, `ans_ha` (strings). The stored image path is opaque. The schema exposes neither a Visual Genome `image_id` nor per-annotator answers. Each language has one reference answer per record. [Pinned dataset card](https://huggingface.co/datasets/HausaNLP/HausaVQA/blob/6aafa4bc724afbc7a804f5ed50fed370b074ee79/README.md) · [Dataset viewer API](https://datasets-server.huggingface.co/info?dataset=HausaNLP%2FHausaVQA)

## Published discrepancies

| Severity | Evidence | Implication |
| --- | --- | --- |
| Major | The abstract reports 6,022 QA pairs and 12,044 parallel sentences. The ÚFAL dataset page also reports 12,044 parallel sentences. Tables 1, 3 and 5 report 6,020 pairs or questions, and translation Table 4 reports 12,040 parallel sentences when each question and answer is treated as one parallel sentence. The Hugging Face release contains 6,020 QA rows. | Describe the observed revision by its measured counts and keep the abstract discrepancy in the data statement. |
| Major | VQA Table 3 lists 4,816 train, 602 dev and 602 test pairs, matching the released counts with `validation` corresponding to `Dev`. Section 6.1 instead describes 5,500 training and 520 test instances. | The paper does not establish which released rows belong to its 520-instance baseline test set. Use the pinned split manifest for HausaVision and name the denominator for every reported score. |
| Major | The paper labels Table 6 as Wu–Palmer semantic similarity. The table ranges from 27.76 to 30.86 while the method describes similarity on a 0–1 scale. For three models, the prose and table differ by 0.01. | Keep the historical numbers in their reported metric and scale. Exact match, token F1 and human semantic correctness require a separate evaluation. |
| Major | Section 7 describes CC BY-NC-SA 4.0 at the original archive. The Hugging Face card labels its release CC BY-SA 4.0. | Confirm the applicable permissions for text, images, and derivatives before redistributing them. Record which release and terms were confirmed. |

[Findings of ACL 2023 paper](https://aclanthology.org/2023.findings-acl.646.pdf) · [ÚFAL dataset page](https://ufal.mff.cuni.cz/hausa-visual-question-answering-dataset) · [Original dataset archive handle](https://hdl.handle.net/11234/1-5146) · [Original baseline repository](https://github.com/shantipriyap/HausaVQA/) · [Pinned dataset card](https://huggingface.co/datasets/HausaNLP/HausaVQA/blob/6aafa4bc724afbc7a804f5ed50fed370b074ee79/README.md)

The archive handle redirected to a LINDAT page that returned HTTP 404 during this audit. Its archive contents and license could not be checked independently of the paper and release records. The institutional project page repeats the abstract's 12,044 parallel-sentence count. [Archive handle](https://hdl.handle.net/11234/1-5146) · [ÚFAL project page](https://ufal.mff.cuni.cz/hausa-visual-question-answering-dataset)

## Split and image integrity

The complete four-shard audit ran on 30 November 2026. All shards matched the pinned SHA-256 hashes. All 6,020 QA IDs were distinct, and no text field was null or blank. Four training rows share one opaque path with missing embedded image bytes. The 6,016 remaining payloads decoded as JPEGs. The corpus contains 1,555 distinct opaque paths and 1,554 unique images by encoded bytes or by decoded RGB pixels.

| Split pair | Shared exact image identities | Matching rows in first split | Matching rows in second split |
| --- | ---: | ---: | ---: |
| Train and validation | 12 | 33 | 14 |
| Train and test | 0 | 0 | 0 |
| Validation and test | 63 | 165 | 82 |

The three image identity methods give the same pairwise counts. In total, **82 of 602 test rows (13.6%)** correspond to an image present in another official split. One validation record and one test record share both the exact decoded image and all four question and answer strings, with different QA IDs. Exact question–answer text also recurs across images. Train and test share 79 exact English QA text pairs and 27 exact Hausa QA text pairs, involving 112 and 59 test rows respectively. These overlaps merit review when selecting demonstrations. Identical short strings can occur legitimately on different images.

This overlap makes the official split unsuitable for claiming image-independent holdout performance after development, calibration, or few-shot use of overlapping examples. An image-disjoint evaluation needs a frozen manifest before the scored run. Preserving the official test set and excluding overlapping train/validation images changes the eligible development pool and should be documented. A new group split changes test membership and comparability with published splits. Either protocol needs a recorded near-duplicate policy and excludes test images from demonstrations and annotation pilots used to shape the final task. The overlap establishes cross-split reuse, while actual leakage into a particular run depends on which records were used.

One reference per language limits semantic interpretation. Hausa and English responses can differ in spelling, register, synonyms, morphology or granularity even if both are correct. Parida et al. describe human translation and validation with visible images, plus difficulties involving grammatical gender and orthography. This motivates bilingual adjudication of evaluation samples and human validation of each proposed perturbation before scoring. A difference between the English-English and Hausa-Hausa conditions can combine input comprehension, output production, translation and scoring effects. The public dataset and Visual Genome provenance leave foundation-model exposure unresolved. [HaVQA paper, Sections 4 and 7](https://aclanthology.org/2023.findings-acl.646.pdf)
