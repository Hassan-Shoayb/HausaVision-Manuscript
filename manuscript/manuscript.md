<h1 align="center">Beyond English: A Cross-Lingual Evaluation of Multimodal Large Language Models for Hausa Visual Question Answering</h1>

<p align="center"><strong>Shaibu Hassan<sup>1</sup></strong> &emsp; <strong>Jibrin Abdullahi Dallatu<sup>2</sup></strong></p>

<p align="center"><sup>1</sup> Yobe State Information Technology Development Agency (YITDA)<br>
Center for Artificial Intelligence &amp; Robotics (CAIR), Damaturu, Nigeria<br>
<a href="https://orcid.org/0009-0004-8283-462X">ORCID 0009-0004-8283-462X</a> &ensp;·&ensp; <a href="mailto:engrshoayb@gmail.com">engrshoayb@gmail.com</a></p>

<p align="center"><sup>2</sup> Faculty of Artificial Intelligence Technologies<br>
ITMO University, Saint Petersburg, Russia<br>
<a href="https://orcid.org/0009-0000-0084-5140">ORCID 0009-0000-0084-5140</a> &ensp;·&ensp; <a href="mailto:dallatuh@itmo.ru">dallatuh@itmo.ru</a></p>

## Abstract

We compare Qwen3.5-4B, Gemma 4 E2B IT, and InternVL3.5-4B Instruct on 602 bilingual HaVQA question–answer pairs across 253 images. The paired English-minus-Hausa normalized exact-match differences were +1.50, +0.83, and +3.99 percentage points, respectively. Question, requested answer, and reference language changed together. In an exploratory 20-image audit, two authors judged 50 of 55 determinate English responses and 8 of 58 determinate Hausa responses semantically correct. The frozen exact-match rules missed 54 of these 58 correct responses. A post-hoc terminal-punctuation rescore recovered 13 of those misses under normalized exact match, all in English. The remaining 41 lexical mismatches are unexplained. In exploratory comparisons on 18 images per variant family, orthographic and paraphrase variants did not change exact-match counts, while token overlap sometimes changed. These findings show why single-reference lexical scores and image-grounded semantic judgments should be reported separately in bilingual visual question answering.

## Keywords

Hausa, visual question answering, multilingual evaluation, linguistic robustness, semantic evaluation

## Introduction

Visual question answering (VQA) asks a system to answer a natural-language question about an image (Antol et al. 2015). A bilingual evaluation adds a measurement problem. An English and a Hausa answer can correctly identify the same visual information while differing in spelling, inflection, phrase length, or specificity. When the benchmark stores one answer per language, a score that rewards string similarity may combine language differences with differences in how closely each model follows the reference’s wording.

HaVQA provides a basis for studying this problem because its English question–answer pairs were translated into Hausa with the images available to the translators (Parida et al. 2023). We use each image and question identity as its own match when comparing English and Hausa conditions. The comparison changes the language of the question, the requested answer, and the reference together. The resulting estimate describes the bilingual task as executed and supports no attribution to any one of these factors. We also ask whether orthographic variation or rephrasing changes lexical performance when the image, intended question, and reference answer are held fixed.

HausaVision contributes an integrity audit of the pinned HaVQA release, a controlled evaluation of three pretrained multimodal checkpoints on the approved paired test cohort, and two small exploratory studies. The first uses cross-author-validated Hausa question variants. The second compares lexical scores on the same baseline answers with image-grounded human judgments of meaning and language. We retain the generated continuations and the decisions used to derive the reported scores. The contribution is an evaluation and an analysis of what its measurements capture. The model architectures and pretrained weights are supplied by their original developers.

## Related Work

**Multilingual visual question answering.** Early VQA work established open-ended image questions and used multiple reference answers to accommodate annotator variation (Antol et al. 2015). xGQA extends English GQA into seven languages to study cross-lingual visual question answering (Pfeiffer et al. 2022). HaVQA supplies parallel English and Hausa questions and answers on images from Visual Genome, complementing the Hausa Visual Genome resource for multimodal translation (Parida et al. 2023; Abdulmumin et al. 2022). Mijiyawa and Sadat evaluate HaVQA using a fixed-vocabulary classifier trained with multimodal augmentation (Mijiyawa and Sadat 2025). African standardized-exam document VQA and Afri-MCQA address related multilingual evaluation problems in document and cultural question answering (Olufemi et al. 2025; Tonja et al. 2026). Those tasks and model setups differ from the frozen, open-generation HaVQA comparison here.

Multilingual VQA benchmarks also include culturally situated questions across languages (Romero et al. 2024). Marchisio et al. (2024) study failures of text models to respond in the requested language. These findings motivate reporting requested-language compliance separately from whether the answer is correct.

**Question variation and answer evaluation.** VQA-Rephrasings tests whether alternative forms of a question lead to consistent answers on the same image (Shah et al. 2019). We make a related matched comparison for Hausa spelling changes and paraphrases, with accepted variants checked for answer preservation. Consistent answer strings and correct answers are separate outcomes. Prior work on automatic VQA scoring examines how standard accuracy can miss semantically appropriate responses and evaluates a language-model-based alternative (Mañas et al. 2024). For African-language text QA, Ijebu et al. (2025) evaluate cross-encoder methods for semantic scoring, including on Hausa. We compare frozen, single-reference lexical metrics with two authors’ image-grounded judgments. The purpose is to measure the disagreement on the same answers.

## Dataset and Data Integrity Audit

HaVQA pairs English visual question–answer records with Hausa translations and uses images from Visual Genome. Each released record contains one question and one reference answer per language, paired with the same image. We used the `default` configuration of `HausaNLP/HausaVQA` at revision `6aafa4bc724afbc7a804f5ed50fed370b074ee79`. We verified the SHA-256 checksums of all four Parquet shards. The pinned release contains 6,020 question–answer pairs, with 4,816 in training, 602 in validation, and 602 in test. These measured counts match the original split table. The original abstract reports 6,022 pairs (Parida et al. 2023; HausaNLP 2024).

All release QA identifiers were distinct and all four text fields were present and nonblank. Four training records lacked embedded images. The images in the other 6,016 records decoded successfully. We grouped records by SHA-256 of image dimensions and decoded RGB pixels after EXIF orientation. The original validation and test splits shared 63 exact image identities, involving 165 validation records and 82 of 602 test records (13.6%). One cross-split pair shared both its image and all four text fields. We kept each image group in its highest-priority original split, in the order test, validation, then training. The prepared splits share no exact image identity and preserve all 602 test questions across 253 images.

Both authors approved the test cohort before sampling and production inference. The eight documented model-pilot images and 12 documented annotation-pilot images had no exact image matches with the test cohort. Prior exposure beyond these records remains unknown. Exact hashing does not rule out near-duplicates or crops, and pretraining exposure remains unknown. The released Hausa questions were translated from English and each language has one reference per item.

## Research Questions and Experimental Methodology

**RQ1. Bilingual performance.** How do single-reference lexical scores differ across the paired English and Hausa protocols? For each of 602 matched QA identities, E01 presents the English question and original image, requests English, and uses the English reference. E02 presents the corresponding Hausa question with the same image, requests Hausa, and uses the Hausa reference. The task instruction is written in English in both conditions. E03 (Hausa question, English answer) and E04 (English question, Hausa answer) were outside the approved production design. The contrast changes question, requested answer, and reference language together. We keep all QA pairs on the same image together for uncertainty estimation.

**RQ2 and RQ3. Exploratory lexical sensitivity to variants.** How do lexical scores and answer strings change when the source Hausa question is replaced by an orthographic variant (E05) or a paraphrase (E06)? A deterministic image-level draw with seed 42 selected one QA each on 20 images. An author drafted each candidate with AI assistance and the other author checked eligible drafts for meaning, naturalness, visual answerability, and reference preservation. At drafting, one candidate per family was rejected and one per family was marked uncertain. The reasons were undocumented. There were no replacements or further cross-validation exclusions, leaving 18 variants per family on the same 18 images. The orthographic edits comprised nine spacing changes, one hyphen insertion, three other single-letter edits, and five hooked-letter substitutions. Each pair retains the image, requested Hausa answer language, and Hausa reference. We compare exact-match transitions, token F1 differences, and normalized answer-string agreement.

**RQ4. Exploratory correspondence with human judgments.** On a separate pre-inference draw of 20 images with seed 1042, with one bilingual QA identity per image, how often do lexical scores agree with coauthor judgments of semantic correctness, and how often do responses satisfy the requested language? The initial audit and robustness draws shared two images. The audit includes the six baseline responses per image, from three checkpoints and two languages. Each of the 120 responses received two first-pass reviews. Model identities and automatic scores were concealed during review. The audit covers the baseline responses and provides no judgment of semantic robustness to the variants.

The approved execution plan fixed the dataset, accepted variants, audited items, checkpoint revisions, prompts, inference settings, and lexical analysis before the production run. The response-level treatment of the disclosed AI consultation was jointly approved after human review and before the release of model identities and aggregate results. The experiment scheduled 1,240 requests per model, comprising 602 English baselines, 602 Hausa baselines, and 36 variants.

## Model Selection and Experimental Setup

We evaluated three pretrained vision–language checkpoints in a zero-shot setting. The checkpoint names and immutable Hugging Face revisions were as follows.

- **Qwen3.5-4B** (Qwen 2026). `Qwen/Qwen3.5-4B` at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`.
- **Gemma 4 E2B IT** (Google 2026). `google/gemma-4-E2B-it` at `4adf15748de9e1a0097b6274cee9c15836c41c37`.
- **InternVL3.5-4B Instruct** (OpenGVLab 2025). `OpenGVLab/InternVL3_5-4B-Instruct` at `a3fd3158be4027880d91ccee80ea8089559e0896`.

We replaced Gemma 4 E4B with E2B during development after a researcher-reported memory limitation with E4B on the target GPU. The amendment preceded approval of the final inference configuration. All three retained checkpoints completed a separate eight-image bilingual development pilot before production inference. Each checkpoint received the original image through its native visual preprocessing and chat format. The comparisons therefore characterize the checkpoint and its inference configuration together, including differences in image processing and tokenization.

Each run used a separate Google Colab session on a Tesla T4, with PyTorch 2.6.0 and CUDA 12.4. The adapters loaded weights in unquantized FP16, with batch size one and seed 42. Checkpoint files stored mostly BF16 tensors, with a small FP32 component for Qwen. Qwen, Gemma, and InternVL have 4.66, 5.12, and 4.73 billion stored parameters, respectively. Google’s 2.3-billion effective count for Gemma uses a different convention. Transformers was pinned to 5.13.0 for Qwen and Gemma and 4.52.1 for InternVL. Sampling was disabled and generation was capped at 48 new tokens. Qwen and Gemma disabled thinking in their native chat templates. InternVL used its default system message without the optional thinking instruction. The common English prompt was “Answer the question using the provided image. Respond briefly in [language]. Provide only the final answer. Question: [question]”. The final-answer instruction did not constrain the generation to a fixed format.

We archived the raw decoded continuations, extracted answers, and run metadata in checksum-verified records. A versioned extractor removed model-native control markers and excluded reasoning text where applicable. Replaying extraction reproduced all 3,720 archived answers. All scheduled requests returned a nonempty extracted answer without an inference error. Six baseline responses reached the token limit and were flagged as truncated. These comprised three Hausa responses from Qwen, one Hausa response from Gemma, and one English and one Hausa response from InternVL. We retained their available text in the evaluation.

## Evaluation Metrics and Human Evaluation

All automatic metrics compare the extracted answer with the single HaVQA reference for that item and language. Raw exact match requires identical strings. Normalized exact match applies Unicode NFC normalization, lowercasing, and whitespace collapsing before comparison. This preserves punctuation and Hausa letter distinctions. Token F1 uses the same normalized strings and counts whitespace-token overlap with multiplicity. For overlap count $`c`$ and answer and reference token counts $`n_a`$ and $`n_r`$, the score is $`2c/(n_a+n_r)`$. Punctuation attached to a token can affect this score. We average scores over the relevant questions. The operational normalized exact-match measure assigns zero to unavailable or empty answers and uses all scheduled items. All production answers were available.

We report QA-weighted paired contrasts, English minus Hausa for the baseline and original Hausa minus variant for the variant comparisons. Pointwise 95% percentile intervals use 5,000 image-cluster bootstrap resamples with seed 42 when at least 20 effective image groups contribute. Each resample draws observed image groups with replacement and retains all matched QA pairs in those groups. The baseline contains 253 distinct groups. With group sizes nᵢ, the weight-balance count is (Σ nᵢ)²/Σ nᵢ² = 602²/1,794 ≈ 202. Each variant comparison has 18 effective groups and is summarized without paired intervals.

Each task in the exploratory human audit displayed the image, the question, the requested response language, and the extracted answer. Reference answers, model identities, lexical scores, and the other rater’s choices were hidden. The rubric accepted visually supported synonyms, equivalent numerical answers with compatible units, and harmless elaboration. The raters evaluated requested-language compliance separately. A bare numeral, shared name, or verbatim scene transcription without diagnostic wording was language-indeterminate. An uncertain decision recorded a case in which a rater could not make a defensible judgment.

The coauthors reconciled disagreements through documented consensus and approved the same consensus record separately. Unresolved judgments remained uncertain. We report pre-consensus raw agreement and Cohen’s kappa for the submitted ratings (Cohen 1960). Rates for semantic correctness and language compliance use the determinate decisions for that dimension, with pointwise 95% Wilson intervals and explicit coverage counts (Wilson 1927). Comparisons of lexical metrics and semantic judgments use the same semantically determinate answers.

## Results

### English–Hausa baseline

Table 1 reports lexical performance on the same 602 bilingual questions for each checkpoint. Raw and normalized exact match yielded identical hit counts in every baseline group. The English and Hausa counts were 13/602 (2.16%) and 4/602 (0.66%) for Qwen, 8/602 (1.33%) and 3/602 (0.50%) for Gemma, and 24/602 (3.99%) and 0/602 (0.00%) for InternVL. Mean English and Hausa token F1 on the 0–100 scale was 10.39 and 3.93 for Qwen, 12.13 and 4.97 for Gemma, and 15.76 and 0.42 for InternVL.

The paired English-minus-Hausa normalized exact-match difference was +1.50 percentage points for Qwen (pointwise 95% image-clustered interval 0.48 to 2.72), +0.83 for Gemma (−0.17 to 1.94), and +3.99 for InternVL (2.56 to 5.56). Figure 1 shows these differences across the 602 matched questions on 253 images, corresponding to about 202 effective image groups after accounting for unequal group sizes. English had the higher point estimate for all three checkpoints. The Gemma interval included zero.

**Table 1.** Paired English and Hausa baselines on 602 QA pairs per checkpoint. Raw EM and NEM gave identical counts. Mean token F1 is shown on a 0–100 scale. The final column gives the paired English-minus-Hausa NEM difference in percentage points with a pointwise image-clustered 95% interval.

| Model | English EM / NEM | Hausa EM / NEM | English F1 | Hausa F1 | NEM gap \[95% CI\] |
|----|---:|---:|---:|---:|---:|
| Qwen3.5-4B | 13/602 (2.16%) | 4/602 (0.66%) | 10.39 | 3.93 | +1.50 \[0.48, 2.72\] |
| Gemma 4 E2B IT | 8/602 (1.33%) | 3/602 (0.50%) | 12.13 | 4.97 | +0.83 \[−0.17, 1.94\] |
| InternVL3.5-4B Instruct | 24/602 (3.99%) | 0/602 (0.00%) | 15.76 | 0.42 | +3.99 \[2.56, 5.56\] |

![Figure 1. Paired English-minus-Hausa operational normalized exact match on 602 QA pairs across 253 images for each checkpoint. Lines show pointwise 95% image-clustered percentile intervals.](../figures/confidence_intervals.png)

**Figure 1.** Paired English-minus-Hausa operational normalized exact match on 602 QA pairs across 253 images for each checkpoint. Lines show pointwise 95% image-clustered percentile intervals.

### Exploratory Hausa orthographic and paraphrase comparisons

Table 2 compares each variant with its source Hausa question on 18 distinct images per variant family. Normalized exact match stayed at 1/18 for Qwen and 0/18 for Gemma and InternVL in each original-versus-variant comparison. None of the 108 model–variant pairs switched exact-match status. The normalized answer strings matched within only 1–5 of the 18 pairs across the six comparisons. The low exact-match hit counts limited the ability of exact match to describe changes in the answers.

Figure 2 shows the signed original-minus-variant differences in mean token F1. The orthographic and paraphrase differences were −2.96 and −4.09 percentage points for Qwen, −1.65 and −4.99 for Gemma, and 0.00 and −1.85 for InternVL. Negative values indicate higher average token overlap for the variant within that comparison. All six comparisons had 18 effective image groups, below the prespecified minimum of 20 for a paired interval. Their estimates describe the evaluated variants.

**Table 2.** Matched exploratory comparisons on 18 images per variant family. Differences are original Hausa minus variant (percentage points, pp). Negative F1 differences indicate higher token overlap on variant prompts. Both exact-match counts have a denominator of 18. The approved effective-image cutoff precludes confidence intervals for these contrasts.

| Model | Variant | Pairs | Original / variant NEM hits | NEM gap (pp) | F1 gap (pp) | Same normalized answer |
|----|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B | Orthographic | 18 | 1 / 1 | 0.00 | −2.96 | 4/18 |
| Qwen3.5-4B | Paraphrase | 18 | 1 / 1 | 0.00 | −4.09 | 2/18 |
| Gemma 4 E2B IT | Orthographic | 18 | 0 / 0 | 0.00 | −1.65 | 5/18 |
| Gemma 4 E2B IT | Paraphrase | 18 | 0 / 0 | 0.00 | −4.99 | 1/18 |
| InternVL3.5-4B Instruct | Orthographic | 18 | 0 / 0 | 0.00 | 0.00 | 4/18 |
| InternVL3.5-4B Instruct | Paraphrase | 18 | 0 / 0 | 0.00 | −1.85 | 1/18 |

![Figure 2. Matched original Hausa minus variant token F1 on 18 images per variant family. The horizontal segments run from each point estimate to zero. The sample falls below the protocol threshold for paired confidence intervals.](../figures/paired-robustness-f1.png)

**Figure 2.** Matched original Hausa minus variant token F1 on 18 images per variant family. The horizontal segments run from each point estimate to zero. The sample falls below the protocol threshold for paired confidence intervals.

### Exploratory blinded semantic and language audit

The audit covered 120 answers from 20 images, with 20 answers per model–language group. The two reviewers agreed on all judgment fields and the applicable language reason for 98 answers on the first pass and recorded joint decisions for the remaining 22. Before consensus, semantic agreement was 112/120 (93.3%, image-bootstrap 95% interval 90.0% to 96.7%) with Cohen’s κ of 0.878 (0.813 to 0.937). Language agreement was 105/120 (87.5%, 82.5% to 92.5%) with κ of 0.567 (0.361 to 0.739). These estimates use the originally submitted first-pass dispositions.

Table 3 and Figure 3 show semantic correctness and language compliance separately, with pointwise 95% Wilson intervals. Among semantically determinate responses, the English and Hausa correct counts were 16/18 and 5/19 for Qwen, 17/19 and 3/19 for Gemma, and 17/18 and 0/20 for InternVL. Across the groups, the reviewers judged 58 responses correct, 55 incorrect, and seven uncertain. The InternVL Hausa interval ranged from 0.0% to 16.1%, illustrating the limited precision of the 20-image audit even when no response in a group received a correct judgment.

Among language-determinate responses, English and Hausa compliance counts were 18/18 and 13/17 for Qwen, 19/19 and 20/20 for Gemma, and 18/18 and 12/19 for InternVL. In the primary analysis, one Qwen Hausa language judgment was treated as uncertain because the influence of a disclosed AI consultation on the submitted judgment could not be established. Qwen Hausa compliance was 13/17 (76.5%, Wilson interval 52.7% to 90.4%). The as-submitted sensitivity analysis yielded 14/18 (77.8%, 54.8% to 91.0%), 1.31 percentage points higher. Semantic labels, first-pass agreement statistics, and the other five language groups were unchanged.

**Table 3.** Exploratory human audit on 20 planned responses per model and language. Correctness and compliance use determinate judgments for each dimension. Intervals are pointwise 95% Wilson intervals in percent. Counts of uncertain and language-indeterminate responses are shown separately.

| Model | Language | Correct / det. | Semantic CI | Sem. uncertain | Compliant / det. | Language CI | Lang. indet. | Lang. uncertain |
|----|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B | English | 16/18 | 67.2 to 96.9 | 2 | 18/18 | 82.4 to 100.0 | 2 | 0 |
| Qwen3.5-4B | Hausa | 5/19 | 11.8 to 48.8 | 1 | 13/17 | 52.7 to 90.4 | 2 | 1 |
| Gemma 4 E2B IT | English | 17/19 | 68.6 to 97.1 | 1 | 19/19 | 83.2 to 100.0 | 1 | 0 |
| Gemma 4 E2B IT | Hausa | 3/19 | 5.5 to 37.6 | 1 | 20/20 | 83.9 to 100.0 | 0 | 0 |
| InternVL3.5-4B Instruct | English | 17/18 | 74.2 to 99.0 | 2 | 18/18 | 82.4 to 100.0 | 2 | 0 |
| InternVL3.5-4B Instruct | Hausa | 0/20 | 0.0 to 16.1 | 0 | 12/19 | 41.0 to 80.9 | 0 | 1 |

![Figure 3. Exploratory semantic correctness and requested-language compliance. Points give conditional rates, lines give pointwise 95% Wilson intervals, and labels at right give determinate over planned counts. The language panel uses the approved uncertainty treatment for Task 4.](../figures/semantic-language-audit.png)

**Figure 3.** Exploratory semantic correctness and requested-language compliance. Points give conditional rates, lines give pointwise 95% Wilson intervals, and labels at right give determinate over planned counts. The language panel uses the approved uncertainty treatment for Task 4.

Pooled descriptive semantic counts were 50/55 determinate English responses and 8/58 determinate Hausa responses. English had five uncertain responses and Hausa had two. Assigning all uncertain responses to incorrect in one bound and correct in the other gives 50–55 out of 60 English responses and 8–10 out of 60 Hausa responses. Because outputs share images across models and languages, these pooled figures describe the audit. We do not report an independent-response confidence interval for them.

### Lexical scores versus semantic judgments

Table 4 and Figure 4 compare both types of measurement on the same 113 semantically determinate audit responses. Of the 58 answers rated correct, four matched the single reference under either exact-match rule. Raw and normalized exact match each missed 54/58 (93.1%) of the answers rated correct. All 55 answers rated incorrect had zero exact match. Token F1 was zero on 36/58 (62.1%) of the answers rated correct and positive on 9/55 (16.4%) of those rated incorrect. These counts describe the fixed audit sample, with multiple answers per image across checkpoints and languages. They show how often single-reference lexical scores and the two reviewers’ image-grounded judgments diverged on those items.

**Table 4.** Matched human and lexical outcomes for the 113 answers with a determinate semantic judgment. The seven semantically uncertain answers are outside these cross-tabulations. Token F1 is based on multiset token overlap.

| Semantic label | Answers | Raw EM hits | NEM hits | Positive token F1 | Zero token F1 |
|----------------|--------:|------------:|---------:|------------------:|--------------:|
| Correct        |      58 |           4 |        4 |                22 |            36 |
| Incorrect      |      55 |           0 |        0 |                 9 |            46 |

![Figure 4. Semantic correctness and normalized exact match on the same semantically determinate answers. Each group uses the same denominator for both bars.](../figures/automatic-vs-semantic.png)

**Figure 4.** Semantic correctness and normalized exact match on the same semantically determinate answers. Each group uses the same denominator for both bars.

### Post-hoc punctuation sensitivity

We rescored the frozen outputs and references symmetrically, removing one final ASCII period, question mark, or exclamation mark only when immediately preceded by a word character other than a decimal digit or underscore. The raw rescore preserves other characters and whitespace. The normalized rescore retains the approved NFC, lowercasing, and whitespace rules. A broader post-hoc check deleted every Unicode punctuation character, including internal marks. This rule can join words or alter numeric strings. We report the broader check in the appendix. Both analyses are descriptive.

In each language 586/602 references end in a period. In model order, 596, 235, and 475 English answers end without a period, question mark, or exclamation mark. Among pairs where the reference has a final mark, 580, 222, and 464 English answers lack one. After the terminal rescore the corresponding English NEM hit counts increase by 210, 127, and 198. Hausa increases by 10 for Qwen and is unchanged for Gemma and InternVL.

**Table 5.** Post-hoc terminal-punctuation sensitivity on the same 602 requests per model and language. Each triplet gives exact match (EM), normalized exact match (NEM), and mean token F1, expressed on a 0–100 scale.

| Model | Language | Primary EM / NEM / F1 | Post-hoc terminal EM / NEM / F1 |
|---|---|---:|---:|
| Qwen3.5-4B | English | 2.16 / 2.16 / 10.39 | 3.49 / 37.04 / 50.09 |
| Qwen3.5-4B | Hausa | 0.66 / 0.66 / 3.93 | 2.33 / 2.33 / 6.37 |
| Gemma 4 E2B IT | English | 1.33 / 1.33 / 12.13 | 22.43 / 22.43 / 38.13 |
| Gemma 4 E2B IT | Hausa | 0.50 / 0.50 / 4.97 | 0.50 / 0.50 / 5.58 |
| InternVL3.5-4B Instruct | English | 3.99 / 3.99 / 15.76 | 32.72 / 36.88 / 51.63 |
| InternVL3.5-4B Instruct | Hausa | 0.00 / 0.00 / 0.42 | 0.00 / 0.00 / 0.55 |

![Figure 5. Primary and post-hoc terminal-stripped normalized exact match on the same 602 requests per language and checkpoint. Segments connect the two scores and do not represent uncertainty intervals.](../figures/posthoc-punctuation-nem.png)

**Figure 5.** Primary and post-hoc terminal-stripped normalized exact match on the same 602 requests per language and checkpoint. Segments connect the two scores and do not represent uncertainty intervals.

### Post-hoc exact-match outcomes in the semantic audit

Of the 58 responses judged semantically correct in the exploratory audit, four were strict exact matches. The original normalized exact-match rule matched the same four. Of the 54 strict exact-match misses, 13 became normalized matches after terminal punctuation removal, all in English. The remaining 41 responses (34 English and seven Hausa) remained unmatched under both post-hoc punctuation rules. These unexplained lexical mismatches warrant future investigation.

**Table 6.** Exact-match outcomes among the 58 responses judged semantically correct in the 20-image audit. The first row uses the primary strict rule. The other rows show how the post-hoc rules affected the remaining responses.

| Scoring outcome | English | Hausa | Total |
|---|---:|---:|---:|
| Primary strict exact match | 3 | 1 | 4 |
| Additional NEM match after terminal stripping | 13 | 0 | 13 |
| Unexplained mismatch after both punctuation rules | 34 | 7 | 41 |

## Discussion

**Interpreting the English–Hausa contrast.** Every checkpoint had higher primary NEM and token F1 in E01 than E02. More audited E01 responses were judged correct in each model’s exploratory audit group. Terminal stripping increased the numerical NEM gap in all three comparisons, showing that its size is sensitive to the scoring rule. Question, requested response, and reference language vary jointly. With matching images and English instruction text in both conditions, the comparison describes the two protocols and does not separately identify differences in comprehension, response generation, visual grounding, or reference conventions.

**What lexical scores capture.** Single-reference exact match measures reproduction of one recorded answer. The post-hoc rescore isolates the effect of changing one comparison rule on fixed strings. Case and whitespace normalization may also be needed to match some pairs after punctuation removal. Terminal punctuation removal recovers some of the missed matches. The remaining 41 unexplained mismatches show the limits of that rescoring rule for representing semantic correctness in this sample. Token F1 offers partial credit, but overlap can be absent in a correct answer and present in an incorrect one. Reporting lexical and semantic measures together shows which conclusions depend on single-reference wording and which come from human judgment on the limited audit sample.

InternVL returned the extracted string `Kuma.` on 109 of 602 Hausa baseline requests across 79 images. The repetition was present in the raw continuations. None of these answers received exact-match credit or positive token F1. The cause was not established, and the subset was not exhaustively rated by human reviewers.

**Interpreting the variant comparisons.** Each baseline variant subset has at most one exact match, leaving little room for further decline. Exact-match counts did not change between prompts. Normalized answer strings often changed, and mean token F1 differed in five of six comparisons. The cross-author reviews established the eligibility of the question variants. The model answers to variants received no human evaluation for semantic correctness, so the observed lexical changes do not establish semantic robustness.

## Limitations

HaVQA uses translations of English-source questions and one reference per language. These data do not cover the range of Hausa dialects, registers, or original Hausa question formulation. We audited exact image identity across splits and documented prior use of 20 development images. Near-duplicate images, additional prior exposure, and foundation-model pretraining exposure remain unresolved. The English–Hausa contrast applies to three tested checkpoints with fixed decoding settings. It does not estimate the contribution of language, training data, or architecture in isolation.

The two variant families share 18 images and fall below the threshold for paired intervals. The separate answer audit drew 20 images and used two coauthors as reviewers. Narrow image coverage, broad Wilson intervals in several groups, and the one disclosed consultation constrain interpretation. We report pooled counts descriptively because the same images recur across models and languages. Conditional rates exclude uncertain semantic judgments and, for language compliance, both uncertain and language-indeterminate judgments. The post-hoc punctuation analyses measure sensitivity to text comparison rules. The analysis quantifies the 41 remaining lexical mismatches in the exploratory sample. Their causes remain open for future investigation.

All six length-limited responses yielded a usable answer, which was scored as observed. The study did not separately estimate the effect of the generation cap. Finally, the robustness judgments validate question variants and reference preservation. There is no human correctness assessment of the models’ answers to the variants.

## Ethical Considerations and AI-Assistance Disclosure

The two study authors drafted and cross-validated the Hausa variants and served as the only raters in the answer audit. Generative AI helped propose variant wording. Every retained variant received a separate review by the other author for meaning preservation, naturalness, visual answerability, and reference-answer preservation. AI-assisted, unblinded development observations informed rubric preparation and were kept outside the two-author audit. Generative AI also supported software development and preparation of this draft.

The authors submitted their first-pass answer judgments separately while model identities, automatic scores, and the other author’s labels were hidden. For one card, Shaibu Hassan reported making initial choices before consulting ChatGPT. The tool suggested a different requested-language label and an explanatory note. His submitted label matched the suggestion, and he could not determine its influence on his final label or note. Jibrin Abdullahi Dallatu reported completing his first pass without AI assistance. Both authors separately approved the exact consensus export and authorized unblinding after agreeing on the analysis treatment. They retained the original records and semantic judgment. The primary audit treats the affected language decision as uncertain, and the sensitivity analysis retains the submitted compliant label.

The dataset paper describes a CC BY-NC-SA 4.0 license, and the pinned Hugging Face card lists CC BY-SA 4.0 (Parida et al. 2023; HausaNLP 2024). The applicable terms for publishing original questions, reference answers, and derived variants remain unresolved. We have not independently established reproduction rights for the underlying Visual Genome images. We report aggregate findings and keep the source material and item-level research records in the private archive.

## Conclusion

Under the paired HaVQA protocol, all three checkpoints had higher English than Hausa primary lexical point estimates. The exploratory audit found more semantically correct English responses among determinate judgments in each model group. Terminal punctuation removal recovers some matches, while 41 human-rated correct responses remain unexplained lexical mismatches. The small Hausa variant study shows lexical sensitivity, while the wider question of semantic robustness remains open. These results support reporting lexical and semantic outcomes together, with their denominators and uncertainty visible.

## References

Abdulmumin, Idris, Satya Ranjan Dash, Musa Abdullahi Dawud, et al. 2022. “Hausa Visual Genome: A Dataset for Multi-Modal English to Hausa Machine Translation.” In *Proceedings of the Thirteenth Language Resources and Evaluation Conference*, edited by Nicoletta Calzolari, Frédéric Béchet, Philippe Blache, et al. European Language Resources Association. <https://aclanthology.org/2022.lrec-1.694/>.

Antol, Stanislaw, Aishwarya Agrawal, Jiasen Lu, et al. 2015. “VQA: Visual Question Answering.” *Proceedings of the IEEE International Conference on Computer Vision*, 2425–33. <https://visualqa.org/VQA_ICCV2015.pdf>.

Cohen, Jacob. 1960. “A Coefficient of Agreement for Nominal Scales.” *Educational and Psychological Measurement* 20 (1): 37–46. <https://doi.org/10.1177/001316446002000104>.

Google. 2026. *Gemma 4 E2B IT Checkpoint and Model Card*. Hugging Face. <https://huggingface.co/google/gemma-4-E2B-it/resolve/4adf15748de9e1a0097b6274cee9c15836c41c37/README.md>.

HausaNLP. 2024. *HausaVQA Dataset Card*. Hugging Face. <https://huggingface.co/datasets/HausaNLP/HausaVQA/blob/6aafa4bc724afbc7a804f5ed50fed370b074ee79/README.md>.

Ijebu, Funebi Francis, Yuanchao Liu, Chengjie Sun, et al. 2025. “Cross-Encoder-Based Semantic Evaluation of Extractive and Generative Question Answering in Low-Resourced African Languages.” *Technologies* 13 (3), 119. <https://doi.org/10.3390/technologies13030119>.

Mañas, Oscar, Benno Krojer, and Aishwarya Agrawal. 2024. “Improving Automatic VQA Evaluation Using Large Language Models.” *Proceedings of the AAAI Conference on Artificial Intelligence* 38 (5): 4171–79. <https://doi.org/10.1609/aaai.v38i5.28212>.

Marchisio, Kelly, Wei-Yin Ko, Alexandre Bérard, Théo Dehaze, and Sebastian Ruder. 2024. “Understanding and Mitigating Language Confusion in LLMs.” *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*. <https://aclanthology.org/2024.emnlp-main.380/>.

Mijiyawa, Ali, and Fatiha Sadat. 2025. “Multimodal Classification System for Hausa Using LLMs and Vision Transformers.” *Journal of the Digital Humanities Association of Southern Africa* 6 (2). <https://doi.org/10.55492/dhasa.v6i02.6737>.

Olufemi, Victor Tolulope, Oreoluwa Boluwatife Babatunde, Emmanuel Bolarinwa, and Kausar Yetunde Moshood. 2025. “Challenging Multimodal LLMs with African Standardized Exams: A Document VQA Evaluation.” In *Proceedings of the Sixth Workshop on African Natural Language Processing (AfricaNLP 2025)*, edited by David Ifeoluwa Adelani, Constantine Lignos, Henok Ademtew, et al. Association for Computational Linguistics. <https://doi.org/10.18653/v1/2025.africanlp-1.22>.

OpenGVLab. 2025. *InternVL3.5-4B Instruct Checkpoint and Model Card*. Hugging Face. <https://huggingface.co/OpenGVLab/InternVL3_5-4B-Instruct/tree/a3fd3158be4027880d91ccee80ea8089559e0896>.

Parida, Shantipriya, Idris Abdulmumin, Shamsuddeen Hassan Muhammad, et al. 2023. “HaVQA: A Dataset for Visual Question Answering and Multimodal Research in Hausa Language.” In *Findings of the Association for Computational Linguistics: ACL 2023*, edited by Anna Rogers, Jordan Boyd-Graber, and Naoaki Okazaki. Association for Computational Linguistics. <https://doi.org/10.18653/v1/2023.findings-acl.646>.

Pfeiffer, Jonas, Gregor Geigle, Aishwarya Kamath, et al. 2022. “XGQA: Cross-Lingual Visual Question Answering.” In *Findings of the Association for Computational Linguistics: ACL 2022*, edited by Smaranda Muresan, Preslav Nakov, and Aline Villavicencio. Association for Computational Linguistics. <https://doi.org/10.18653/v1/2022.findings-acl.196>.

Qwen. 2026. *Qwen3.5-4B Checkpoint and Model Card*. Hugging Face. <https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a>.

Romero, David, Chenyang Lyu, Haryo Akbarianto Wibowo, et al. 2024. “CVQA: Culturally-diverse Multilingual Visual Question Answering Benchmark.” *Advances in Neural Information Processing Systems* 37, 11479–11505. <https://doi.org/10.52202/079017-0366>.

Shah, Meet, Xinlei Chen, Marcus Rohrbach, and Devi Parikh. 2019. “Cycle-Consistency for Robust Visual Question Answering.” *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 6649–58. <https://openaccess.thecvf.com/content_CVPR_2019/papers/Shah_Cycle-Consistency_for_Robust_Visual_Question_Answering_CVPR_2019_paper.pdf>.

Tonja, Atnafu Lambebo, Srija Anand, Emilio Villa-Cueva, et al. 2026. “Afri-MCQA: Multimodal Cultural Question Answering for African Languages.” In *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, edited by Maria Liakata, Viviane P. Moreira, Jiajun Zhang, and David Jurgens. Association for Computational Linguistics. <https://doi.org/10.18653/v1/2026.acl-long.1869>.

Wilson, Edwin B. 1927. “Probable Inference, the Law of Succession, and Statistical Inference.” *Journal of the American Statistical Association* 22 (158): 209–12. <https://doi.org/10.1080/01621459.1927.10502953>.

## Appendix. Additional Results and Reproducibility

Table 7 gives the lexical scores split by model, requested language, and determinate semantic label. Figure 6 shows the baseline exact-match rates on their original scale.

**Table 7.** Human and lexical comparisons by checkpoint, language, and determinate semantic label. Mean token F1 uses a 0–100 scale. The empty InternVL Hausa correct stratum has no mean.

| Model | Language | Semantic label | Answers | Raw EM hits | NEM hits | Positive F1 | Zero F1 | Mean F1 |
|----|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B | English | Correct | 16 | 1 | 1 | 4 | 12 | 14.375 |
| Qwen3.5-4B | English | Incorrect | 2 | 0 | 0 | 1 | 1 | 33.3333 |
| Qwen3.5-4B | Hausa | Correct | 5 | 1 | 1 | 2 | 3 | 30.0 |
| Qwen3.5-4B | Hausa | Incorrect | 14 | 0 | 0 | 2 | 12 | 4.1558 |
| Gemma 4 E2B IT | English | Correct | 17 | 1 | 1 | 9 | 8 | 20.6752 |
| Gemma 4 E2B IT | English | Incorrect | 2 | 0 | 0 | 1 | 1 | 5.8824 |
| Gemma 4 E2B IT | Hausa | Correct | 3 | 0 | 0 | 1 | 2 | 22.2222 |
| Gemma 4 E2B IT | Hausa | Incorrect | 16 | 0 | 0 | 4 | 12 | 3.8675 |
| InternVL3.5-4B Instruct | English | Correct | 17 | 1 | 1 | 6 | 11 | 18.6275 |
| InternVL3.5-4B Instruct | English | Incorrect | 1 | 0 | 0 | 0 | 1 | 0.0 |
| InternVL3.5-4B Instruct | Hausa | Correct | 0 | 0 | 0 | 0 | 0 | — |
| InternVL3.5-4B Instruct | Hausa | Incorrect | 20 | 0 | 0 | 1 | 19 | 1.6667 |

![Figure 6. Operational normalized exact-match rates for the two baseline languages. Each bar is based on 602 pairs. See Table 1 for hit counts and Figure 1 for paired differences.](../figures/english_hausa.png)

**Figure 6.** Operational normalized exact-match rates for the two baseline languages. Each bar is based on 602 pairs. See Table 1 for hit counts and Figure 1 for paired differences.

The study uses the `reduced-v1` execution plan and the `reduced-01` returned runs. The approved cohort manifest, checkpoint revisions, model journals, and final reviewer dispositions are bound to the analysis by SHA-256 digests. The production journals are sealed and include the extracted answers, raw model continuations, run metadata, and recorded termination reasons. Private artifacts remain in the research archive pending a release decision. The public HaVQA release revision is specified in the dataset section.

### Broader post-hoc Unicode punctuation check

**Table 8.** Post-hoc deletion of all Unicode punctuation on the same 602 baseline requests per checkpoint and language. Values are percentages or mean token F1 on the 0–100 scale. Internal punctuation can carry meaning, so the table reports a scoring sensitivity.

| Model | Language | EM | NEM | Mean token F1 |
|---|---|---:|---:|---:|
| Qwen3.5-4B | English | 3.49 | 37.04 | 50.18 |
| Qwen3.5-4B | Hausa | 2.33 | 2.33 | 6.44 |
| Gemma 4 E2B IT | English | 22.59 | 22.59 | 38.37 |
| Gemma 4 E2B IT | Hausa | 0.50 | 0.50 | 5.64 |
| InternVL3.5-4B Instruct | English | 32.72 | 36.88 | 51.63 |
| InternVL3.5-4B Instruct | Hausa | 0.00 | 0.00 | 0.60 |
