# Verified results brief

## Three-model bilingual baseline

Raw and normalized exact match produced identical hit counts for every baseline group. Mean token F1 is the mean single-reference whitespace-token overlap on the 0–100 scale.

| Model | English exact hits / 602 | Hausa exact hits / 602 | English / Hausa token F1 | English minus Hausa normalized exact match, pp (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 13 (2.16%) | 4 (0.66%) | 10.39 / 3.93 | +1.50 (+0.48 to +2.72) |
| Gemma 4 E2B IT | 8 (1.33%) | 3 (0.50%) | 12.13 / 4.97 | +0.83 (−0.17 to +1.94) |
| InternVL3.5-4B Instruct | 24 (3.99%) | 0 (0.00%) | 15.76 / 0.42 | +3.99 (+2.56 to +5.56) |

All paired comparisons use 602 matched questions on 253 images. The approved bootstrap observed approximately 202 effective image groups per model. All three point estimates favor the English condition. The Gemma interval includes zero. Use percentage-point effects and pointwise intervals, and describe the three models as the measured checkpoints. The approved protocol disables significance tests. [Paired estimates](paired-english-hausa.csv) · [Full frozen analysis](analysis.json)

## Exploratory Hausa robustness

Each comparison uses the identical 18 images and original references within a model. The table reports **original Hausa minus variant**. Negative token-F1 differences indicate higher average overlap for the variant on this sample.

| Model | Orthographic NEM hits, original → variant | Paraphrase NEM hits, original → variant | Orthographic / paraphrase F1 gap, pp |
| --- | ---: | ---: | ---: |
| Qwen3.5-4B | 1 → 1 | 1 → 1 | −2.96 / −4.09 |
| Gemma 4 E2B IT | 0 → 0 | 0 → 0 | −1.65 / −4.99 |
| InternVL3.5-4B Instruct | 0 → 0 | 0 → 0 | 0.00 / −1.85 |

No prompt variant crossed the exact-match boundary on any of the 108 paired comparisons. Normalized answer strings still differed often. Depending on the model and family, the original and variant strings agreed for only 1–5 of 18 answers. The combination of sparse exact hits and changing strings makes zero exact-match differences weak evidence about robustness. All six intervals are unavailable at the approved 20-effective-image minimum. [Robustness pairs and answer agreement](paired-robustness.csv)

## Exploratory human audit

Each model–language group has 20 planned answers. Denominators below include determinate judgments for the stated dimension. Linguistically non-diagnostic responses and uncertainty stay visible in the machine-readable tables.

| Model | English semantic | Hausa semantic | English language | Hausa language |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 16/18 | 5/19 | 18/18 | 13/17 |
| Gemma 4 E2B IT | 17/19 | 3/19 | 19/19 | 20/20 |
| InternVL3.5-4B Instruct | 17/18 | 0/20 | 18/18 | 12/19 |

Coauthor review yielded 58 semantically correct, 55 incorrect and seven uncertain decisions. The observed semantic advantage of English appears in all three models on this 20-image sample. Wilson intervals are wide. For example, InternVL’s 0/20 Hausa semantic judgments gives a pointwise interval of approximately 0.0% to 16.1%. Language compliance and semantic correctness answer different questions. [Primary audit and Wilson intervals](primary-human-audit.csv) · [Coverage and machine-readable estimates](primary-audit.json)

The approved treatment of the one reported AI consultation changes Qwen’s Hausa language compliance from **14/18 (77.8%)** using the submitted choice to **13/17 (76.5%)** in the primary audit, a 1.31 percentage-point difference. The primary 95% Wilson interval is 52.7–90.4% and the sensitivity interval is 54.8–91.0%. The semantic decisions and other five language groups are unchanged. [Task 4 sensitivity](task4-language-sensitivity.json)

## Human versus automatic evaluation

On the same 113 semantically determinate audit answers, raw and normalized exact match each missed **54/58** responses judged semantically correct. No exact match occurred among the 55 answers judged incorrect. Token F1 was zero on **36/58** correct answers and positive on **9/55** incorrect answers. These pooled counts describe the fixed audited items, which include repeated assessments of each image across models and languages. They illustrate disagreement with the rubric without estimating population-wide metric accuracy. [Matched comparisons by model and language](automatic-vs-semantic.csv)

As submitted, semantic raw agreement was 112/120 (93.3%), κ = 0.878 (image-bootstrap 95% interval 0.813–0.937). Language raw agreement was 105/120 (87.5%), κ = 0.567 (95% interval 0.361–0.739). These values retain the original review provenance and precede consensus and the Task 4 analysis treatment. [First-pass verification](first-pass-agreement.json)

## Response and reference checks

Replaying extraction on all 3,720 continuations returned the recorded answer every time. Terminal punctuation is retained under the frozen lexical policy. In the English baseline, 586 of 602 references end in a period, question mark or exclamation mark. A reference ended in one of those marks when the answer did not for 580 Qwen, 222 Gemma and 464 InternVL responses. This measures a form difference. The human audit supplies separate evidence about whether the answer conveyed the correct meaning.

In the Hausa baseline, InternVL returned the same short string `Kuma.` on 109 of 602 requests across 79 images. This is a descriptive pattern in the generated output. Its cause is unknown.

## Figure captions for drafting

- **English and Hausa baselines.** Operational normalized exact-match percentages on the same 602 QA pairs per model. Raw exact match produced the same hit counts. [Figure](../figures/english_hausa.pdf)
- **Paired English–Hausa effect.** English minus Hausa operational normalized exact match in percentage points. Horizontal lines are pointwise image-clustered 95% percentile intervals. [Figure](../figures/confidence_intervals.pdf)
- **Matched robustness.** Original Hausa minus variant token F1, from 18 pairs per family. Negative values favor the variant on that sample. No intervals apply at the approved minimum effective image count. [Figure](../figures/paired-robustness-f1.pdf)
- **Exploratory semantic and language audit.** Conditional rates with pointwise Wilson 95% intervals. Labels at right give the determinate and planned denominators. The language panel uses the approved Task 4 treatment. [Figure](../figures/semantic-language-audit.pdf)
- **Metric and semantic agreement on matched answers.** Within each group, both percentages use exactly the same semantically determinate items. Annotations give the numerator and denominator. [Figure](../figures/automatic-vs-semantic.pdf)

## V3 post-hoc additions

See the [punctuation results](punctuation-sensitivity-full.csv) and the [aggregate match outcomes](../tables/semantic-audit-match-outcomes.csv). The 41 remaining lexical mismatches have no assigned explanations. The additional classification exercise is closed.
