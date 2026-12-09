# Eight canonical manuscript tables and their source data

Each standalone LaTeX fragment comes from the v3 body with its caption, label, formatting and values. Compile the fragments within the canonical manuscript preamble. The underlying data supplied here are aggregate outputs.

| Table | LaTeX fragment | CSV or aggregate source |
|---|---|---|
| 1. Bilingual baseline | [LaTeX](../tables/table-01-baseline.tex) | [Baseline lexical scores](../results/baseline-lexical.csv) and [paired intervals](../results/paired-english-hausa.csv) |
| 2. Hausa variant comparisons | [LaTeX](../tables/table-02-robustness.tex) | [Paired robustness](../results/paired-robustness.csv) |
| 3. Exploratory human audit | [LaTeX](../tables/table-03-human-audit.tex) | [Human audit](../results/primary-human-audit.csv) and [full-precision group counts](../results/HUMAN_AUDIT_PER_MODEL.csv) |
| 4. Pooled lexical versus semantic outcomes | [LaTeX](../tables/table-04-lexical-vs-semantic.tex) | [Stratified source CSV](../results/automatic-vs-semantic.csv) and [pooled aggregates](../results/matched-metric-totals.json) |
| 5. Terminal punctuation sensitivity | [LaTeX](../tables/table-05-terminal-punctuation.tex) | [V3 publication CSV](../tables/punctuation-sensitivity.csv) and [full sensitivity data](../results/punctuation-sensitivity-full.csv) |
| 6. Aggregate exact-match outcomes | [LaTeX](../tables/table-06-semantic-match-outcomes.tex) | [Aggregate outcomes](../tables/semantic-audit-match-outcomes.csv) |
| 7. Breakdown by semantic label | [LaTeX](../tables/table-07-detail-by-semantic-label.tex) | [Automatic versus semantic](../results/automatic-vs-semantic.csv) |
| 8. Unicode punctuation sensitivity | [LaTeX](../tables/table-08-unicode-punctuation.tex) | [V3 publication CSV](../tables/punctuation-sensitivity.csv) and [full sensitivity data](../results/punctuation-sensitivity-full.csv) |

See the [statistical guide](../methodology/STATISTICAL_METHODS.md) for units, coverage and interval rules.
