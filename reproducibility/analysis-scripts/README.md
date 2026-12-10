# Manuscript analysis and plotting scripts

These source copies preserve the code used to prepare the tables, plot the exploratory comparisons, and conduct the post-hoc audit. They come from the reduced-v1 analysis workspaces in the development project. The original workspace paths in the source identify inputs and outputs for record-level provenance.

| Script | Original workspace | Inputs |
| --- | --- | --- |
| [`build_manuscript_tables.py`](build_manuscript_tables.py) | Reduced-v1 analysis root | Aggregate lexical and audit outputs, plus sealed runs for the matched variant comparison |
| [`replay_task4_treatment.py`](replay_task4_treatment.py) | Reduced-v1 analysis root | Author-approval records, audit inputs and sealed runs |
| [`audit_replay.py`](audit_replay.py) | v1 technical audit | Approved audits and sealed runs for record-level metric and punctuation replay |
| [`build_posthoc_artifacts.py`](build_posthoc_artifacts.py) | v3 manuscript | Aggregate and case-level audit inputs used to build the public sensitivity tables |
| [`plot_robustness.py`](plot_robustness.py) | Reduced-v1 analysis root | Public matched variant aggregate |
| [`build_figure6.py`](build_figure6.py) | v5 manuscript | Public bilingual baseline aggregate |

Use the [production environment](../production/README.md) for the Python and plotting dependencies. The recorded programs expect the original workspaces and some inputs require authorized private access. Run any replay in a disposable work area so output paths cannot replace released material. Keep record-level outputs in the authorized archive.

The two plotting scripts can also run on the distributed aggregates. For the English/Hausa baseline plot, place a copy of `build_figure6.py` in a scratch directory with a `figures` subdirectory and copy `results/baseline-lexical.csv` into `data/baseline-lexical.csv` there. For the variant plot, set the working directory to a scratch directory and copy `results/paired-robustness.csv` there under `artifacts/reduced-v1-analysis/manuscript-preparation/paired-robustness.csv`. The [public verifier](../README.md) checks approved package integrity directly from the published files.
