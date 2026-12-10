# HausaVision production code and configurations

This directory distributes the HausaVision inference, data-integrity, review, scoring and analysis code together with the reduced-v1 configuration. The copied source, tools, synthetic tests and environment files come from development commit `244ecd19d427db1850c6b537d87d7a01573cd78a`. The [approved design record](../../methodology/approved-design-record.json) records the matching digests for [`confirmatory-reduced.toml`](configs/confirmatory-reduced.toml) and [`analysis-plan.toml`](configs/analysis-plan.toml). The [approved protocol](../../methodology/APPROVED_PROTOCOL.md) describes the realized separate 20-image audit and exploratory scope of the variant comparisons. The runner uses `confirmatory` mode for approval and sealing.

## Install and check

From this directory, use `uv` with Python 3.11–3.13. The lockfile covers the core package and development tools. These checks use synthetic test inputs and do not download data or load model weights.

```sh
uv sync --locked
uv run --locked hausavision --help
uv run --locked pytest
```

The [model requirement files](requirements/) describe separate GPU environments for Qwen, Gemma and InternVL. The [production execution record](../../results/production-execution-aggregate.json) records the precise installed versions, hardware, decoding settings and checkpoint revisions for the study. Consult each upstream model's terms before downloading weights.

## Reproducibility scope

The [public verifier](../README.md) checks distributed aggregates independently of inference. The [`src/hausavision` package](src/hausavision/) and [`tools`](tools/) expose the implementation and empty review templates for inspection. Access to authorized dataset inputs, study-specific manifests, sealed predictions and individual review records is required to replay full production inference and scoring. Those records and model weights are held outside this repository. A local file path in a pinned configuration identifies a dependency from the original study, while the public checks use the released aggregate inputs.

HausaVision software here is distributed under the [Apache License, Version 2.0](../LICENSE). This license applies to the software files. Dataset and checkpoint terms remain with their respective rights holders.
