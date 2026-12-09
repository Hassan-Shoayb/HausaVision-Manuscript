# Reproducibility materials

The [verified aggregates](../results/) and [statistical methods](../methodology/STATISTICAL_METHODS.md) support independent checks of the published counts, tables, and stated interval settings. Full generation and record-level replay require the original sealed runs and licensed HaVQA inputs in the research archive.

## Verify the publication package

Run from the repository root with the standard Python runtime.

    python3 -B reproducibility/verify_results.py

This checks the complete checksum manifest, all eight tables against the approved aggregate inputs, six figure sets and captions, the bibliography, and file links. [Source bindings](../documentation/SOURCE_BINDINGS.json) record where the files originated.

## Build the manuscript

Use Tectonic or a standard LaTeX installation with BibTeX. The local ACL and BibTeX styles are in the manuscript directory. The standard article class and fonts are supplied by the TeX distribution.

    cd manuscript
    tectonic -X compile --untrusted manuscript.tex

To verify the tracked file digests after compiling, write the generated PDF and intermediates to an external build directory using --outdir.

## Use the scoring code

The [Python source subset](src/hausavision/) is copied from the experimental repository. It contains answer extraction, single-reference exact match and token F1, paired bootstrap analysis, and agreement calculations. It loads with PYTHONPATH set to reproducibility/src from the repository root. The portable subset uses the Python standard library. [Environment requirements](requirements.txt) document the supported Python range. The [production aggregate](../results/production-execution-aggregate.json) contains the recorded model runtime versions and pinned model revisions.

The full inference CLI, model adapters, sealed-run validator, private manifests, and per-item predictions are maintained separately. The source subset is scoped to scoring and verification.
