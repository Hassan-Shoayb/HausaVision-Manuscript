# Reproducibility materials

The [verified aggregates](../results/) and [statistical methods](../methodology/STATISTICAL_METHODS.md) support independent checks of the published counts, tables, and stated interval settings. Full generation and record-level replay require the original sealed runs and licensed HaVQA inputs in the research archive.

## Verify the publication package

Run from the repository root with the standard Python runtime.

    python3 -B reproducibility/verify_results.py

This checks the complete checksum manifest, all eight tables against the approved aggregate inputs, six figure sets and captions, the bibliography, and file links. [Source bindings](../documentation/SOURCE_BINDINGS.json) record where the files originated.

## Build the manuscript

The [final preprint](../final-publication/) uses the standard `article` class and `plainnat` bibliography style. Follow the [pdfLaTeX and BibTeX build instructions](../final-publication/VERIFICATION_REPORT.md#rebuild) in a copy of that directory so the published PDF and its checksums stay intact.

### Rebuild the earlier v3 snapshot

Use a temporary copy of `manuscript/` and `figures/`, keeping them as sibling directories. The v3 source requires [ACL's `acl.sty` at revision `d5adc823ff0f80f98c80405ca0ab66c68e684409`](https://raw.githubusercontent.com/acl-org/acl-style-files/d5adc823ff0f80f98c80405ca0ab66c68e684409/acl.sty). From the temporary `manuscript/` directory, fetch the official copy, verify it, and compile.

```sh
curl --fail --location --output acl.sty https://raw.githubusercontent.com/acl-org/acl-style-files/d5adc823ff0f80f98c80405ca0ab66c68e684409/acl.sty
printf '%s  %s\n' '19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de' 'acl.sty' | shasum -a 256 -c -
tectonic -X compile --untrusted manuscript.tex
```

The [upstream ACL repository](https://github.com/acl-org/acl-style-files/tree/d5adc823ff0f80f98c80405ca0ab66c68e684409) supplies `acl.sty` for manuscript preparation. A standalone redistribution grant was not verified, so the current release uses the pinned upstream reference. The bundled [`acl_natbib.bst`](../manuscript/acl_natbib.bst) retains its original redistribution notice under the [LaTeX Project Public License](https://www.latex-project.org/lppl/).

## Use the scoring code

The [Python source subset](src/hausavision/) is copied from the experimental repository. It contains answer extraction, single-reference exact match and token F1, paired bootstrap analysis, and agreement calculations. It loads with PYTHONPATH set to reproducibility/src from the repository root. The portable subset uses the Python standard library. [Environment requirements](requirements.txt) document the supported Python range. The [production aggregate](../results/production-execution-aggregate.json) contains the recorded model runtime versions and pinned model revisions.

The [production snapshot](production/) includes the inference CLI, model adapters, sealed-run validator, approved configuration and analysis plan, dependency lockfile, per-model requirements, and synthetic tests. The study-specific manifests and per-item predictions remain in the research archive.

The [manuscript analysis and plotting scripts](analysis-scripts/) document the approved-output preparation and post-hoc replay. Two plots can be regenerated using the released aggregate CSV inputs.
