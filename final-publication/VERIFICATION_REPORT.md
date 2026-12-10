# HausaVision final publication verification

**10 December 2026.** The request records Shaibu Hassan and Jibrin Abdullahi Dallatu’s approval of manuscript v5 for submission. This package finalizes the running header on the approved manuscript.

| Check | Verified outcome |
|---|---|
| Running header | All ten pages display **Beyond English: Hausa Visual Question Answering** on the left. The draft notice is absent from every page. The header rule, typography and footers match v5. |
| LaTeX source | The diff consists of lines 31 and 32, which define the running header. The complete document body is byte-identical to v5. Its SHA-256 is 6375d0b51f81d2a4a666a2518c6cfe78edc81975be55eaaf783c2038124e152a. |
| Scientific content | The entire document body, including its author block, abstract, numerical results, methodology, tables, captions, disclosures and conclusions, is unchanged. All six figure PDFs and the bibliography are byte-identical to v5. |
| Build | pdfTeX 1.40.25 and BibTeX rebuilt a ten-page two-column A4 PDF. The final pass reported no overfull boxes, unresolved references, or citation and package warnings. It retained 25 underfull text notices. |
| Rendered review | All ten pages were rendered at 144 dpi and inspected. After removing the running-header strings, extracted text matched v5 on each page. The pixel differences on every page were confined to the header text band at rows 56–72. |
| Original materials | All files listed in the [v5 checksums](../manuscript-draft-v5/SHA256SUMS) retain their recorded bytes. |

[Final PDF](manuscript.pdf) · [LaTeX source](manuscript.tex) · [Bibliography](references.bib) · [Figures](figures/) · [Final file checksums](SHA256SUMS)

The PDF is 286,444 bytes. SHA-256 is 9d124c2a85a095ca3a3089f7589aa16ec89f4b304d322899cf4f648a43ceb1f9.

## Rebuild

Compile from this directory with a standard LaTeX distribution that includes pdfLaTeX, BibTeX, mathptmx, helvet, microtype, booktabs, array, graphicx, xcolor, enumitem, fancyhdr, titlesec, caption, natbib, placeins and hyperref. The bibliography style is plainnat.

    pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape manuscript.tex
    bibtex manuscript
    pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape manuscript.tex
    pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape manuscript.tex
    pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape manuscript.tex
