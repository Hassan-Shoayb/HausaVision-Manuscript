"""Verify the public HausaVision preprint and aggregate research package."""

import csv
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parents[1]
MANUSCRIPT = HERE / "manuscript"
FINAL = HERE / "final-publication"
PRODUCTION = HERE / "reproducibility" / "production"
PREP = HERE / "results"
TABLES = HERE / "tables"
FIGURES = HERE / "figures"
TABLE_NAMES = (
    "01-baseline", "02-robustness", "03-human-audit", "04-lexical-vs-semantic",
    "05-terminal-punctuation", "06-semantic-match-outcomes", "07-detail-by-semantic-label", "08-unicode-punctuation",
)
TABLE_LABELS = ("baseline", "robust", "audit", "metric", "punctuation", "mismatch", "detail", "unicode-punctuation")


def rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def md_rows(text, number):
    table = text.split(f"**Table {number}.**", 1)[1].split("\n\n", 1)[1]
    lines = table.strip().splitlines()[2:]
    result = []
    for line in lines:
        if not line.startswith("|"):
            break
        result.append(tuple(cell.strip().replace("−", "-").replace("\\", "")
                            for cell in line.strip("|").split("|")))
    return result


def tex_rows(text, label):
    beg = text.index(r"\label{tab:" + label + "}")
    table = text[:beg].rsplit(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
    return [tuple(cell.strip().replace(r"\%", "%").replace("$-$", "-").replace("$", "").replace("---", "—")
                  for cell in line.split("&"))
            for line in table.split(r"\\") if line.strip()]


def primary_tables():
    baseline = {(r["model"], r["language"]): r for r in rows(PREP / "baseline-lexical.csv")}
    table1 = []
    for row in rows(PREP / "paired-english-hausa.csv"):
        groups = [baseline[row["model"], language] for language in ("English", "Hausa")]
        assert all(r["n"] == row["pairs"] and r["raw_em_hits"] == r["normalized_em_hits"] for r in groups)
        em = [f"{r['raw_em_hits']}/{r['n']} ({int(r['raw_em_hits'])/int(r['n']):.2%})" for r in groups]
        gap = f"{float(row['gap']):+.2f} [{row['lower']}, {row['upper']}]"
        table1.append((row["model"], *em, *(r["token_f1"] for r in groups), gap))
    table2 = [(r["model"], r["variant"], r["pairs"], f"{r['baseline_hits']} / {r['variant_hits']}",
               r["exact_gap_pp"], r["f1_gap_pp"], r["answer_agreement"])
              for r in rows(PREP / "paired-robustness.csv")]
    table3 = [tuple(r[k] for k in ("model", "language", "semantic", "semantic_ci", "semantic_uncertain",
                                   "compliance", "language_ci", "indeterminate", "language_uncertain"))
              for r in rows(PREP / "primary-human-audit.csv")]
    source_rows = rows(PREP / "automatic-vs-semantic.csv")
    metrics = ("n", "raw_exact_matches", "normalized_exact_matches", "positive_f1", "zero_f1")
    table4 = [(label.capitalize(), *(str(sum(int(r[k]) for r in source_rows if r["human_label"] == label))
                                     for k in metrics)) for label in ("correct", "incorrect")]
    table7 = [(r["model"], r["language"], r["human_label"].capitalize(),
               *(r[k] for k in metrics), r["mean_f1_pct"] or "—") for r in source_rows]
    return {1: table1, 2: table2, 3: table3, 4: table4, 7: table7}


def check_checksums():
    entries = {}
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        checksum, path = line.split("  ", 1)
        assert re.fullmatch(r"[0-9a-f]{64}", checksum)
        assert not Path(path).is_absolute() and ".." not in Path(path).parts and path not in entries
        entries[path] = checksum
    files = {str(path.relative_to(HERE)) for path in HERE.rglob("*") if path.is_file() and ".git" not in path.relative_to(HERE).parts}
    assert files == set(entries) | {"SHA256SUMS"}
    for path, expected in entries.items():
        assert digest(HERE / path) == expected, path
    return len(entries)


def verify_tables(tex, md):
    published = rows(TABLES / "punctuation-sensitivity.csv")
    punctuation = rows(PREP / "punctuation-sensitivity-full.csv")
    labels = ("primary", "posthoc_terminal", "posthoc_unicode_p")
    metrics = ("em", "nem", "token_f1")
    columns = {label: [f"{label}_{metric}_pct" for metric in metrics] for label in labels}
    assert len(published) == len(punctuation) == 6
    for display, source in zip(published, punctuation, strict=True):
        assert display["language"] == source["language"] and display["requests"] == source["eligible"]
        for group in columns.values():
            for col in group:
                assert f"{float(source[col]):.2f}" == display[col]
    expected = primary_tables()
    expected[5] = [(r["model"], r["language"], *(" / ".join(r[k] for k in columns[label]) for label in labels[:2]))
                   for r in published]
    expected[8] = [(r["model"], r["language"], *(r[k] for k in columns["posthoc_unicode_p"])) for r in published]
    summary = rows(TABLES / "semantic-audit-match-outcomes.csv")
    expected[6] = [tuple(row[k] for k in ("scoring_outcome", "English", "Hausa", "Total")) for row in summary]
    for language, outcomes in {"English": (3, 13, 34), "Hausa": (1, 0, 7), "Total": (4, 13, 41)}.items():
        assert tuple(int(row[language]) for row in summary) == outcomes
    aggregate = json.loads((PREP / "matched-metric-totals.json").read_text())
    assert sum(int(row["Total"]) for row in summary) == aggregate["correct"]["n"]
    assert int(summary[0]["Total"]) == aggregate["correct"]["raw_exact_matches"]

    for number, (name, label) in enumerate(zip(TABLE_NAMES, TABLE_LABELS, strict=True), 1):
        fragment = (TABLES / f"table-{name}.tex").read_text().strip()
        assert fragment in tex, name
        assert tex_rows(fragment, label) == expected[number], (name, tex_rows(fragment, label), expected[number])
        assert md_rows(md, number) == expected[number], name


def check_manuscript(tex, md):
    graphics = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", tex)
    assert len(set(graphics)) == len(graphics) == 6
    for name in graphics:
        for extension in (".pdf", ".png", ".svg"):
            assert (MANUSCRIPT / name).with_suffix(extension).is_file(), name
    captions = (FIGURES / "FIGURE_CAPTIONS.md").read_text()
    matches = re.findall(r"^\*\*Figure \d+\.\*\* (.+)$", md, re.M)
    assert len(matches) == 6 and all(caption in captions for caption in matches)

    bib = (MANUSCRIPT / "references.bib").read_text()
    keys = re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib)
    assert len(keys) == len(set(keys))
    cited = {key.strip() for group in re.findall(r"\\cite[tp]?(?:\[[^]]*\])*\{([^}]+)\}", tex)
             for key in group.split(",")}
    assert cited and cited <= set(keys), cited - set(keys)
    assert not (MANUSCRIPT / "acl.sty").exists()
    assert (MANUSCRIPT / "acl_natbib.bst").is_file()
    abstract = (MANUSCRIPT / "abstract.txt").read_text().strip()
    meta = json.loads((MANUSCRIPT / "submission-metadata.json").read_text())
    assert abstract == meta["abstract"] and abstract in md and abstract.replace("–", "--") in tex
    assert meta["corresponding_author"] is None
    canonical = [(a["name"], a["orcid"].rsplit("/", 1)[1]) for a in meta["authors"]]
    assert canonical == [("Shaibu Hassan", "0009-0004-8283-462X"), ("Jibrin Abdullahi Dallatu", "0009-0000-0084-5140")]
    details = (HERE / "documentation" / "AUTHOR_DETAILS.md").read_text()
    for value in ("Hassan Shaibu", "Jibrin Abdullahi Dallatu", "0009-0004-8283-462X", "0009-0000-0084-5140",
                  "Yobe State Information Technology Development Agency", "Center for Artificial Intelligence & Robotics",
                  "Faculty of Artificial Intelligence Technologies", "ITMO University", "dallatuh@itmo.ru"):
        assert value in details
    print(f"Checked six figure assets and captions, {len(cited)} cited keys, archived LaTeX bibliography style, abstract, and byline metadata.")


def check_final_manuscript():
    entries = {}
    for line in (FINAL / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        assert re.fullmatch(r"[0-9a-f]{64}", checksum)
        assert not Path(name).is_absolute() and ".." not in Path(name).parts and name not in entries
        entries[name] = checksum
    assert set(entries) | {"SHA256SUMS"} == {
        path.relative_to(FINAL).as_posix() for path in FINAL.rglob("*") if path.is_file()
    }
    for name, checksum in entries.items():
        assert digest(FINAL / name) == checksum, name
    tex = (FINAL / "manuscript.tex").read_text()
    figures = re.findall(r"\\includegraphics\[[^]]*\]\{([^}]+)\}", tex)
    assert len(set(figures)) == len(figures) == 6
    assert all(figure in entries and Path(figure).parent == Path("figures") for figure in figures)
    key_groups = re.findall(r"\\cite[tp]?(?:\[[^]]*\])*\{([^}]+)\}", tex)
    cited = {key.strip() for group in key_groups for key in group.split(",")}
    keys = re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", (FINAL / "references.bib").read_text())
    assert len(keys) == len(set(keys)) and cited and cited <= set(keys)
    return {FINAL / name for name in (*figures, "manuscript.pdf")}


def check_production_configs():
    approved = json.loads((HERE / "methodology" / "approved-design-record.json").read_text())
    hashes = approved["inference"]["hashes"]
    assert digest(PRODUCTION / "configs" / "confirmatory-reduced.toml") == hashes["configuration_sha256"]
    assert digest(PRODUCTION / "configs" / "analysis-plan.toml") == hashes["analysis_plan_sha256"]


def check_package_scope(final_pdfs):
    blank_templates = {PRODUCTION / name for name in (
        "src/hausavision/annotation_form.html",
        "tools/answer_review.html",
        "tools/two_author_variants.html",
    )}
    bindings = json.loads((HERE / "documentation" / "SOURCE_BINDINGS.json").read_text())
    assert bindings["manuscript_authority"] == "manuscript-draft-v3"
    for name, binding in bindings["files"].items():
        if binding["kind"].startswith("verbatim"):
            assert digest(HERE / name) == binding["original_sha256"], name
    for path in HERE.rglob("*"):
        if ".git" in path.relative_to(HERE).parts:
            continue
        assert not path.is_symlink(), str(path)
        if not path.is_file():
            continue
        if path.suffix.lower() in {".png", ".svg", ".pdf"}:
            assert path.parent == FIGURES or path == MANUSCRIPT / "manuscript.pdf" or path in final_pdfs
        if (path.suffix in {".jsonl", ".parquet", ".jpg", ".jpeg", ".webp", ".svgz", ".ipynb"}
                or path.suffix == ".html" and path not in blank_templates):
            raise AssertionError(str(path))
        if path.suffix not in {".md", ".json", ".csv", ".tex", ".bib"}:
            continue
        contents = path.read_text()
        for url in re.findall(r"\[[^\]]+\]\(([^)]+)\)", contents):
            if url.startswith(("https://", "http://", "mailto:", "#")):
                continue
            assert (path.parent / url.split("#", 1)[0]).exists(), (path, url)
        assert not re.search(r"/Users/[^/]+/|/home/[^/]+/|hv-review-v1-[0-9a-f]{32}|-----BEGIN [A-Z ]*PRIVATE KEY-----", contents), path


def main():
    count = check_checksums()
    tex = (MANUSCRIPT / "manuscript.tex").read_text()
    md = (MANUSCRIPT / "manuscript.md").read_text()
    verify_tables(tex, md)
    check_manuscript(tex, md)
    check_package_scope(check_final_manuscript())
    check_production_configs()
    print(f"Verified {count} SHA-256 digests, eight archived tables against aggregate evidence, "
          "the final manuscript package, approved production configs, and portable paths.")


if __name__ == "__main__":
    main()
