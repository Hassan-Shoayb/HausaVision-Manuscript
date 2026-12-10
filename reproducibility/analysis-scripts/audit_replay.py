"""Read-only replay of primary scoring and two explicit post-hoc sensitivity rules."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean
from unicodedata import category

from hausavision.config import file_digest
from hausavision.evaluation import ANSWER_REVIEW_KEYS, evaluate_predictions, normalize_answer, token_f1
from hausavision.evidence import replay_answer, verify_run
from tools.review_answers import apply_two_author_ratings

DEST = Path(__file__).resolve().parent
PRODUCTION = Path("runs/returned-exploratory/reduced-01")
BUNDLE = Path("data/private-independent-review/reduced-v1")
RELEASE = BUNDLE / "final-author-approval-2026-12-08"
SAMPLE = Path("runs/approved/reduced-sample/answer-audit-qa-ids.json")
RATINGS = BUNDLE / "two-author-ratings.json"
LEXICAL = Path("artifacts/reduced-v1-analysis/lexical/condition_scores.csv")
MODELS = ("qwen", "gemma", "internvl")
CONDITIONS = {"english_image": "English", "hausa_image": "Hausa"}
STOP_MARKS = ".!?"
TERMINAL = re.compile(r"(?<=[^\W\d_])[.!?](?=\s*\Z)")


def parse_output_dir():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEST)
    return parser.parse_args().output_dir


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_runs():
    preflight = read_json(RELEASE / "preflight-verification.json")
    checks = {Path(row["sealed_journal"]): row for row in preflight["checked_runs"]}
    records, seals, approval = [], [], set()
    for model in MODELS:
        path = PRODUCTION / model / "predictions.jsonl"
        receipt = checks[path]
        seal = receipt["seal_sha256"]
        run = verify_run(path, seal_sha256=seal)
        assert len(run.records) == 1240 and all(row["status"] == "ok" and row["answer"] for row in run.records)
        assert all(replay_answer(row, fixture=False) == row["answer"] for row in run.records)
        assert file_digest(Path(receipt["archive"])) == receipt["archive_sha256"]
        approval.add(run.manifest["snapshot"]["approval"]["sha256"])
        seals.append(seal)
        records.extend(run.records)
    assert len(records) == 3720 and len(approval) == 1
    return records, seals, approval.pop()


def all_punctuation_removed(text):
    return "".join(ch for ch in text if not category(ch).startswith("P"))


def normal_all_punctuation_removed(text):
    # NFC again after deletion brings any newly adjacent combining mark back to NFC.
    return normalize_answer(all_punctuation_removed(normalize_answer(text)))


def terminal_removed(text):
    return TERMINAL.sub("", text)


def terminal_normalized(text):
    return normalize_answer(text, strip_terminal_punctuation=True)


def marks(text, punctuation_kind):
    return bool(text.rstrip()) and punctuation_kind(text.rstrip()[-1])


def final_ascii_mark(text):
    return marks(text, lambda char: char in STOP_MARKS)


def final_unicode_punctuation(text):
    return marks(text, lambda char: category(char).startswith("P"))


def variant_metrics(row, raw, normal, *, remove_empty_credit):
    answer, reference = row["answer"], row["reference"]
    norm_a, norm_r = normal(answer), normal(reference)
    if remove_empty_credit and not (norm_a and norm_r):
        return False, False, 0.0
    return raw(answer) == raw(reference), norm_a == norm_r, token_f1(norm_a, norm_r)


def metrics(scores):
    return {
        "primary": [(r["raw_exact_match"], r["normalized_exact_match"], r["token_f1"]) for r in scores],
        "posthoc_terminal": [variant_metrics(r, terminal_removed, terminal_normalized, remove_empty_credit=True) for r in scores],
        "posthoc_unicode_p": [variant_metrics(r, all_punctuation_removed, normal_all_punctuation_removed, remove_empty_credit=True) for r in scores],
    }


def summarize_group(model, condition, scores, archived):
    assert len(scores) == 602
    answers = [row["answer"] for row in scores]
    refs = [row["reference"] for row in scores]
    m = metrics(scores)
    primary = m["primary"]
    n = len(scores)
    result = {
        "model": model, "language": CONDITIONS[condition], "eligible": n,
        "ref_final_ascii_dot_question_exclamation": sum(map(final_ascii_mark, refs)),
        "ref_final_any_unicode_p": sum(map(final_unicode_punctuation, refs)),
        "ref_final_period": sum(value.rstrip().endswith(".") for value in refs),
        "ref_final_question_mark": sum(value.rstrip().endswith("?") for value in refs),
        "ref_final_exclamation_mark": sum(value.rstrip().endswith("!") for value in refs),
        "ref_any_unicode_p": sum(any(category(c).startswith("P") for c in value) for value in refs),
        "ref_unicode_p_before_last_char": sum(any(category(c).startswith("P") for c in value.rstrip()[:-1]) for value in refs),
        "answer_lacks_final_ascii_mark": n - sum(map(final_ascii_mark, answers)),
        "answer_lacks_final_any_unicode_p": n - sum(map(final_unicode_punctuation, answers)),
        "ref_has_ascii_mark_answer_lacks": sum(final_ascii_mark(ref) and not final_ascii_mark(ans) for ans, ref in zip(answers, refs)),
        "ref_has_unicode_p_answer_lacks": sum(final_unicode_punctuation(ref) and not final_unicode_punctuation(ans) for ans, ref in zip(answers, refs)),
        "posthoc_removed_all_p_answer_empty": sum(not normal_all_punctuation_removed(answer) for answer in answers),
        "posthoc_removed_all_p_reference_empty": sum(not normal_all_punctuation_removed(ref) for ref in refs),
    }
    for policy, values in m.items():
        em, nem, f1 = zip(*values)
        result.update({
            f"{policy}_em_hits": sum(em), f"{policy}_em_pct": 100 * mean(em),
            f"{policy}_nem_hits": sum(nem), f"{policy}_nem_pct": 100 * mean(nem),
            f"{policy}_token_f1_pct": 100 * mean(f1),
        })
        if policy != "primary":
            result.update({
                f"{policy}_delta_em_pp": 100 * (mean(em) - mean(row[0] for row in primary)),
                f"{policy}_delta_nem_pp": 100 * (mean(nem) - mean(row[1] for row in primary)),
                f"{policy}_delta_f1_pp": 100 * (mean(f1) - mean(row[2] for row in primary)),
                f"{policy}_nem_recovered": sum(not old[1] and new[1] for old, new in zip(primary, values)),
                f"{policy}_nem_lost": sum(old[1] and not new[1] for old, new in zip(primary, values)),
            })
    fields = ("raw_exact_match", "normalized_exact_match", "token_f1")
    assert all(abs(mean(row[i] for row in primary) - float(archived[field])) < 1e-14 for i, field in enumerate(fields))
    return result


def audit_cases(scores, seals, approval):
    assert file_digest(SAMPLE) == read_json(Path("runs/approved/reduced-inference-decision.json"))["answer_audit_sha256"]
    sample = set(read_json(SAMPLE))
    chosen = [row for row in scores if row["qa_id"] in sample]
    assert len(chosen) == 120 and len({row["image_id"] for row in chosen}) == 20
    joined, ratings = apply_two_author_ratings(
        chosen, RATINGS, approval_sha256=approval, sample_sha256=file_digest(SAMPLE), seal_sha256s=seals,
    )
    assert Counter(row["semantic_correct"] for row in joined) == {True: 58, False: 55, None: 7}
    selected = sorted((row for row in joined if row["semantic_correct"] is True),
                      key=lambda r: (r["condition"] != "english_image", r["qa_id"], MODELS.index(r["model"])))
    results = []
    for i, row in enumerate(selected, 1):
        key = tuple(row[field] for field in ANSWER_REVIEW_KEYS)
        rating = ratings[key]
        assert rating["dispositions"]["semantic"] == "correct"
        assert row["raw_exact_match"] == row["normalized_exact_match"]
        results.append(row | {
            "case_id": f"A{i:02d}", "task_id": rating["task_id"],
            "posthoc_terminal_nem": variant_metrics(row, terminal_removed, terminal_normalized, remove_empty_credit=True)[1],
            "posthoc_unicode_p_nem": variant_metrics(row, all_punctuation_removed, normal_all_punctuation_removed, remove_empty_credit=True)[1],
        })
    assert sum(r["normalized_exact_match"] for r in results) == 4
    return results


def main():
    output_dir = parse_output_dir()
    records, seals, approval = read_runs()
    baseline = [row for row in records if row["condition"] in CONDITIONS]
    scores = evaluate_predictions(baseline, confirmatory=True)
    assert len(scores) == 3612
    with LEXICAL.open(encoding="utf-8", newline="") as file:
        archived = {(r["model"], r["condition"]): r for r in csv.DictReader(file)}
    groups = [
        summarize_group(model, condition,
                        [r for r in scores if (r["model"], r["condition"]) == (model, condition)],
                        archived[model, condition])
        for model in MODELS for condition in CONDITIONS
    ]
    write_csv(output_dir / "PUNCTUATION_SENSITIVITY_ANALYSIS.csv", groups)
    cases = audit_cases(scores, seals, approval)
    results = Counter((r["model"], r["condition"], r["normalized_exact_match"], r["posthoc_terminal_nem"], r["posthoc_unicode_p_nem"])
                      for r in cases)
    print("Replayed 3,720 sealed predictions. Original metrics match the frozen report. Semantic audit case counts:", dict(results))


if __name__ == "__main__":
    main()
