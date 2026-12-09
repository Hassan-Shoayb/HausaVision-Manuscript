"""Versioned human review and approval gate for Hausa question variants."""

from collections import Counter
from collections.abc import Iterable, Mapping
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import unicodedata

from .config import object_digest


ANNOTATION_VERSION = 1
CORE_VARIANT_TYPES = ("orthographic", "hooked_letter", "paraphrase")
VARIANT_TYPES = (
    *CORE_VARIANT_TYPES, "typographical", "code_switching",
    "lexical_substitution", "word_order", "reformulation",
)
CRITERIA = ("same_meaning", "natural_for_variant_type", "answerable", "same_answer")
HOOKED_LETTERS = "ɓɗƙƴƁƊƘƳ"


def new_store(*, scope: dict | None = None) -> dict:
    store = {"schema_version": ANNOTATION_VERSION, "candidates": [], "reviews": [], "adjudications": []}
    if scope is not None:
        digests = ("manifest_sha256", "assignments_sha256", "annotation_decision_sha256", "plan_sha256")
        if (
            not isinstance(scope, dict) or set(scope) != {*digests, "purpose", "split"}
            or scope["purpose"] != "selected_test_annotation" or scope["split"] != "test"
            or not all(isinstance(scope[key], str) and re.fullmatch(r"[a-f0-9]{64}", scope[key]) for key in digests)
        ):
            raise ValueError("Invalid frozen test annotation scope")
        store["scope"] = dict(scope)
    return store


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-blank text")
    return value if field == "question" else value.strip()


def _normalized_question(value: str) -> str:
    normalized = " ".join(unicodedata.normalize("NFC", value).casefold().split())
    return normalized.rstrip(".!?…。！？").rstrip()


def _identity(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _participants(store: dict, candidate_id: str) -> tuple[set[str], set[str], set[str]]:
    lineage = [entry for entry in store["candidates"] if entry["candidate_id"] == candidate_id]
    variants = {entry["variant_id"] for entry in lineage}
    authors = {_identity(entry["author_id"]) for entry in lineage}
    reviewers = {_identity(review["reviewer_id"]) for review in store["reviews"] if review["variant_id"] in variants}
    adjudicators = {_identity(decision["adjudicator_id"]) for decision in store["adjudications"]
                    if decision["variant_id"] in variants}
    return authors, reviewers, adjudicators


def _hooked_skeleton(value: str) -> str:
    return _normalized_question(value).replace("’y", "y").replace("'y", "y").translate(str.maketrans("ɓɗƙƴ", "bdky"))


def source_fingerprint(row: dict) -> str:
    """Bind a variant to its exact bilingual QA and decoded source image."""
    keys = ("dataset_revision", "qa_id", "image_id", "source_split", "ques_en", "ans_en", "ques_ha", "ans_ha")
    payload = json.dumps([row[key] for key in keys], ensure_ascii=False, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()


def add_candidate(
    store: dict, row: dict, *, candidate_id: str, variant_type: str, question: str,
    author_id: str, origin: str, notes: str = "",
) -> dict:
    """Append a candidate or a revision. Previous judgments remain bound to their version."""
    candidate_id = _text(candidate_id, "candidate_id")
    if "@" in candidate_id or any(character.isspace() for character in candidate_id):
        raise ValueError("candidate_id must contain neither whitespace nor @")
    if variant_type not in VARIANT_TYPES:
        raise ValueError(f"unknown linguistic variant type: {variant_type!r}")
    question = _text(question, "question")
    wording = _normalized_question(question)
    if not wording or wording == _normalized_question(row["ques_ha"]):
        raise ValueError("candidate wording must change beyond casing, spacing, and terminal punctuation")
    if wording == _normalized_question(row["ques_en"]):
        raise ValueError("candidate wording copies the English source question")
    if variant_type == "hooked_letter" and (
        _hooked_skeleton(question) != _hooked_skeleton(row["ques_ha"])
        or not any(letter in question + row["ques_ha"] for letter in HOOKED_LETTERS)
    ):
        raise ValueError("hooked-letter candidates must isolate changes to Hausa hooked letters")
    if origin not in ("human", "machine_assisted"):
        raise ValueError("origin must identify human or machine_assisted drafting")
    if not isinstance(notes, str):
        raise ValueError("candidate notes must be text")
    provenance = source_fingerprint(row)
    previous = [entry for entry in store["candidates"] if entry["candidate_id"] == candidate_id]
    if previous and previous[-1]["source_fingerprint"] != provenance:
        raise ValueError("a candidate revision must use the original QA, image, and release")
    if previous and previous[-1]["variant_type"] != variant_type:
        raise ValueError("a candidate revision must preserve its variant type")
    if previous and _normalized_question(previous[-1]["question"]) == wording:
        raise ValueError("candidate revision repeats the previous wording")
    author_id = _text(author_id, "author_id")
    _, reviewers, adjudicators = _participants(store, candidate_id)
    if _identity(author_id) in reviewers | adjudicators:
        raise ValueError("reviewers and adjudicators cannot draft revisions in their candidate lineage")
    if any(entry["candidate_id"] != candidate_id and entry["qa_id"] == row["qa_id"]
           and _normalized_question(entry["question"]) == wording for entry in _latest_candidates(store)):
        raise ValueError("duplicate candidate wording for this QA")
    revision = len(previous) + 1
    entry = {
        "candidate_id": candidate_id, "revision": revision, "variant_id": f"{candidate_id}@{revision}",
        "qa_id": row["qa_id"], "image_id": row["image_id"], "source_fingerprint": provenance,
        "variant_type": variant_type, "question": question, "author_id": author_id,
        "origin": origin, "notes": notes,
    }
    store["candidates"].append(entry)
    return entry.copy()


def _candidate(store: dict, variant_id: str) -> dict:
    for entry in store["candidates"]:
        if entry["variant_id"] == variant_id:
            return entry
    raise ValueError(f"unknown variant revision: {variant_id!r}")


def _reviews(store: dict, variant_id: str) -> list[dict]:
    return [entry for entry in store["reviews"] if entry["variant_id"] == variant_id]


def _adjudication(store: dict, variant_id: str) -> dict | None:
    return next((entry for entry in store["adjudications"] if entry["variant_id"] == variant_id), None)


def add_review(
    store: dict, *, variant_id: str, reviewer_id: str, judgments: Mapping[str, bool], notes: str,
) -> dict:
    """Record one independent assessment per reviewer and exact candidate revision."""
    entry = _candidate(store, variant_id)
    reviewer_id = _text(reviewer_id, "reviewer_id")
    authors, _, adjudicators = _participants(store, entry["candidate_id"])
    if _identity(reviewer_id) in authors:
        raise ValueError("candidate authors cannot provide independent reviews")
    if _identity(reviewer_id) in adjudicators:
        raise ValueError("previous adjudicators cannot independently review their candidate lineage")
    reviews = _reviews(store, variant_id)
    if _adjudication(store, variant_id) or len(reviews) >= 2 or any(
        _identity(review["reviewer_id"]) == _identity(reviewer_id) for review in reviews
    ):
        raise ValueError("expected two distinct reviews before adjudication")
    if not isinstance(judgments, Mapping) or set(judgments) != set(CRITERIA) or any(
        type(value) is not bool for value in judgments.values()
    ):
        raise ValueError(f"provide boolean judgments for {', '.join(CRITERIA)}")
    review = {
        "variant_id": variant_id, "reviewer_id": reviewer_id,
        "judgments": dict(judgments), "notes": _text(notes, "notes"),
    }
    if store.get("scope"):
        review["candidate_sha256"] = object_digest(entry)
    store["reviews"].append(review)
    return {**review, "judgments": review["judgments"].copy()}


def add_adjudication(
    store: dict, *, variant_id: str, adjudicator_id: str, approved: bool, rationale: str,
) -> dict:
    """Close the version after two independent reviews and a distinct adjudication."""
    entry = _candidate(store, variant_id)
    reviews = _reviews(store, variant_id)
    adjudicator_id = _text(adjudicator_id, "adjudicator_id")
    authors, reviewers, _ = _participants(store, entry["candidate_id"])
    if len(reviews) != 2 or _identity(adjudicator_id) in reviewers | authors:
        raise ValueError("adjudication requires two distinct reviewers and a separate adjudicator")
    if _adjudication(store, variant_id) is not None:
        raise ValueError("adjudication is immutable; draft a new candidate revision")
    if type(approved) is not bool:
        raise ValueError("approved must be a boolean")
    if approved and any(not any(review["judgments"][criterion] for review in reviews) for criterion in CRITERIA):
        raise ValueError("revise candidates with unanimous rejection of any criterion before approval")
    adjudication = {
        "variant_id": variant_id, "adjudicator_id": adjudicator_id,
        "approved": approved, "rationale": _text(rationale, "rationale"),
    }
    if store.get("scope"):
        adjudication["candidate_sha256"] = object_digest(entry)
    store["adjudications"].append(adjudication)
    return adjudication.copy()


def validate_store(store: dict, manifest_rows: Iterable[dict]) -> dict:
    """Replay each record through the normal gates and verify source provenance."""
    if not isinstance(store, dict):
        raise ValueError("unrecognized annotation ledger schema")
    scope = store.get("scope")
    rebuilt = new_store(scope=scope)
    if store.keys() != rebuilt.keys() or store["schema_version"] != ANNOTATION_VERSION:
        raise ValueError("unrecognized annotation ledger schema")
    if any(not isinstance(store[key], list) for key in ("candidates", "reviews", "adjudications")):
        raise ValueError("annotation ledger collections must be lists")
    rows = {row["qa_id"]: row for row in manifest_rows}
    try:
        for entry in store["candidates"]:
            source = rows[entry["qa_id"]]
            if scope is not None and source.get("split") != scope["split"]:
                raise ValueError("Test annotation evidence cannot contain a candidate from another split")
            rebuilt_entry = add_candidate(
                rebuilt, source, **{field: entry[field] for field in
                ("candidate_id", "variant_type", "question", "author_id", "origin", "notes")},
            )
            if rebuilt_entry != entry:
                raise ValueError(f"invalid candidate version or source provenance for {entry['variant_id']}")
        for name, add in (("reviews", add_review), ("adjudications", add_adjudication)):
            for record in store[name]:
                fields = {field: value for field, value in record.items() if field != "candidate_sha256"}
                if add(rebuilt, **fields) != record:
                    raise ValueError("Annotation decision is bound to different candidate wording or provenance")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"invalid annotation ledger or QA absent from selected manifest: {exc}") from exc
    return rebuilt


def load_store(path: Path | str) -> dict:
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def save_store(path: Path | str, store: dict, manifest_rows: Iterable[dict]) -> None:
    """Publish a validated, immutable ledger snapshot to a new path."""
    path = Path(path)
    state = validate_store(store, manifest_rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent) as stream:
        json.dump(state, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        path.hardlink_to(stream.name)


def _latest_candidates(store: dict) -> Iterable[dict]:
    return {entry["candidate_id"]: entry for entry in store["candidates"]}.values()


def approved_variants(store: dict, manifest_rows: Iterable[dict]) -> list[dict]:
    store = validate_store(store, manifest_rows)
    decisions = {entry["variant_id"]: entry["approved"] for entry in store["adjudications"]}
    approved = [entry.copy() for entry in _latest_candidates(store) if decisions.get(entry["variant_id"], False)]
    unique_words = {(entry["qa_id"], _normalized_question(entry["question"])) for entry in approved}
    if len(unique_words) != len(approved):
        raise ValueError("duplicate approved wording for one QA; release only one approved copy")
    return sorted(approved, key=lambda entry: (entry["qa_id"], entry["variant_id"]))


def load_approved_variants(
    path: Path | str, manifest_rows: Iterable[dict], *, confirmatory_manifest_sha256: str | None = None,
    review_protocol: str | None = None,
) -> list[dict]:
    """Return variants under the explicitly chosen review protocol."""
    store = load_store(path)
    if review_protocol == "two_author_exploratory":
        from .two_author_variants import validate_ledger

        return validate_ledger(store, manifest_rows, confirmatory_manifest_sha256)[0]
    if review_protocol is not None:
        raise ValueError("Unrecognized variant review protocol")
    if confirmatory_manifest_sha256 is not None:
        scope = store.get("scope") or {}
        if scope.get("purpose") != "selected_test_annotation" or scope.get("manifest_sha256") != confirmatory_manifest_sha256:
            raise ValueError("Confirmatory variants require a test annotation ledger bound to the approved candidate manifest")
    return approved_variants(store, manifest_rows)


def review_packet(
    store: dict, manifest_rows: Iterable[dict], reviewer_id: str, *, show_reference: bool = False,
) -> list[dict]:
    """Return a reviewer's pending items without other reviewers' ratings."""
    rows = {row["qa_id"]: row for row in manifest_rows}
    store = validate_store(store, rows.values())
    reviewer_id = _text(reviewer_id, "reviewer_id")
    packets = []
    for entry in _latest_candidates(store):
        variant_id = entry["variant_id"]
        reviews = _reviews(store, variant_id)
        authors, _, adjudicators = _participants(store, entry["candidate_id"])
        if _identity(reviewer_id) in authors | adjudicators or len(reviews) >= 2 or any(
            _identity(review["reviewer_id"]) == _identity(reviewer_id) for review in reviews
        ):
            continue
        row = rows[entry["qa_id"]]
        packet = {field: entry[field] for field in ("variant_id", "variant_type", "question", "qa_id", "image_id")}
        packet.update({"source_question": row["ques_ha"], "image_path": row["image_path"]})
        if show_reference:
            packet["reference_answer"] = row["ans_ha"]
        packets.append(packet)
    return packets


def annotation_summary(store: dict, manifest_rows: Iterable[dict]) -> dict:
    store = validate_store(store, manifest_rows)
    states: Counter = Counter()
    for entry in _latest_candidates(store):
        variant_id = entry["variant_id"]
        result = _adjudication(store, variant_id)
        if result is None:
            state = ("unreviewed", "partially_reviewed", "pending_adjudication")[len(_reviews(store, variant_id))]
        else:
            state = "approved" if result["approved"] else "rejected"
        states[state] += 1
    return {"latest_states": dict(states), "candidate_versions": len(store["candidates"]),
            "reviews": len(store["reviews"]), "adjudications": len(store["adjudications"])}
