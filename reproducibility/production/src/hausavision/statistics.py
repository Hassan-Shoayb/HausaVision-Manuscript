"""Base-QA-weighted analyses with image-level clustering."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from statistics import mean

from .config import SEMANTIC_REVIEW_DESIGNS
from .evaluation import PAIR_REVIEW_KEYS, Row, pair_scores

DEFAULT_COMPARISONS = (
    {"name": "RQ1 English–Hausa", "baseline": "english_image", "challenger": "hausa_image"},
    {"name": "RQ2 Orthography", "baseline": "hausa_image", "challenger": "hausa_variant", "variant_type": "orthographic"},
    {"name": "RQ3 Paraphrase", "baseline": "hausa_image", "challenger": "hausa_variant", "variant_type": "paraphrase", "semantic": True},
)

TEST_ASSUMPTIONS = (
    "Restricted Rademacher wild cluster bootstrap-t; independent image groups, "
    "enough informative, reasonably balanced groups, and a non-degenerate variance. "
    "Justify asymptotic approximation and check size with development simulations before protocol freeze."
)


def _qa_values(pairs: Sequence[Row], field: str) -> list[tuple[str, float]]:
    by_qa: dict[str, list[float]] = defaultdict(list)
    images = {}
    for pair in pairs:
        qa_id, image_id, value = pair["qa_id"], pair["image_id"], pair[field]
        if images.setdefault(qa_id, image_id) != image_id:
            raise ValueError(f"Original QA {qa_id} belongs to multiple image groups")
        if value is not None:
            if not math.isfinite(value):
                raise ValueError(f"Non-finite value for {field}")
            by_qa[qa_id].append(value)
    return [(images[qa_id], mean(values)) for qa_id, values in sorted(by_qa.items())]


def _cluster_totals(values: Iterable[tuple[str, float]]) -> list[tuple[float, int]]:
    clusters = defaultdict(list)
    for image_id, value in values:
        clusters[image_id].append(value)
    return [(math.fsum(group), len(group)) for _, group in sorted(clusters.items())]


def _quantile(sorted_values: Sequence[float], probability: float) -> float:
    index = (len(sorted_values) - 1) * probability
    lower, upper = math.floor(index), math.ceil(index)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (index - lower)


def _centered_standard_error(totals: Sequence[tuple[float, int]], estimate: float) -> float:
    count = sum(size for _, size in totals)
    groups = len(totals)
    residuals = math.fsum((total - size * estimate) ** 2 for total, size in totals)
    return math.sqrt(groups / (groups - 1) * residuals) / count


def _bootstrap_summary(
    values: Sequence[tuple[str, float]], *, replicates: int, seed: int, min_clusters: int,
) -> Row:
    totals = _cluster_totals(values)
    group_count = len(totals)
    size = len(values)
    effective = size * size / sum(count * count for _, count in totals) if size else 0
    result = {
        "estimate": mean(value for _, value in values) if size else None,
        "qa_count": size,
        "image_groups": group_count,
        "effective_image_groups": effective,
        "lower_95": None,
        "upper_95": None,
        "interval_status": "insufficient effective image groups",
    }
    if effective < min_clusters:
        return result
    if all(math.isclose(total / count, result["estimate"], rel_tol=1e-12, abs_tol=1e-12) for total, count in totals):
        result["interval_status"] = "degenerate empirical distribution"
        return result
    rng = random.Random(seed)
    estimates = []
    for _ in range(replicates):
        sample = rng.choices(totals, k=group_count)
        estimates.append(math.fsum(total for total, _ in sample) / sum(count for _, count in sample))
    estimates.sort()
    result.update(
        lower_95=_quantile(estimates, 0.025), upper_95=_quantile(estimates, 0.975),
        interval_status="pointwise percentile image-cluster bootstrap",
    )
    return result


def _wild_cluster_test(
    values: Sequence[tuple[str, float]], *, estimate: float, null: float,
    alternative: str, replicates: int, seed: int,
) -> tuple[float | None, int]:
    """Intercept-only restricted wild bootstrap-t with cluster-robust variance."""
    totals = _cluster_totals(values)
    observed_error = _centered_standard_error(totals, estimate)
    if observed_error <= 0:
        return None, 0
    observed_t = (estimate - null) / observed_error
    under_null = [(total - size * null, size) for total, size in totals]
    rng = random.Random(seed)
    extreme = 0
    singular = 0
    for _ in range(replicates):
        drawn = [(total if rng.getrandbits(1) else -total, size) for total, size in under_null]
        bootstrap_mean = math.fsum(total for total, _ in drawn) / len(values)
        bootstrap_error = _centered_standard_error(drawn, bootstrap_mean)
        if bootstrap_error <= 0:
            singular += 1
            continue
        bootstrap_t = bootstrap_mean / bootstrap_error
        if alternative == "less":
            extreme += bootstrap_t <= observed_t
        else:
            extreme += abs(bootstrap_t) >= abs(observed_t)
    # Count singular draws as extreme for conservative Monte Carlo handling.
    if singular == replicates:
        return None, singular
    return (extreme + singular + 1) / (replicates + 1), singular


def holm_adjust(p_values: Sequence[float | None]) -> list[float | None]:
    """Adjust a frozen family; unavailable tests occupy slots but stay unreported."""
    adjusted: list[float | None] = [None] * len(p_values)
    highest = 0.0
    for i, (index, probability) in enumerate(
        sorted(((i, float(p)) for i, p in enumerate(p_values) if p is not None), key=lambda item: item[1])
    ):
        if not 0 <= probability <= 1:
            raise ValueError("P-values must be finite probabilities")
        highest = max(highest, min(1.0, probability * (len(p_values) - i)))
        adjusted[index] = highest
    return adjusted


def _mean_field(pairs: Sequence[Row], field: str) -> float | None:
    values = _qa_values(pairs, field)
    return mean(value for _, value in values) if values else None


def _when_defined(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def analyze_pairs(
    pairs: Iterable[Row], *, replicates: int = 2000, seed: int = 42,
    min_clusters: int = 10, run_test: bool = False, semantic_margin: float | None = None,
    semantic_primary: bool = False, semantic_review: str = "descriptive",
) -> Row:
    """Analyze one paired comparison, with failure bounds and split denominators.

    The candidate test is opt-in. Calling it does not approve its inference assumptions.
    """
    if replicates < 2 or min_clusters < 2:
        raise ValueError("At least two replicates and two image groups are required")
    if semantic_margin is not None and not 0 < semantic_margin < 1:
        raise ValueError("The non-equivalence margin must be strictly between zero and one")
    if semantic_review not in SEMANTIC_REVIEW_DESIGNS:
        raise ValueError(f"Unknown semantic review design: {semantic_review!r}")
    pairs = list(pairs)
    comparison_keys = {(row["model"], row["baseline_condition"], row["challenger_condition"]) for row in pairs}
    if len(comparison_keys) > 1:
        raise ValueError("Each paired analysis requires a single model and condition comparison")
    challenger_ids = [row["challenger_sample_id"] for row in pairs]
    if len(challenger_ids) != len(set(challenger_ids)):
        raise ValueError("Repeated challenger sample ID in paired analysis")
    operational = _qa_values(pairs, "operational_difference")
    semantic = _qa_values(pairs, "semantic_non_equivalent")
    primary_values = semantic if semantic_primary else operational
    primary = _bootstrap_summary(primary_values, replicates=replicates, seed=seed, min_clusters=min_clusters)
    complete = [row for row in pairs if row["complete_case_difference"] is not None]
    semantic_coverage = Counter(row["semantic_review_status"] for row in pairs)
    expected_reviews = sum(semantic_coverage[status] for status in ("rated", "uninterpretable", "unresolved", "unreviewed"))
    completed_reviews = semantic_coverage["rated"] + semantic_coverage["uninterpretable"]
    census_complete = expected_reviews > 0 and completed_reviews == expected_reviews
    if semantic_primary and (semantic_review != "full_census" or not census_complete):
        primary.update(lower_95=None, upper_95=None, interval_status="rated subset is descriptive only")
    transition_counts = Counter(row["transition"] for row in complete)
    transition_rates = {
        transition: _mean_field([dict(row, occurs=int(row["transition"] == transition)) for row in complete], "occurs")
        for transition in ("0->0", "0->1", "1->0", "1->1")
    }
    first_operational = _mean_field([dict(row, score=row["baseline_score"] or 0) for row in pairs], "score")
    second_operational = _mean_field([dict(row, score=row["challenger_score"] or 0) for row in pairs], "score")
    operational_difference = _mean_field(pairs, "operational_difference")
    initially_correct = transition_rates["1->0"] + transition_rates["1->1"] if complete else None
    initially_incorrect = transition_rates["0->0"] + transition_rates["0->1"] if complete else None
    statistics = {
        **primary,
        "primary_outcome": "semantic_non_equivalence" if semantic_primary else "operational_difference",
        "effect_percentage_points": 100 * primary["estimate"] if primary["estimate"] is not None else None,
        "eligible_pairs": len(pairs),
        "eligible_base_qas": len({row["qa_id"] for row in pairs}),
        "eligible_image_groups": len({row["image_id"] for row in pairs}),
        "complete_lexical_pairs": len(complete),
        "baseline_unavailable_pairs": sum(row["baseline_status"] != "ok" for row in pairs),
        "challenger_unavailable_pairs": sum(row["challenger_status"] != "ok" for row in pairs),
        "semantic_rated_pairs": sum(row["semantic_non_equivalent"] is not None for row in pairs),
        "semantic_unavailable_or_unresolved_pairs": sum(row["semantic_non_equivalent"] is None for row in pairs),
        "semantic_unavailable_pairs": semantic_coverage["inference_unavailable"],
        "semantic_empty_answer_pairs": semantic_coverage["empty_answer"],
        "semantic_uninterpretable_pairs": semantic_coverage["uninterpretable"],
        "semantic_unresolved_pairs": semantic_coverage["unresolved"],
        "semantic_unreviewed_pairs": semantic_coverage["unreviewed"],
        "semantic_expected_reviews": expected_reviews,
        "semantic_completed_reviews": completed_reviews,
        "semantic_review_coverage": _when_defined(completed_reviews, expected_reviews),
        "semantic_review_design": semantic_review if semantic_primary else None,
        "semantic_review_census_complete": census_complete if semantic_primary else None,
        "semantic_estimate_scope": (
            "jointly available, interpretable output pairs"
            if semantic_review == "full_census" and census_complete else "observed rated subset, descriptive only"
        ) if semantic_primary else None,
        "baseline_operational_exact_match": first_operational,
        "challenger_operational_exact_match": second_operational,
        "operational_difference": operational_difference,
        "operational_relative_drop": _when_defined(operational_difference, first_operational),
        "complete_case_difference": _mean_field(pairs, "complete_case_difference"),
        "lexical_lower_missing_bounds": _mean_field(pairs, "lower_difference"),
        "lexical_upper_missing_bounds": _mean_field(pairs, "upper_difference"),
        "normalized_answer_agreement": _mean_field(pairs, "normalized_answer_agrees"),
        "semantic_non_equivalence": _mean_field(pairs, "semantic_non_equivalent"),
        "semantic_lower_missing_bounds": _mean_field(pairs, "semantic_lower"),
        "semantic_upper_missing_bounds": _mean_field(pairs, "semantic_upper"),
        "transitions_raw_counts": {key: transition_counts[key] for key in transition_rates},
        "transitions_base_qa_weighted_rates": transition_rates,
        "correct_to_incorrect_given_initially_correct": _when_defined(transition_rates["1->0"], initially_correct),
        "incorrect_to_correct_given_initially_incorrect": _when_defined(transition_rates["0->1"], initially_incorrect),
        "p_value": None,
        "p_value_holm": None,
        "test_status": "not requested",
        "test_assumptions": TEST_ASSUMPTIONS if run_test else None,
        "null": semantic_margin if semantic_primary else 0.0,
        "bootstrap_seed": seed,
        "bootstrap_replicates": replicates,
        "minimum_effective_image_groups": min_clusters,
    }
    if run_test:
        if semantic_primary and semantic_margin is None:
            statistics["test_status"] = "semantic margin not prespecified"
        elif semantic_primary and semantic_review != "full_census":
            statistics["test_status"] = "semantic review design does not enable margin tests"
        elif semantic_primary and not census_complete:
            statistics["test_status"] = "semantic review census incomplete"
        elif primary["interval_status"] != "pointwise percentile image-cluster bootstrap":
            statistics["test_status"] = primary["interval_status"]
        else:
            probability, singular = _wild_cluster_test(
                primary_values, estimate=primary["estimate"], null=statistics["null"],
                alternative="less" if semantic_primary else "two-sided", replicates=replicates, seed=seed,
            )
            statistics["p_value"] = probability
            statistics["singular_test_replicates"] = singular
            statistics["test_status"] = "computed under candidate assumptions" if probability is not None else "zero bootstrap variance"
    return statistics


def analyze_experiment(
    scores: Iterable[Row], *, pair_ratings: Iterable[Row] = (), confirmatory: bool = True,
    replicates: int = 2000, seed: int = 42, min_clusters: int = 10, run_test: bool = False,
    semantic_margin: float | None = None, planned_models: Sequence[str] | None = None,
    comparisons: Sequence[Row] | None = None, semantic_review: str = "descriptive",
) -> list[Row]:
    """Apply prespecified contrasts and adjust the frozen test family as one unit."""
    scores, pair_ratings = list(scores), list(pair_ratings)
    observed = {row["model"] for row in scores}
    if run_test and confirmatory and planned_models is None:
        raise ValueError("Confirmatory testing requires a prespecified planned_models list")
    models = list(planned_models) if planned_models is not None else sorted(observed)
    if len(models) != len(set(models)):
        raise ValueError("Planned model names must be unique")
    if confirmatory and observed - set(models):
        raise ValueError("Predictions include a model outside the frozen plan")
    plan = DEFAULT_COMPARISONS if comparisons is None else comparisons
    if len({comparison["name"] for comparison in plan}) != len(plan):
        raise ValueError("Planned comparison names must be unique")
    results = []
    family = []
    analyzed_pair_keys = set()
    for model in models:
        for comparison in plan:
            semantic = comparison.get("semantic", False)
            pairs = pair_scores(
                scores, model, comparison["baseline"], comparison["challenger"],
                confirmatory=confirmatory, variant_type=comparison.get("variant_type"), pair_ratings=pair_ratings,
            )
            if semantic:
                analyzed_pair_keys.update(tuple(pair[field] for field in PAIR_REVIEW_KEYS) for pair in pairs)
            statistics = analyze_pairs(
                pairs, replicates=replicates, seed=seed, min_clusters=min_clusters,
                run_test=run_test, semantic_margin=semantic_margin, semantic_primary=semantic, semantic_review=semantic_review,
            )
            if run_test and (not semantic or semantic_margin is not None):
                family.append(len(results))
            results.append({
                "model": model, "comparison": comparison["name"], "confirmatory": confirmatory,
                "baseline": comparison["baseline"], "challenger": comparison["challenger"],
                "variant_type": comparison.get("variant_type"), **statistics,
            })
    if confirmatory:
        unknown_ratings = {tuple(row[field] for field in PAIR_REVIEW_KEYS) for row in pair_ratings} - analyzed_pair_keys
        if unknown_ratings:
            raise ValueError(f"Human pair ratings outside the approved semantic comparisons: {sorted(unknown_ratings)}")
    adjusted = holm_adjust([results[index]["p_value"] for index in family])
    for index, value in zip(family, adjusted):
        results[index]["p_value_holm"] = value
        results[index]["holm_planned_tests"] = len(family)
    return results
