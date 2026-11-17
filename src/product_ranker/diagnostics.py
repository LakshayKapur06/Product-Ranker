"""Compare ranking quality for whole-query slices and selected disagreements."""

from collections import defaultdict
from statistics import fmean


def ranking_diagnostics(train, held_out, selected, baseline, predictions, baseline_predictions):
    """Describe one frozen comparison. All label use here is for reporting.

    selected and baseline map each query group to metric values. Each prediction
    list contains ordered product IDs and their known ESCI labels. The slice
    rules below use query text and product metadata, without looking at scores.
    """
    known_products = {(r["product_locale"], r["product_id"]) for r in train}
    grouped = defaultdict(list)
    for row in held_out:
        grouped[row["group"]].append(row)

    slices = defaultdict(list)
    for group, rows in sorted(grouped.items()):
        # Keep whole lists together. A query can appear in one slice per dimension.
        short = len(rows[0]["normalized_query"].split()) <= 3
        missing = any(
            not r["product_title"].strip()
            or not (r["product_description"].strip() or r["product_bullet_point"].strip())
            for r in rows
        )
        unseen = any((r["product_locale"], r["product_id"]) not in known_products for r in rows)
        slices["short_query" if short else "longer_query"].append(group)
        slices["some_missing_text" if missing else "complete_text"].append(group)
        slices["some_unseen_products" if unseen else "all_products_seen"].append(group)
        if not selected[group]["zero_idcg"]:
            slices["positive_ideal_gain"].append(group)

    def difference(group):
        """Subtract the baseline score for the same query."""
        return selected[group]["ndcg@10"] - baseline[group]["ndcg@10"]

    def summarize(groups):
        """Report counts so small slices are visible alongside their averages."""
        return {
            "queries": len(groups),
            "selected_ndcg@10": fmean(selected[g]["ndcg@10"] for g in groups),
            "baseline_ndcg@10": fmean(baseline[g]["ndcg@10"] for g in groups),
            "mean_difference": fmean(difference(g) for g in groups),
            "selected_first_bad_rate": fmean(selected[g]["first_bad"] for g in groups),
        }

    # Extreme wins and losses are useful for manual inspection, but are not a
    # representative sample. Save IDs and labels so the comparison is checkable.
    top = {p["group"]: p for p in predictions if p["position"] == 1}
    original_top = {p["group"]: p for p in baseline_predictions if p["position"] == 1}
    examples = []
    for group in sorted(grouped, key=lambda g: (-abs(difference(g)), g)):
        if difference(group) == 0 and top[group]["product_id"] == original_top[group]["product_id"]:
            continue
        examples.append(
            {
                "group": group,
                "ndcg@10_difference": difference(group),
                "selected_first": top[group],
                "baseline_first": original_top[group],
            }
        )
        if len(examples) == 10:
            break
    return {
        "slice_rules": {
            "short_query": "At most three whitespace-separated words.",
            "some_missing_text": "Any candidate lacks a title or both description and bullets.",
            "some_unseen_products": "Any candidate's locale and product ID pair is absent in training.",
        },
        "slices": {name: summarize(groups) for name, groups in sorted(slices.items())},
        "zero_ideal_gain_queries": sum(int(v["zero_idcg"]) for v in selected.values()),
        "example_selection": "Up to ten largest absolute differences, then query ID for ties.",
        "examples": examples,
    }
