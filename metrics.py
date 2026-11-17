"""Check how useful a product order is using known relevance labels.

The labels are E (exact match), S (alternative), C (related accessory), and I
(irrelevant). GAINS gives their ranking value. GRADES gives the integer labels
the tree model expects; they are not the same thing.

dcg scores one ordered list. query_metrics compares it with the best ordering
of those same products. paired_bootstrap estimates how uncertain a comparison
between two systems is. experiment.py calls these; tests/test_metrics.py has
small calculations you can check by hand. These are not real-user click scores.
"""

import math
import random
from statistics import fmean

# These are the values to add in DCG. Use them directly, without another
# exponential conversion. For the model, grade 3 selects gain 1.0.
GAINS = {"I": 0.0, "C": 0.01, "S": 0.1, "E": 1.0}
GRADES = {"I": 0, "C": 1, "S": 2, "E": 3}


def dcg(gains: list[float], k: int) -> float:
    """Add up product usefulness, giving later results less weight.

    gains: numbers already in the predicted order. k: how many top items to use.
    The first item keeps its full value; later items are divided by a bigger number.
    Return one number. A bad k or an invalid/negative gain raises ValueError.
    """

    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be positive")
    if any(not math.isfinite(g) or g < 0 for g in gains):
        raise ValueError("invalid gains")
    # gains[:k] takes the first k items. enumerate gives (position, value), with
    # positions starting at 0. Therefore i+2 gives the required rank+1: the first
    # item is divided by log2(2)=1, the second by log2(3), and so on.
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def query_metrics(labels: list[str]) -> dict[str, float]:
    """Calculate several checks for one query's ordered E/S/C/I labels.

    NDCG compares this order with the best order of THESE products: 1 means ideal.
    If every gain is zero, use zero and mark zero_idcg so the case stays visible.
    Precision@3 asks what fraction of the first three available items are E/S.
    MRR is 1 divided by the position of the first E/S item, or zero if none exists.

    The last three outputs are 0/1 flags. Averaging them over queries gives rates.
    The input must be nonempty and use known labels. No model is trained here.
    """

    if not labels or any(label not in GAINS for label in labels):
        raise ValueError("expected nonempty ESCI labels in predicted order")
    gains = [GAINS[label] for label in labels]
    # Make a new list with the largest gains first. reverse=True means descending
    # order. This is our best possible order for the supplied products.
    ideal = sorted(gains, reverse=True)
    result = {}
    for k in (3, 10):
        denom = dcg(ideal, k)
        # The f-string inserts k into a key such as "ndcg@3". The expression
        # A if condition else B chooses A when true, otherwise B. Avoid dividing by
        # zero.
        result[f"ndcg@{k}"] = dcg(gains, k) / denom if denom else 0.0
    result["precision@3"] = sum(label in {"E", "S"} for label in labels[:3]) / min(3, len(labels))
    # Look for the first E/S result. next(..., 0.0) stops at its first match,
    # or uses 0.0 if the search finds none. i+1 turns a 0-based index into a rank.
    result["mrr"] = next(
        (1.0 / (i + 1) for i, label in enumerate(labels) if label in {"E", "S"}), 0.0
    )
    result["first_bad"] = float(labels[0] in {"C", "I"})
    result["zero_idcg"] = float(not any(gains))
    result["no_binary_positive"] = float(not any(label in {"E", "S"} for label in labels))
    return result


def paired_bootstrap(
    left: list[float], right: list[float], *, seed: int = 42, samples: int = 2000
) -> dict[str, float]:
    """Compare two systems on the same queries and estimate uncertainty.

    left[i] and right[i] must be results for the same query. Subtract them, then
    repeatedly pick query differences at random, allowing repeats. This method is
    called bootstrap sampling. seed lets us repeat the same random experiment.

    Return the actual mean difference and the middle 95% of resampled means.
    Positive differences favor left. This does not fix a bad/leaked dataset.
    Empty/mismatched lists, invalid numbers, or too few repeats raise ValueError.
    """
    if not left or len(left) != len(right) or samples < 100:
        raise ValueError("paired nonempty values and >=100 bootstrap samples required")
    # zip pairs the two lists position by position. strict=True refuses unequal
    # lengths instead of silently dropping extra values.
    differences = [a - b for a, b in zip(left, right, strict=True)]
    if not all(math.isfinite(x) for x in differences):
        raise ValueError("nonfinite metric")
    rng = random.Random(seed)
    # choices samples WITH replacement, so a query can be picked more than once.
    # fmean calculates each sample's average. _ means the loop number is not used.
    # Sorting these averages lets us take the low/high ends of their middle 95%.
    values = sorted(fmean(rng.choices(differences, k=len(differences))) for _ in range(samples))
    return {
        "difference": fmean(differences),
        "low": values[int(samples * 0.025)],
        "high": values[min(samples - 1, int(samples * 0.975))],
    }
