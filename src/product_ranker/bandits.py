"""Choose one product, learn from that choice, and check different selection rules.

A policy is a rule for choosing a product. A reward is a number saying how
useful its choice was. A contextual bandit sees the query/product features,
chooses ONE product, and learns only from the reward for that chosen product.

LinearBandit learns a rule from number tables (needs NumPy). The remaining
functions can check a fixed rule using saved decisions without training it.
That is called off-policy evaluation, or OPE. study.py runs our simulation;
the rewards come from dataset labels, NOT actual customers clicking products.
"""

import math
import random
from dataclasses import dataclass
from statistics import fmean


class LinearBandit:
    """Remember what chosen examples have taught a simple number-based model.

    self.a is a square table keeping feature totals; self.b stores reward-weighted
    totals. Solving a * weights = b gives one learned weight per feature.
    The same weights apply to any product with those features: there is not a
    separate stored model for every product ID.
    """

    def __init__(self, dimensions: int, *, alpha: float = 1.0, regularization: float = 1.0):
        """Set up a new learner with no observed rewards yet.

        dimensions is the number of features in one product's number list.
        alpha controls the extra score for choices we know less about; zero disables
        that bonus. regularization adds positive starting values to the table's
        diagonal to keep the calculation stable. Bad settings raise ValueError.
        """

        import numpy as np

        if (
            dimensions < 1
            or not math.isfinite(alpha)
            or alpha < 0
            or not math.isfinite(regularization)
            or regularization <= 0
        ):
            raise ValueError("invalid bandit parameters")
        self.alpha = alpha
        # np.eye(d) makes a d-by-d table with ones on the diagonal and zeros
        # elsewhere. Multiplication sets those diagonal starting values. np.zeros
        # below starts reward totals at zero: we have not observed any rewards.
        self.a = np.eye(dimensions) * regularization
        self.b = np.zeros(dimensions)

    def means(self, features):
        """Estimate the reward for each possible choice, without an uncertainty bonus.

        features is a table with one row per possible product and one column per
        feature. Return one estimate per row. No learning happens here; the
        estimates
        are not automatically probabilities or limited to 0..1.
        """

        import numpy as np

        # solve(a,b) finds weights satisfying a @ weights = b. @ is matrix
        # multiplication: multiply each feature by its weight and add, once per row.
        # Using solve avoids explicitly constructing the inverse of a.
        return features @ np.linalg.solve(self.a, self.b)

    def choose(self, features) -> int:
        """Return the row number of the product this learner prefers.

        features is a nonempty table of ordinary numbers with the expected columns.
        For each row, add predicted reward and a bonus for less-known feature
        values.
        Take the biggest result. On a tie, take the first row. No actual rewards or
        labels are passed into this function, and it does not update the learner.
        """

        import numpy as np

        # Convert input to a NumPy number table. ndim is the number of axes:
        # 2 means rows and columns. shape[1] is its number of columns.
        features = np.asarray(features, dtype=float)
        if (
            features.ndim != 2
            or not len(features)
            or features.shape[1] != len(self.b)
            or not np.isfinite(features).all()
        ):
            raise ValueError("invalid action features")
        # Calculate how uncertain we are about each possible choice. .T swaps rows
        # and columns so solve can process the action vectors. einsum multiplies
        # matching parts and adds them per action. Mathematically this is phi.T @
        # inverse(a) @ phi, but no inverse table is explicitly built here.
        # In that formula, phi means ONE product's feature list. In einsum's
        # letters, i is the product row and j is a feature; ->i keeps one answer per row.
        variances = np.einsum("ij,ji->i", features, np.linalg.solve(self.a, features.T))
        # The square root turns that uncertainty measure into a bonus. Tiny negative
        # values can occur from rounding, so maximum(0,...) makes them zero first.
        # alpha sets how much the bonus matters; a bigger alpha tries uncertain choices
        # more.
        scores = self.means(features) + self.alpha * np.sqrt(np.maximum(0, variances))
        # argmax returns the position of the largest score, not the score itself.
        # int converts that NumPy integer into an ordinary Python integer.
        return int(np.argmax(scores))

    def update(self, selected_features, reward: float):
        """Learn from the one product we selected and the reward it received.

        selected_features is ONE row, not the whole product table. reward must be
        between 0 and 1. Add information to self.a and self.b in place, so future
        choices can change. Invalid shapes/numbers/rewards raise ValueError.
        """

        import numpy as np

        vector = np.asarray(selected_features, dtype=float)
        if (
            vector.shape != self.b.shape
            or not np.isfinite(vector).all()
            or np.max(np.abs(vector)) > 100
        ):
            raise ValueError("invalid chosen features")
        if not math.isfinite(reward) or not 0 <= reward <= 1:
            raise ValueError("invalid reward")
        # outer multiplies every component of this chosen vector by every component.
        # For [1,2], the table is [[1,2],[2,4]]. += adds it to the remembered totals.
        # Only the chosen row and its reward update the model.
        self.a += np.outer(vector, vector)
        self.b += reward * vector


def epsilon_distribution(actions: int, best: int, epsilon: float) -> tuple[float, ...]:
    """Calculate the exact chance of choosing each product.

    actions is the number of products; best is the preferred row number.
    epsilon is the chance of trying a uniformly random product instead.
    Example: with 3 products and epsilon=.2, every product gets .2/3 chance;
    the preferred one also gets .8. Trying a random product can still pick best!
    Return those chances as a tuple, adding up to one.
    """

    if (
        actions < 1
        or not 0 <= best < actions
        or not math.isfinite(epsilon)
        or not 0 <= epsilon <= 1
    ):
        raise ValueError("invalid exploration distribution")
    # For each row a, give it the random-try share epsilon/actions. Add the
    # usual-choice share 1-epsilon only if a is best. tuple collects all chances.
    # "X if condition else Y" chooses between two values.
    return tuple(epsilon / actions + ((1 - epsilon) if a == best else 0) for a in range(actions))


def sample_action(probabilities: tuple[float, ...], rng: random.Random) -> int:
    """Randomly choose one row number using the supplied chances.

    probabilities must add up to one. rng is a random-number generator owned by
    the caller; the same starting seed repeats the choices. This changes rng's
    position in its sequence, not model weights. Return a single integer index.
    """

    _distribution(probabilities)
    # range creates possible row numbers starting at zero. weights gives their
    # chances. choices(...,k=1) returns a one-item LIST, so [0] takes its one index.
    return rng.choices(range(len(probabilities)), weights=probabilities, k=1)[0]


def _distribution(values):
    """Check that a list of chances makes sense.

    The list must be nonempty, every number between 0 and 1, and the total about 1.
    Allow tiny rounding differences. Return nothing on success, raise ValueError
    on failure. Do not secretly change the supplied probabilities.
    """

    # any(...) catches one bad value. isclose checks the total with a small
    # rounding tolerance; exact floating-point equality would be too strict.
    if (
        not values
        or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values)
        or not math.isclose(sum(values), 1.0, abs_tol=1e-9)
    ):
        raise ValueError("invalid action probabilities")


@dataclass(frozen=True)
class LoggedDecision:
    """Store what happened on one occasion when a product was selected.

    chosen is the selected row number; reward is its observed usefulness number.
    logging lists the OLD selection rule's chances for all products. target lists
    the NEW rule's chances for the same products, in the same order.
    reward_predictions lists estimated rewards for those products.
    decision_id identifies this occasion; action_ids optionally names the products.

    @dataclass provides the constructor. This class stores data; estimate_policy
    does the checks. Here study.py produces simulated decisions, not user histories.
    """

    decision_id: str
    chosen: int
    reward: float
    logging: tuple[float, ...]
    target: tuple[float, ...]
    reward_predictions: tuple[float, ...]
    action_ids: tuple[str, ...] | None = None


def estimate_policy(events: list[LoggedDecision]) -> dict:
    """Estimate how a fixed new selection rule would do using saved old decisions.

    events is a nonempty list of LoggedDecision objects, without repeated IDs.
    The old rule must have had some chance of showing every product the new rule
    might choose. A never-shown product has no usable feedback for this comparison.

    Return three value estimates (IPS, SNIPS, DR) and checks on their weights.
    The comments below explain their calculations. Undefined SNIPS is None, not
    zero.
    Bad event data raises ValueError. No learner is trained or file is written.
    The caller must keep these decisions separate from model fitting and must not
    change the target rule while treating it as a fixed rule in this estimate.
    """
    weights, ips_values, dr_values = _policy_terms(events)
    # SNIPS divides total weighted reward by total weight. If every weight is
    # zero, the ratio is undefined. A low ESS means a few weights dominate.
    total = sum(weights)
    return {
        "events": len(events),
        "ips": fmean(ips_values),
        "snips": sum(ips_values) / total if total else None,
        "dr": fmean(dr_values),
        "ess": total**2 / sum(w * w for w in weights) if total else 0.0,
        "max_weight": max(weights),
        "snips_status": "ok" if total else "undefined_zero_weight",
    }


def _policy_terms(events: list[LoggedDecision]):
    """Validate the original log and compute each event's fixed numeric terms.

    These three lists are enough for both the value estimates and the bootstrap.
    Each position refers to the same decision in all three lists.
    """
    if not events or any(
        not isinstance(e.decision_id, str) or not e.decision_id or len(e.decision_id) > 256
        for e in events
    ):
        raise ValueError("invalid decision identity")
    if len({e.decision_id for e in events}) != len(events):
        raise ValueError("nonempty unique decisions required")
    # Keep one calculation per event, then average after the loop. A weight
    # adjusts for how often the old rule selected the product compared with the new
    # rule.
    weights, ips_values, dr_values = [], [], []
    for event in events:
        _distribution(event.logging)
        _distribution(event.target)
        if len(event.logging) != len(event.target) or len(event.reward_predictions) != len(
            event.target
        ):
            raise ValueError("inconsistent action sets")
        if event.action_ids is not None and (
            len(event.action_ids) != len(event.target)
            or any(
                not isinstance(id_, str) or not id_ or len(id_) > 256 for id_ in event.action_ids
            )
            or len(set(event.action_ids)) != len(event.action_ids)
        ):
            raise ValueError("invalid eligible action identities")
        if type(event.chosen) is not int or not 0 <= event.chosen < len(event.logging):
            raise ValueError("invalid chosen action")
        # Check every product, not just the observed one. p is the new-rule chance;
        # mu is the old-rule chance. New chance > 0 with old chance = 0 is impossible
        # to evaluate fairly from this log, so stop instead of inventing feedback.
        if any(p > 0 and mu == 0 for p, mu in zip(event.target, event.logging, strict=True)):
            raise ValueError("target action lacks logging support")
        if event.logging[event.chosen] <= 0:
            raise ValueError("impossible logged action")
        if (
            not math.isfinite(event.reward)
            or not 0 <= event.reward <= 1
            or any(not math.isfinite(v) or not 0 <= v <= 1 for v in event.reward_predictions)
        ):
            raise ValueError("invalid reward or prediction")
        # For the OBSERVED product: weight = new chance / old chance. A product
        # rarely shown by the old rule but often chosen by the new rule needs more
        # weight.
        weight = event.target[event.chosen] / event.logging[event.chosen]
        # First estimate the new rule's reward from model predictions: multiply each
        # product's new-rule chance p by its predicted reward q, then add them.
        prediction = sum(p * q for p, q in zip(event.target, event.reward_predictions, strict=True))
        weights.append(weight)
        # IPS uses the actual observed reward, adjusted by its importance weight.
        # After the loop, average these values over the number of saved events.
        ips_values.append(weight * event.reward)
        # DR starts with the predicted value above, then corrects it using the
        # weighted error on the product we actually observed. The correction is
        # weight * (observed reward - predicted reward for that observed product).
        dr_values.append(
            prediction + weight * (event.reward - event.reward_predictions[event.chosen])
        )
    return weights, ips_values, dr_values


def ope_intervals(events: list[LoggedDecision], *, seed: int = 42, samples: int = 500) -> dict:
    """Repeat the estimate on random copies of the decision list to show uncertainty.

    Use one saved event per held-out query. Pick events with replacement (an event
    may appear more than once), calculate the estimates again, and repeat samples
    times. seed repeats the same random draws. samples must be 100..10000.

    Return the low/high ends of the middle 95% of defined estimates and how many
    repeats were defined. A repeat with undefined SNIPS is counted as such, not
    given a made-up zero. Repeated simulation seeds are not new independent users.
    """
    if type(samples) is not int or not 100 <= samples <= 10000:
        raise ValueError("bootstrap samples must be between 100 and 10000")
    weights, ips_terms, dr_terms = _policy_terms(events)
    rng, values = random.Random(seed), {"ips": [], "snips": [], "dr": []}
    positions = range(len(events))
    for _ in range(samples):
        # Reuse the already checked terms by sampling their row numbers. A row
        # can be drawn repeatedly, and each draw uses the same event contribution.
        selected = rng.choices(positions, k=len(positions))
        ips_sample = [ips_terms[i] for i in selected]
        values["ips"].append(fmean(ips_sample))
        values["dr"].append(fmean(dr_terms[i] for i in selected))
        total = sum(weights[i] for i in selected)
        # Some draws have no target-matching exposures. Leave their SNIPS
        # undefined so the report's count reflects which intervals have support.
        if total:
            values["snips"].append(sum(ips_sample) / total)
    # Sort repeated estimates, take the 2.5% and 97.5% positions, and include
    # the count of usable repeats. The resulting range describes sampling uncertainty.
    return {
        name: {
            "low": sorted(xs)[int(len(xs) * 0.025)] if xs else None,
            "high": sorted(xs)[min(len(xs) - 1, int(len(xs) * 0.975))] if xs else None,
            "defined_resamples": len(xs),
        }
        for name, xs in values.items()
    }
