"""Check selection probabilities and reward estimates with made-up events.

balanced_events gives a tiny example with a known answer. TestOPE uses only
ordinary Python. TestLinearBandit needs NumPy and is skipped if it is missing;
a skipped test has NOT checked the numerical code. See bandits.py for formulas.

In these tests, assertEqual checks exact results and assertAlmostEqual allows
rounding. with assertRaises(...) expects the operation to reject bad input.
"""

import importlib.util
import math
import random
import unittest

from product_ranker.bandits import (
    LinearBandit,
    LoggedDecision,
    epsilon_distribution,
    estimate_policy,
    ope_intervals,
    sample_action,
)


def balanced_events():
    """Make two saved test events for a rule that always wants product 0.

    The old rule chooses either product with chance .5. Event 0 observed product
    0 with reward 1; event 1 observed product 1 with reward 0. New-rule chances
    are (1,0), so weights are 2 and 0. IPS, SNIPS and DR should each give 1.
    This example is for math checks, not real customer history.
    """

    # Fields follow LoggedDecision in bandits.py: ID, chosen row, reward,
    # old-rule chances, new-rule chances, predicted rewards for both products.
    return [
        LoggedDecision("0", 0, 1, (0.5, 0.5), (1, 0), (0.5, 0.5)),
        LoggedDecision("1", 1, 0, (0.5, 0.5), (1, 0), (0.5, 0.5)),
    ]


class TestOPE(unittest.TestCase):
    """Check the known answer and the rules for refusing invalid saved decision data."""

    def test_action_identity_alignment(self):
        """Refuse two products with the same ID even when their number lists have
        matching lengths.
        """

        with self.assertRaises(ValueError):
            estimate_policy(
                [LoggedDecision("x", 0, 1, (0.5, 0.5), (1, 0), (0, 0), ("duplicate", "duplicate"))]
            )

    def test_known_oracle(self):
        """Check each estimate equals the hand-calculated answer 1, with effective
        sample size 1 and maximum weight 2.
        """

        result = estimate_policy(balanced_events())
        for metric in ("ips", "snips", "dr"):
            self.assertEqual(result[metric], 1)
        self.assertEqual(result["ess"], 1)
        self.assertEqual(result["max_weight"], 2)

    def test_zero_weight_is_not_zero_snips(self):
        """With only an event the new rule would not choose, total weight is zero;
        require undefined SNIPS (None).
        """

        result = estimate_policy([balanced_events()[1]])
        self.assertIsNone(result["snips"])
        self.assertEqual(result["snips_status"], "undefined_zero_weight")

    def test_missing_support_rejected(self):
        """If the old rule never shows product 1, we cannot evaluate a rule that always
        picks product 1 from this log.
        """

        with self.assertRaises(ValueError):
            estimate_policy([LoggedDecision("x", 0, 1, (1, 0), (0, 1), (0, 0))])

    def test_invalid_probabilities(self):
        """Refuse chances that do not sum to one, contain NaN/negative values, or form
        an empty list.
        """

        for probs in ((0.3, 0.3), (math.nan, 0), (-1, 2), ()):
            with self.subTest(probs=probs), self.assertRaises(ValueError):
                estimate_policy([LoggedDecision("x", 0, 1, probs, (1, 0), (0, 0))])

    def test_duplicate_events_rejected(self):
        """The same decision ID twice must not count as two separate observations."""

        with self.assertRaises(ValueError):
            estimate_policy([balanced_events()[0]] * 2)

    def test_impossible_action_and_nonfinite_reward(self):
        """Refuse an out-of-range product row number and an invalid NaN reward."""

        for event in (
            LoggedDecision("x", 2, 1, (0.5, 0.5), (1, 0), (0, 0)),
            LoggedDecision("x", 0, math.nan, (0.5, 0.5), (1, 0), (0, 0)),
        ):
            with self.assertRaises(ValueError):
                estimate_policy([event])

    def test_exact_epsilon_propensity(self):
        """For three products and .2 random trying, preferred chance is .8+.2/3.

        Random trying can still pick the preferred product, so .8 alone is wrong.
        With only one possible product, its chance must be exactly one.
        """

        probs = epsilon_distribution(3, 1, 0.2)
        self.assertAlmostEqual(probs[1], 0.8 + 0.2 / 3)
        self.assertAlmostEqual(sum(probs), 1)
        self.assertEqual(epsilon_distribution(1, 0, 0.2), (1,))

    def test_seeded_sampling(self):
        """Two random generators starting with seed 42 should make the same first
        choice.
        """

        self.assertEqual(
            sample_action((0.5, 0.5), random.Random(42)),
            sample_action((0.5, 0.5), random.Random(42)),
        )

    def test_bootstrap_reports_undefined_resamples(self):
        """Some random copies contain only zero-weight events.

        IPS can still be calculated, but SNIPS cannot divide by zero. Require the
        output to count fewer defined SNIPS repeats instead of silently inserting
        zeros.
        """

        # Picking with replacement can draw the zero-weight event twice.
        # The code must report those undefined ratios rather than hide them.
        result = ope_intervals(balanced_events(), samples=100)
        self.assertLess(result["snips"]["defined_resamples"], 100)
        self.assertEqual(result["ips"]["defined_resamples"], 100)


@unittest.skipUnless(
    importlib.util.find_spec("numpy"), "NumPy unavailable: network installation blocked"
)
class TestLinearBandit(unittest.TestCase):
    """Numerical learner checks; unittest skips these when NumPy cannot be found."""

    def test_chosen_vector_update(self):
        """Update one two-feature example [1,0] with reward 1.

        Starting with a=identity and b=zeros, expect a=[[2,0],[0,1]], b=[1,0].
        The second feature direction stays untouched because only one choice was
        observed.
        """

        import numpy as np

        policy = LinearBandit(2)
        policy.update(np.array([1.0, 0]), 1)
        self.assertTrue(np.array_equal(policy.b, [1, 0]))
        self.assertTrue(np.array_equal(policy.a, [[2, 0], [0, 1]]))

    def test_choose_no_label_access(self):
        """Pass only two feature rows to choose, not their answer labels.

        Initially they tie, so choose row 0. Learn reward 1 from row 1, then require
        row 1 to become preferred. This test must actually run to verify the
        numerics.
        """

        import numpy as np

        policy = LinearBandit(2)
        features = np.array([[1.0, 0], [0, 1.0]])
        self.assertEqual(policy.choose(features), 0)
        # features[1] is just the second row. Only that row/reward updates the
        # learner. The next choice again receives features, not all known rewards.
        policy.update(features[1], 1)
        self.assertEqual(policy.choose(features), 1)
