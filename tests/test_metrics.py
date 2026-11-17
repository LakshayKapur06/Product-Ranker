"""Check ranking formulas with tiny answers we can calculate by hand.

These numbers test code, not recommendation accuracy. unittest runs each
test_ method. assertEqual expects the same value; assertAlmostEqual allows tiny
floating-point rounding differences. Read metrics.py beside these examples.
"""

import math
import unittest

from product_ranker.metrics import dcg, paired_bootstrap, query_metrics


class TestMetrics(unittest.TestCase):
    """Group the small known-answer checks for ranking and uncertainty calculations."""

    def test_direct_gain_math(self):
        """Work out the order S,E using gains .1 and 1.

        The second position is divided by log2(3). Compare with the ideal E,S order
        to check NDCG. The declared gain numbers must be used directly, once.
        """

        self.assertAlmostEqual(dcg([0.1, 1], 3), 0.1 + 1 / math.log2(3))
        self.assertAlmostEqual(
            query_metrics(["S", "E"])["ndcg@3"], (0.1 + 1 / math.log2(3)) / (1 + 0.1 / math.log2(3))
        )

    def test_perfect_order(self):
        """Already ideal E,S,C,I ordering must have NDCG equal to 1."""

        self.assertEqual(query_metrics(["E", "S", "C", "I"])["ndcg@10"], 1)

    def test_zero_gain(self):
        """With only irrelevant items, require zero NDCG/MRR and a flag marking zero
        ideal gain.
        """

        result = query_metrics(["I", "I"])
        self.assertEqual(result["ndcg@3"], 0)
        self.assertEqual(result["mrr"], 0)
        self.assertEqual(result["zero_idcg"], 1)

    def test_short_list_precision(self):
        """A single useful item gives precision 1; the first useful item in position 2
        gives MRR 1/2.
        """

        self.assertEqual(query_metrics(["S"])["precision@3"], 1)
        self.assertEqual(query_metrics(["C", "E"])["mrr"], 0.5)

    def test_invalid_labels(self):
        """An empty list or unknown label must raise ValueError rather than produce a
        misleading score.
        """

        for labels in ([], ["unknown"]):
            with self.assertRaises(ValueError):
                query_metrics(labels)

    def test_bootstrap_paired_and_reproducible(self):
        """Every left value is .1 larger than its matching right value.

        Require average difference .1 and the same uncertainty output on repeated
        calls with the same seed. This checks the calculation, not measured model
        gains.
        """

        result = paired_bootstrap([0.5, 0.7], [0.4, 0.6], samples=100)
        self.assertAlmostEqual(result["difference"], 0.1)
        self.assertEqual(result, paired_bootstrap([0.5, 0.7], [0.4, 0.6], samples=100))

    def test_invalid_bootstrap(self):
        """Refuse mismatched/empty comparison lists before randomly resampling them."""

        with self.assertRaises(ValueError):
            paired_bootstrap([1], [])
