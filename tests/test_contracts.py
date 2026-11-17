"""Check product ordering and safe use of its answer with made-up test data.

These are tests, not a trained model demo. unittest calls methods whose names
start with test_. It calls setUp() before each one to make fresh input objects.
self.assertEqual checks equal values; assertIs checks the SAME object;
assertRaises expects an error. A failed expectation makes the test fail.
Read contracts.py and integration.py for the code being checked.
"""

import math
import unittest
from dataclasses import FrozenInstanceError, replace

from product_ranker import Candidate, rank
from product_ranker.contracts import RankedItem
from product_ranker.integration import apply_result


class TestContract(unittest.TestCase):
    """Keep the related ordering/input tests in one unittest TestCase class."""

    def setUp(self):
        """Make two fresh example products, a and b, before each test runs."""

        self.candidates = [Candidate("a", "fixture title"), Candidate("b", "other fixture")]

    def test_no_model_is_explicit_fallback(self):
        """With no model, require fallback and None scores rather than made-up score
        numbers.
        """

        result = rank("fixture", self.candidates, "r", "v")
        self.assertEqual(result.status, "fallback")
        self.assertTrue(all(i.score is None for i in result.items))

    def test_empty_is_success(self):
        """No products is a valid empty answer; no model is needed to return it."""

        self.assertEqual(rank("fixture", [], "r", "v").status, "ok")

    def test_invalid_query_precedes_fallback(self):
        """Try empty, non-text, overlong and control-character query values.

        Every case must raise ValueError before trying a model. subTest labels the
        individual cases so one failing case is easier to find in test output.
        """

        for query in ("", " ", 123, "x" * 2049, "bad\x00query"):
            with self.subTest(query_type=type(query).__name__), self.assertRaises(ValueError):
                rank(query, self.candidates, "r", "v")

    def test_duplicate_ids(self):
        """Refuse a list containing the same product ID twice: an answer must identify
        each product once.
        """

        with self.assertRaises(ValueError):
            rank("q", [self.candidates[0]] * 2, "r", "v")

    def test_candidate_limit(self):
        """Build 101 different IDs and check that the 100-product limit is enforced."""

        with self.assertRaises(ValueError):
            rank("q", [Candidate(str(i), "fixture") for i in range(101)], "r", "v")

    def test_candidate_schema(self):
        """Refuse a missing title, an extra stock field, and None instead of a product
        dictionary.
        """

        for obj in ({"id": "x"}, {"id": "x", "title": "t", "stock": 5}, None):
            with self.assertRaises(ValueError):
                Candidate.from_dict(obj)

    def test_candidate_immutable(self):
        """Try to change a frozen Candidate field and require the expected
        FrozenInstanceError.
        """

        with self.assertRaises(FrozenInstanceError):
            self.candidates[0].title = "changed"

    def test_sort_and_stable_tie(self):
        """First favor product b, then give both products the same score.

        The first answer must be b,a. The tied answer must keep a,b. A tiny pretend
        model gives controlled scores so the test needs no ML package or training.
        """

        class Model:
            """A pretend scorer storing fixed version names and a score() method."""

            version, feature_version = "fixture-model", "fixture-features"

            def score(self, query, candidates):
                """Return two known scores in input order; the second product should
                come first.
                """

                return [0.1, 0.9]

        result = rank("q", self.candidates, "r", "v", Model())
        self.assertEqual([i.id for i in result.items], ["b", "a"])
        # Replace only this pretend method with equal scores. *args accepts any
        # passed positional arguments; we ignore them because this is controlled test
        # data.
        Model.score = lambda *args: [1, 1]
        self.assertEqual(
            [i.id for i in rank("q", self.candidates, "r", "v", Model()).items], ["a", "b"]
        )

    def test_bad_scores_fallback_without_details(self):
        """Try an invalid score, then an incorrect number of scores.

        Both cases must produce explicit fallback. The product inputs remain valid;
        the failure is deliberately caused by the pretend scorer.
        """

        class Model:
            """A deliberately bad pretend scorer used only to test failure handling."""

            version, feature_version = "test", "test"

            def score(self, *args):
                """Return NaN (not a valid ordinary number) for the first product to
                force fallback.
                """

                return [math.nan, 1]

        self.assertEqual(rank("q", self.candidates, "r", "v", Model()).status, "fallback")
        Model.score = lambda *args: [1]
        self.assertEqual(rank("q", self.candidates, "r", "v", Model()).status, "fallback")

    def test_host_preserves_records_and_rejects_stale(self):
        """Use a known reversed answer with original records containing price/stock.

        Check that the same original dictionary objects are returned in the new
        order.
        Then cancel or change the expected request/data version; each must keep old
        order.
        """

        original = [{"id": "a", "price": "host-only"}, {"id": "b", "stock": "host-only"}]
        # replace() makes a new copy of a frozen dataclass with selected fields
        # changed. This gives us a known successful response without needing a real
        # model.
        result = replace(
            rank("q", self.candidates, "r", "v"),
            status="ok",
            items=(RankedItem("b", 2), RankedItem("a", 1)),
        )
        reordered = apply_result(original, result, request_id="r", catalogue_revision="v")
        # assertIs is stronger than equal values: it requires the SAME dictionary,
        # showing that the model did not rebuild or replace host-owned facts.
        self.assertIs(reordered[0], original[1])
        for kwargs in ({"cancelled": True}, {"request_id": "late"}, {"catalogue_revision": "new"}):
            # Start with valid expectations; **kwargs adds/replaces just one test
            # condition. **args below passes dictionary entries as named function
            # arguments.
            args = {"request_id": "r", "catalogue_revision": "v", **kwargs}
            self.assertEqual(apply_result(original, result, **args), original)

    def test_host_rejects_invented_ids(self):
        """An answer naming a product outside the input list must leave the original
        records unchanged.
        """

        original = [{"id": "a"}, {"id": "b"}]
        result = replace(
            rank("q", self.candidates, "r", "v"), status="ok", items=(RankedItem("foreign", 1),)
        )
        self.assertEqual(
            apply_result(original, result, request_id="r", catalogue_revision="v"), original
        )

    def test_host_ignores_reordered_fallback(self):
        """Even a fallback answer listing reversed IDs must keep the app's original
        product order.
        """

        original = [{"id": "a"}, {"id": "b"}]
        result = replace(
            rank("q", self.candidates, "r", "v"),
            items=(RankedItem("b", None), RankedItem("a", None)),
        )
        self.assertEqual(
            apply_result(original, result, request_id="r", catalogue_revision="v"), original
        )
