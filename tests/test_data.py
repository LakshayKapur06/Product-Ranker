"""Check data preparation using small made-up tables.

fixture() builds fresh example/product lists for each test. A fixture is just
known test input; these are NOT downloaded ESCI rows. Change one thing at a
time and check that prepare_rows notices the expected problem.
unittest's assertRaises(ValueError) means "this call must refuse this input".
Related code is data.py and models.groups().
"""

import unittest
from copy import deepcopy

from product_ranker.data import normalize_query, prepare_rows
from product_ranker.models import groups


def fixture():
    """Create ten example queries, each with two product/label records.

    range(10) gives 0..9. Queries 0..7 have training membership; 8..9 test.
    Each has one E and one I label, so we can count whether whole groups survive
    selection. Return separate examples/products lists. These toy titles do not
    measure model quality or represent a real catalogue.
    """

    examples, products = [], []
    # Each i creates a query. The inner j loop creates two products for it.
    # f"p{i}-{j}" inserts those numbers into a distinct product-ID string.
    for i in range(10):
        for j, label in enumerate(("E", "I")):
            id_ = f"p{i}-{j}"
            products.append(
                {"product_id": id_, "product_locale": "us", "product_title": "fixture product"}
            )
            examples.append(
                {
                    "query_id": f"q{i}",
                    "query": f"fixture need {i}",
                    "product_id": id_,
                    "product_locale": "us",
                    "small_version": 1,
                    "split": "train" if i < 8 else "test",
                    "esci_label": label,
                }
            )
    return examples, products


class TestData(unittest.TestCase):
    """Keep the tests for joins, repeated rows, query splits and group sizes together."""

    def test_whole_query_disjoint_splits(self):
        """Select a few whole query groups and check the resulting lists.

        Query text must not be shared across train/validation/test. Every selected
        query must still have both products. Also check the recorded 20 original
        rows.
        """

        ex, products = fixture()
        rows, manifest = prepare_rows(ex, products, max_train_queries=2)
        membership = [set(r["normalized_query"] for r in split) for split in rows.values()]
        self.assertFalse(membership[0] & membership[1])
        self.assertFalse(membership[0] & membership[2])
        # Counter counts rows per query. All counts should still be 2, showing
        # that selection kept both products instead of sampling separate rows.
        for split in rows.values():
            self.assertTrue(
                all(
                    count == 2
                    for count in __import__("collections")
                    .Counter(r["group"] for r in split)
                    .values()
                )
            )
        self.assertEqual(manifest["counts"]["input_examples"], 20)

    def test_query_text_leakage_excluded(self):
        """Give training q0 the same query words as test q8, with case/space changes.

        Different IDs must not hide a repeated request. Count and remove all of q0
        from both training and validation so it cannot teach the held-out answer.
        """

        ex, products = fixture()
        ex[0]["query"] = ex[1]["query"] = " FIXTURE need 8 "
        rows, report = prepare_rows(ex, products)
        self.assertEqual(report["counts"]["train_groups_overlapping_test"], 1)
        self.assertFalse(any(r["query_id"] == "q0" for r in rows["train"] + rows["validation"]))

    def test_composite_product_key(self):
        """Add Japanese text sharing a US product ID; require the join to keep the
        correct US text.
        """

        ex, products = fixture()
        # ** copies the first product dictionary, then the later keys replace
        # its locale/title. The original product is left unchanged.
        foreign = {**products[0], "product_locale": "jp", "product_title": "wrong locale"}
        rows, _ = prepare_rows(ex, [foreign, *products])
        self.assertFalse(
            any(r["product_title"] == "wrong locale" for split in rows.values() for r in split)
        )

    def test_duplicate_product_rejected(self):
        """The same (locale,product ID) twice is ambiguous and must be refused."""

        ex, products = fixture()
        with self.assertRaises(ValueError):
            prepare_rows(ex, products + [products[0]])

    def test_conflicting_labels_rejected(self):
        """Give one query/product both E and I answers and require an error."""

        ex, products = fixture()
        with self.assertRaises(ValueError):
            prepare_rows(ex + [{**ex[0], "esci_label": "I"}], products)

    def test_duplicate_pair_counted(self):
        """An identical repeated judgment should be counted as a duplicate, not another
        training example.
        """

        ex, products = fixture()
        # deepcopy makes a separate but equal dictionary. Duplicate detection
        # must use the data identity, not whether it is the same Python object.
        # _ means we do not need the returned split rows in this test.
        _, report = prepare_rows(ex + [deepcopy(ex[0])], products)
        self.assertEqual(report["counts"]["duplicate_pairs"], 1)

    def test_missing_product_reported(self):
        """Remove one product text record; require the missing join to be counted
        rather than filled with made-up text.
        """

        ex, products = fixture()
        _, report = prepare_rows(ex, products[1:])
        self.assertEqual(report["counts"]["unjoined"], 1)

    def test_normalization_preserves_units_negation(self):
        """Ignore case/spaces while keeping the word not and the amount 24oz in the
        comparison text.
        """

        self.assertEqual(normalize_query("  NOT 24oz "), "not 24oz")

    def test_group_alignment(self):
        """Convert a,a,b to sizes [2,1]; refuse a,b,a because one query is split into
        separate runs.
        """

        self.assertEqual(groups([{"group": "a"}, {"group": "a"}, {"group": "b"}]), [2, 1])
        with self.assertRaises(ValueError):
            groups([{"group": "a"}, {"group": "b"}, {"group": "a"}])
