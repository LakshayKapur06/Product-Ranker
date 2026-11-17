"""Check that saving/loading numerical models preserves their calculations.

These tests need NumPy, sklearn and LightGBM. If they cannot be found, unittest
skips the class: a skip is NOT a successful numerical check. The shared fixture
from test_data.py is made-up test input, not a relevance benchmark.

assert_allclose compares number arrays allowing tiny rounding differences.
TemporaryDirectory keeps model files separate from real experiment outputs.
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

from test_data import fixture

from product_ranker import Candidate
from product_ranker.artifacts import BundleScorer, save_bundle
from product_ranker.data import prepare_rows
from product_ranker.features import Features, row_pair
from product_ranker.models import predict, train_logistic, train_ranker

# find_spec asks whether Python can find a module. all requires each one.
# The decorator below skips these tests when READY is false; when true, the
# tests must still run to show that the packages/models actually work.
READY = all(importlib.util.find_spec(name) for name in ("numpy", "sklearn"))


@unittest.skipUnless(READY, "NumPy and scikit-learn required")
class TestScientific(unittest.TestCase):
    """Run the save/load checks only when required numerical packages can be found."""

    def test_streamed_tfidf_fit_matches_standard_fit(self):
        """Check the large-run algorithm, including terms tied at the cap."""
        import numpy as np

        pairs = [
            ("winter boot", Candidate("a", "Blue winter boot", "warm warm wool")),
            ("winter boot", Candidate("b", "Red winter boot", "warm fleece")),
            ("summer sandal", Candidate("c", "Red sandal")),
            ("spring shoe", Candidate("d", "Blue shoe", "summer summer")),
        ]
        standard = Features(max_features=7).fit(pairs)
        streamed = Features(max_features=7)
        streamed._fit_vocabulary_from_counts(pairs)
        self.assertEqual(streamed.to_dict(), standard.to_dict())
        np.testing.assert_array_equal(streamed.transform(pairs), standard.transform(pairs))

    def test_semantic_product_text_mode_survives_bundle_reload(self):
        """Keep offline and serving text rules consistent for title-only encoders."""
        pairs = [("winter boot", Candidate("a", "Blue winter boot", "warm wool"))]
        fitted = Features(semantic_text_mode="title").fit(pairs)
        rules = fitted.to_dict()
        restored = Features.from_dict(rules)
        self.assertEqual(restored.semantic_product_text("title", "body"), "title")
        del rules["semantic_text_mode"]
        legacy = Features.from_dict(rules)
        self.assertEqual(legacy.semantic_product_text("title", "body"), "title body")

    def test_feature_identity_and_bundle_roundtrip(self):
        """Learn word rules from training, save/rebuild them, and compare the numbers.

        Then train a tiny logistic model, save/load its bundle and compare loaded
        scores with direct scores. Include a new example product to exercise normal
        prediction input. Equal calculations show consistent loading, not good
        accuracy.
        """

        import numpy as np

        ex, products = fixture()
        rows, _ = prepare_rows(ex, products)
        pairs = [row_pair(r) for r in rows["train"]]
        features = Features().fit(pairs)
        x = features.transform(pairs)
        # Turn learned rules into plain saved data, then rebuild an object from
        # that data. Its word columns/weights should produce the same feature table.
        restored = Features.from_dict(features.to_dict())
        np.testing.assert_allclose(x, restored.transform(pairs))
        # Use several small batches, including a shorter last batch. Their feature
        # rows must stay in the same order as the original training labels.
        np.testing.assert_allclose(x, restored.transform_batches(pairs, batch_size=5))
        model = train_logistic(x, rows["train"])
        # Use the real bundle writer/loader in a disposable test folder. Checking
        # score equality is stronger than just checking that files were created.
        with tempfile.TemporaryDirectory() as temp:
            bundle = Path(temp) / "bundle"
            save_bundle(bundle, features, model)
            scorer = BundleScorer(bundle)
            candidates = [pairs[0][1], Candidate("fresh", "fixture")]
            np.testing.assert_allclose(
                scorer.score(pairs[0][0], candidates),
                predict(model, features.transform([(pairs[0][0], c) for c in candidates])),
            )

    @unittest.skipUnless(importlib.util.find_spec("lightgbm"), "LightGBM required")
    def test_lambdamart_native_roundtrip(self):
        """Train a tiny tree ranker, save/load it and compare one prediction.

        All splits use the same training word rules. Ten trees and min_child=1 are
        small test settings, not tuned benchmark choices. Require the loaded model
        and original model to calculate matching scores for a made-up held-out pair.
        """

        import numpy as np

        ex, products = fixture()
        rows, _ = prepare_rows(ex, products)
        pairs = {s: [row_pair(r) for r in rs] for s, rs in rows.items()}
        # Learn word rules ONLY from training. Apply the same rules to validation
        # and test, rather than giving those rows a different word-number meaning.
        features = Features().fit(pairs["train"])
        x = {s: features.transform(ps) for s, ps in pairs.items()}
        model, booster = train_ranker(
            x["train"],
            rows["train"],
            x["validation"],
            rows["validation"],
            n_estimators=10,
            min_child=1,
        )
        with tempfile.TemporaryDirectory() as temp:
            bundle = Path(temp) / "bundle"
            save_bundle(bundle, features, model, booster)
            scorer = BundleScorer(bundle)
            # Take one (query, Candidate) pair. The two names unpack that tuple.
            # Score it with both the loaded model and original model using matching
            # features.
            q, c = pairs["test"][0]
            np.testing.assert_allclose(
                scorer.score(q, [c]), predict(model, features.transform([(q, c)]), booster)
            )
