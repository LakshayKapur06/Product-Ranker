"""Check small workflow rules without training or reading the real dataset.

Every row/file here is made-up test input. Check text selection, ordering ties,
and saved-data checks by calling the SAME helper functions used in the project.
A test passing here does not mean model accuracy has been measured.
"""

import json
import tempfile
import unittest
from pathlib import Path

from product_ranker import Candidate
from product_ranker.artifacts import write_json
from product_ranker.data import file_hash
from product_ranker.experiment import evaluate, read_prepared
from product_ranker.features import product_text


class TestPipelineCore(unittest.TestCase):
    """Keep tests of several connected helper functions together."""

    def test_title_ablation_excludes_body_brand(self):
        """Give a product body/brand, then require title-only mode to leave them out of
        the model text.
        """

        candidate = Candidate("fixture", "plain title", "body words", "brand words")
        self.assertEqual(product_text(candidate, "title"), ("plain title", ""))

    def test_empty_body_has_no_marker_tokens(self):
        """With no brand/body content, require empty extra text rather than invented
        field-label words.
        """

        self.assertEqual(product_text(Candidate("fixture", "title")), ("title", ""))

    def test_evaluation_tie_uses_fixed_id(self):
        """Give equal scores in b,a order with the useful item named a.

        Offline evaluation must break the tie by ID, putting a first. The
        deliberately
        simple labels test that rule, not a model's ability to find good products.
        """

        rows = [
            {"group": "g", "product_id": "b", "esci_label": "I"},
            {"group": "g", "product_id": "a", "esci_label": "E"},
        ]
        result, predictions = evaluate(rows, [0, 0])
        self.assertEqual(predictions[0]["product_id"], "a")
        self.assertEqual(result["macro"]["ndcg@10"], 1)

    def test_prepared_hash_and_overlap_rechecked(self):
        """Save three different query rows and their correct fingerprints.

        First require a valid read. Then change test bytes without changing its
        saved
        fingerprint; the loader must notice. These rows are intentionally minimal
        because the test checks saved-data consistency, not feature training.
        """

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            hashes = {}
            for name in ("train", "validation", "test"):
                file = root / f"{name}.jsonl"
                file.write_text(json.dumps({"normalized_query": name}) + "\n", encoding="utf-8")
                # Record the fingerprint of the exact bytes just written. Each
                # dictionary
                # key is a split name, such as "train" or "test".
                hashes[name] = file_hash(file)
            write_json(root / "manifest.json", {"prepared_hashes": hashes})
            self.assertEqual(len(read_prepared(root)[0]), 3)
            # Deliberately alter only this temporary file AFTER a successful read.
            # Keep its old fingerprint so the next call must report changed data.
            (root / "test.jsonl").write_text("{}\n")
            with self.assertRaises(ValueError):
                read_prepared(root)

    def test_prepared_query_overlap_rejected(self):
        """Save the SAME query text in all splits, with correct file fingerprints.

        Even unchanged files can contain a bad experiment. Require rejection for
        shared query text, separately from the check for changed file bytes.
        """

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            hashes = {}
            for name in ("train", "validation", "test"):
                file = root / f"{name}.jsonl"
                file.write_text(json.dumps({"normalized_query": "same"}) + "\n", encoding="utf-8")
                hashes[name] = file_hash(file)
            # All fingerprints are correct on purpose. This test must fail because
            # queries overlap, not because a file changed.
            write_json(root / "manifest.json", {"prepared_hashes": hashes})
            with self.assertRaises(ValueError):
                read_prepared(root)
