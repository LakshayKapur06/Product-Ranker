"""Check file reading/writing and terminal commands with small made-up inputs.

TemporaryDirectory gives each test a separate folder and cleans it up afterward.
StringIO is like a text file kept in memory; redirect_stdout/redirect_stderr
let tests inspect what the CLI printed without launching another terminal.
assertRaises expects the code to reject a bad input. No real secrets/data are used.
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from product_ranker.artifacts import BundleScorer, read_json, write_json
from product_ranker.cli import main
from product_ranker.experiment import load_config


class TestIO(unittest.TestCase):
    """Group tests of JSON, output files, model paths and settings."""

    def test_json_duplicate_nonfinite_and_size(self):
        """Try repeated keys, NaN, and an overflowing number in separate files.

        All must be refused. Then write valid {} but allow only one byte; this must
        fail because the file is too large, independently of JSON correctness.
        """

        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "input.json"
            for value in ('{"a":1,"a":2}', '{"a":NaN}', '{"a":1e1000}'):
                file.write_text(value)
                with self.assertRaises(ValueError):
                    read_json(file)
            # Use valid JSON for this part so the only intended reason to fail is
            # the size limit, not one of the earlier malformed-number/key cases.
            file.write_text("{}")
            with self.assertRaises(ValueError):
                read_json(file, limit=1)

    def test_outputs_not_overwritten(self):
        """Write one output, then require FileExistsError instead of letting another
        write replace it.
        """

        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "out.json"
            write_json(file, {"fixture": True})
            with self.assertRaises(FileExistsError):
                write_json(file, {})

    def test_artifact_traversal_rejected_before_ml_import(self):
        """Make a manifest requesting ../outside instead of an allowed model filename.

        .. means the parent folder. The loader must refuse this path before loading
        ML packages or model files. No real model is needed for this test.
        """

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_json(root / "manifest.json", {"schema": 1, "files": {"../outside": "a"}})
            with self.assertRaises(ValueError):
                BundleScorer(root)

    def test_cli_fallback_without_dependencies(self):
        """Send a valid made-up query/product JSON request without a model.

        Require status code zero because explicit fallback is an allowed answer.
        Read the printed JSON and check fallback/None score, not fake model quality.
        """

        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "request.json"
            write_json(
                file,
                {
                    "query": "synthetic test",
                    "candidates": [{"id": "a", "title": "fixture"}],
                    "request_id": "r",
                    "catalogue_revision": "v",
                },
            )
            output = io.StringIO()
            # Temporarily send print output into the StringIO buffer. Pass a list of
            # arguments directly to main(), just as if they came from the terminal.
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(["rank", "--input", str(file)]), 0)
            # getvalue retrieves the captured text. json.loads turns that JSON text
            # back into a dictionary so its status/items can be checked.
            result = json.loads(output.getvalue())
            self.assertEqual(result["status"], "fallback")
            self.assertIsNone(result["items"][0]["score"])

    def test_cli_rejects_bad_input_without_echoing_it(self):
        """Send an unknown field with an obvious dummy private-looking name.

        Require error status two and make sure the raw field text is absent from
        the error output. It is a test marker, not a real credential.
        """

        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "request.json"
            file.write_text('{"secret-test-value": 1}')
            output = io.StringIO()
            with contextlib.redirect_stderr(output):
                self.assertEqual(main(["rank", "--input", str(file)]), 2)
            # The helpful error may explain its category, but should not repeat
            # arbitrary private-looking input back to logs or callers.
            self.assertNotIn("secret-test-value", output.getvalue())

    def test_invalid_configuration(self):
        """Try True or 100 for the worker limit, an unknown setting, and duplicate
        seeds.

        Each should be refused before training. True must not count as worker count
        1
        just because Python treats bool as a kind of int in some checks.
        """

        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "config.json"
            for config in (
                {"threads": True},
                {"threads": 100},
                {"unknown": 1},
                {"bandit_seeds": [1, 1]},
            ):
                file.write_text(json.dumps(config))
                with self.assertRaises(ValueError):
                    load_config(file)
