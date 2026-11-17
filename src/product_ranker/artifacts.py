"""Save and load the files needed to use an already-trained model.

We call the saved group of files a bundle. features.json holds word/feature
rules, model.json holds model settings/numbers, ranker.txt optionally holds
tree data, and manifest.json lists their file fingerprints.

experiment.py saves bundles; cli.py loads BundleScorer, whose score() is used
by contracts.rank(). JSON is a text format for dictionaries/lists/numbers.
The model folder must come from a trusted source. Fingerprints detect changed
bytes; they do not prove that whoever made the files was trustworthy.
"""

import json
import math
from pathlib import Path

from .data import file_hash

MAX_JSON_BYTES = 16 * 1024 * 1024


def _unique(pairs):
    """Make a dictionary while refusing a repeated JSON field name.

    pairs is a list of (key,value) items supplied by the JSON reader. Normally a
    repeated key silently replaces its earlier value. Raise ValueError instead,
    so different readers cannot disagree about which value the input meant.
    """

    result = {}
    # The loop unpacks each two-item pair into key and value. A dictionary
    # remembers keys already seen; a duplicate causes an error before it can overwrite.
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def read_json(path: Path, *, limit: int = MAX_JSON_BYTES):
    """Read a limited-size local JSON file and refuse ambiguous/invalid values.

    path is the selected file. limit is a byte limit, not a character limit.
    Return decoded Python data. Reject duplicate field names, NaN/infinity and
    huge numbers that overflow. File/format errors are passed to the caller.
    No Python code is executed from the JSON file.
    """

    with path.open("rb") as stream:
        # Read one byte more than allowed. That lets us detect an oversized file
        # without loading its whole contents into memory.
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("JSON size limit exceeded")

    def invalid_constant(_):
        """Stop the JSON reader when it finds NaN or Infinity.

        _ is the literal text the reader passed in; we do not need to use or echo
        it.
        Raising ValueError tells the surrounding read operation to fail.
        """

        raise ValueError("nonfinite JSON number")

    def finite_float(value):
        """Convert decimal/exponent text to a number, checking overflow too.

        For example, 1e1000 can become infinity even without an Infinity token in
        the
        file. Refuse that result. Otherwise return the normal decimal number.
        """

        result = float(value)
        if not math.isfinite(result):
            raise ValueError("nonfinite JSON number")
        return result

    # Pass the FUNCTIONS below as parser options, not function() results.
    # The JSON reader calls them when it meets an object, special number, or decimal.
    # utf-8-sig accepts normal UTF-8 text and an optional leading byte-order marker.
    return json.loads(
        raw.decode("utf-8-sig"),
        object_pairs_hook=_unique,
        parse_constant=invalid_constant,
        parse_float=finite_float,
    )


def write_json(path: Path, value):
    """Create a NEW file containing readable JSON data.

    path's folder must already exist. value is the dictionary/list to save.
    Mode x refuses an existing file, protecting earlier results. Invalid numbers
    or a failed write raise errors; a failed new write may leave a partial file.
    """

    # with closes the file on exit. "x" creates it only if absent. indent=2
    # makes JSON readable; ensure_ascii=False keeps readable Unicode; allow_nan=False
    # refuses NaN/infinity in saved results.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def save_bundle(directory: Path, features, model: dict, booster=None) -> None:
    """Write the learned feature rules and model into a new folder.

    features supplies to_dict(); model contains ordinary saved numbers/settings.
    booster, if present, saves LightGBM's trees. Finally write a manifest containing
    the fingerprints of those files. Return nothing. Existing output is refused;
    an interrupted/failed write may leave an incomplete folder.
    """
    # Create missing parent folders too. exist_ok=False rejects an existing
    # bundle folder so earlier model evidence cannot be silently replaced.
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "features.json", features.to_dict())
    write_json(directory / "model.json", model)
    names = ["features.json", "model.json"]
    if booster is not None:
        booster.save_model(str(directory / "ranker.txt"))
        names.append("ranker.txt")
    # Write the manifest LAST, after the data exists. This dictionary
    # comprehension maps each saved filename to its actual file fingerprint.
    write_json(
        directory / "manifest.json",
        {"schema": 1, "files": {n: file_hash(directory / n) for n in names}},
    )


class BundleScorer:
    """Load one saved model so rank() can ask it for product scores.

    self.features remembers text-to-number rules; self.model stores model settings;
    self.booster optionally stores trees. version identifies the saved files.
    score() predicts only: it does not train or collect customer feedback.
    """

    def __init__(self, directory: Path, *, semantic_path: str | None = None):
        """Check the selected local files and load their saved model data.

        directory must exist. semantic_path must supply the matching local encoder
        if
        the saved feature rules used one. Reject unexpected filenames, changed files
        and incompatible feature settings. Reads files/uses memory; writes nothing.
        The CLI may fall back to original product order if this cannot load.
        """

        directory = directory.resolve(strict=True)
        manifest = read_json(directory / "manifest.json", limit=16384)
        if manifest.get("schema") != 1 or not isinstance(manifest.get("files"), dict):
            raise ValueError("invalid manifest")
        # Only the fixed names below are allowed. A manifest cannot select a path
        # such as ../outside or tell the program to load an arbitrary Python module.
        names = set(manifest["files"])
        if names not in (
            {"features.json", "model.json"},
            {"features.json", "model.json", "ranker.txt"},
        ):
            raise ValueError("unexpected artifact names")
        # items() gives (filename,fingerprint) pairs. Check file size, reject direct
        # file links, and recalculate the fingerprint before reading model contents.
        for name, digest in manifest["files"].items():
            path = directory / name
            if (
                path.is_symlink()
                or path.stat().st_size > 32 * 1024 * 1024
                or file_hash(path) != digest
            ):
                raise ValueError("artifact size/digest mismatch")
        from .features import FEATURE_VERSION, Features

        # Load the original word positions/weights and feature order. Learning new
        # word rules from this request would change what the saved model inputs mean.
        self.features = Features.from_dict(read_json(directory / "features.json"), semantic_path)
        self.model = read_json(directory / "model.json")
        if self.model.get("kind") not in {"tfidf", "semantic", "logistic", "lambdamart"}:
            raise ValueError("unknown model kind")
        self.version = file_hash(directory / "manifest.json")
        self.feature_version = FEATURE_VERSION
        self.booster = None
        # This kind of model also needs its saved trees. Only import LightGBM when
        # those trees are actually needed; simpler model parameters are in JSON.
        if self.model["kind"] == "lambdamart":
            if "ranker.txt" not in names:
                raise ValueError("missing native ranker")
            import lightgbm as lgb

            self.booster = lgb.Booster(model_file=str(directory / "ranker.txt"))

    def score(self, query, candidates):
        """Calculate one score for each supplied product for this query.

        Make (query,product) pairs, convert them to a number table, then use
        predict()
        from models.py. Keep the input order. rank() will sort and check the
        results.
        Errors go back to rank(), which can report explicit fallback.
        """

        from .models import predict

        # The same query is paired with EACH candidate c. The list comprehension
        # builds the pairs; transform supplies one feature row per pair.
        x = self.features.transform([(query, c) for c in candidates])
        return predict(self.model, x, self.booster)
