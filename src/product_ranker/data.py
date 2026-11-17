"""Read product/query data and keep training and checking examples separate.

ESCI is the dataset. One file says how well a product matches a query; another
contains product text. A query is a shopping request. A label is its known
answer: E=exact, S=alternative, C=accessory, I=irrelevant.

Training data teaches the model. Validation data chooses settings. Test data
checks the final choice. Keep all products for one query together, so the model
does not learn a request in training and meet it again as a supposedly new test.

prepare_rows does the checks on Python lists/dictionaries. load_esci adds file
reading. A manifest is simply a dictionary recording counts, settings and file
fingerprints so later runs can be checked. experiment.py calls these functions.
"""

import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

from .metrics import GAINS

# Names of the product columns we actually use. A tuple groups the four
# strings together. Price/stock are not silently invented as extra dataset fields.
TEXT_FIELDS = ("product_title", "product_description", "product_bullet_point", "product_brand")


class ESCIPointerError(ValueError):
    """Signal that GitHub supplied a small LFS reference instead of dataset rows."""


def normalize_query(value: str) -> str:
    """Make a comparison copy of query text to help find repeated requests.

    Make equivalent written forms more consistent, ignore letter case, and replace
    multiple spaces with one. Keep numbers and words such as "not". The original
    query still goes to the model; this copy is only for duplicate/split checks.
    """

    # Work from the inside outward: normalize written forms, then casefold
    # (ignore case). re.sub replaces each run of whitespace (\s+) with one space.
    # strip removes spaces at the ends. r"..." keeps regex backslashes literal.
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value).casefold()).strip()


def group_key(row: dict) -> str:
    """Give all products for one query the same group name.

    row is a dataset dictionary. Combine product_locale (market/language code)
    and query_id, then turn that two-item list into JSON text. Keeping both avoids
    mixing queries from different markets. Product ID is not part of a query group.
    """

    return json.dumps([row["product_locale"], str(row["query_id"])], ensure_ascii=False)


def file_hash(path: Path) -> str:
    """Read a file and calculate its SHA-256 fingerprint.

    A fingerprint is a short string calculated from all the file's bytes. We use
    it to notice when data/model files change. Read small pieces rather than the
    whole file at once. Return the fingerprint text; file errors are passed back.
    A matching fingerprint does not tell us who created or approved the file.
    """

    digest = hashlib.sha256()
    # with closes the file automatically when the block ends. "rb" means
    # read bytes, rather than decoding them as text. stream is the open file.
    with path.open("rb") as stream:
        # lambda defines a tiny unnamed function that reads the next 1 MiB.
        # iter(function, stop_value) keeps calling it until it returns empty bytes b"".
        # Each piece contributes to the same fingerprint.
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_rows(
    examples: list[dict],
    products: list[dict],
    *,
    seed: int = 42,
    validation_fraction: float = 0.2,
    max_train_queries: int | None = None,
    max_test_queries: int | None = None,
) -> tuple[dict[str, list[dict]], dict]:
    """Combine query labels with product text, then make three separate data lists.

    examples: query/product/label dictionaries. products: product-text dictionaries.
    seed: a number that lets us repeat random choices. validation_fraction: fraction
    of remaining training queries to reserve for choosing settings. Optional query
    limits cap whole groups, not individual products.

    Return (splits, manifest). splits has train, validation and test lists; manifest
    explains counts and discarded rows. Do not change the input dictionaries.
    Missing/invalid fields can raise KeyError/ValueError. This function reads no
    files and trains no model. Tests use clearly labelled made-up examples.
    """
    if not 0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between zero and 0.5")
    for limit in (max_train_queries, max_test_queries):
        if limit is not None and (type(limit) is not int or limit < 2):
            raise ValueError("query limits must be >=2 or null")
    # Step 1: make a lookup dictionary: (locale, product ID) -> product text.
    # The pair in parentheses is a tuple used as one dictionary key. ID alone could
    # accidentally select a record from another market.
    lookup = {}
    for product in products:
        key = (product["product_locale"], str(product["product_id"]))
        if key in lookup:
            raise ValueError("duplicate product composite key")
        lookup[key] = product
    # Step 2: clean will hold usable combined rows. pairs remembers labels we
    # already saw; query_texts remembers the text used for each query ID.
    # This line assigns three starting values to three variable names.
    clean, pairs, query_texts = [], {}, {}
    # Counter is a dictionary for counts. An unseen key starts at zero, so
    # counts["unjoined"] += 1 can count a missing product without setting it up first.
    counts = Counter(input_examples=len(examples), input_products=len(products))
    for example in examples:
        # Keep the declared US/small-version data only. .get returns None for a
        # missing key; unlike example["key"], it does not immediately raise KeyError.
        if example.get("product_locale") != "us" or example.get("small_version") != 1:
            counts["outside_scope"] += 1
            continue
        if example.get("split") not in {"train", "test"}:
            raise ValueError("unexpected official split")
        query, label = example.get("query"), example.get("esci_label")
        if not isinstance(query, str) or not query.strip() or label not in GAINS:
            raise ValueError("invalid query or ESCI label")
        if example.get("query_id") is None or example.get("product_id") is None:
            raise ValueError("missing query/product identity")
        group = group_key(example)
        normalized = normalize_query(query)
        if group in query_texts and query_texts[group] != normalized:
            raise ValueError("query ID has inconsistent text")
        query_texts[group] = normalized
        # Remember this exact query/product/split combination. A repeated identical
        # label is redundant; contradictory labels need an error, not a random choice.
        pair = (example["split"], group, str(example["product_id"]))
        if pair in pairs:
            if pairs[pair] != label:
                raise ValueError("conflicting pair judgments")
            counts["duplicate_pairs"] += 1
            continue
        pairs[pair] = label
        # Look up the matching product text. If it is missing, count that problem
        # and skip this row using continue; do not make up a description.
        product = lookup.get(("us", str(example["product_id"])))
        if product is None:
            counts["unjoined"] += 1
            continue
        # Turn missing text into "". Reject non-text values instead of quietly
        # turning an unexpected object into a product description.
        fields = {}
        for field in TEXT_FIELDS:
            value = product.get(field)
            if value is None:
                value = ""
            if not isinstance(value, str):
                raise ValueError("non-text product field")
            fields[field] = value
        if not any(fields[field].strip() for field in TEXT_FIELDS):
            counts["empty_product"] += 1
            continue
        counts["missing_title"] += int(not fields["product_title"].strip())
        # ** copies dictionary entries into a NEW dictionary. Add product text and
        # our group/comparison keys without editing the original example.
        clean.append({**example, **fields, "group": group, "normalized_query": normalized})
    # Step 3: find query IDs/text already in test. A set comprehension collects
    # distinct values. Remove matching TRAINING groups; keep official test membership.
    test_groups = {r["group"] for r in clean if r["split"] == "test"}
    test_text = {r["normalized_query"] for r in clean if r["split"] == "test"}
    train = [r for r in clean if r["split"] == "train"]
    excluded = {
        r["group"] for r in train if r["group"] in test_groups or r["normalized_query"] in test_text
    }
    counts["train_groups_overlapping_test"] = len(excluded)
    train = [r for r in train if r["group"] not in excluded]
    # Step 4: choose validation by query text, not separate product rows. Start
    # from a sorted list and shuffle with a fixed seed so the choice can be repeated.
    texts = sorted({r["normalized_query"] for r in train})
    random.Random(seed).shuffle(texts)
    if len(texts) < 2:
        raise ValueError("need >=2 distinct training query texts after exclusions")
    # Take the chosen fraction, with at least one query text. [:n] means the
    # first n items. Every product for a selected query goes to the same split.
    val_texts = set(texts[: max(1, int(len(texts) * validation_fraction))])
    splits = {
        "train": [r for r in train if r["normalized_query"] not in val_texts],
        "validation": [r for r in train if r["normalized_query"] in val_texts],
        "test": [r for r in clean if r["split"] == "test"],
    }
    for name, rows in splits.items():
        # Step 5: use the test cap for test; use the train cap for train/validation.
        # If a split is too large, randomly choose whole groups and keep all their
        # products.
        limit = max_test_queries if name == "test" else max_train_queries
        groups = sorted({r["group"] for r in rows})
        if limit and len(groups) > limit:
            selected = set(random.Random(seed).sample(groups, limit))
            rows = [r for r in rows if r["group"] in selected]
        # Sort first by query group, then by product ID. key=lambda r gives a small
        # function telling sort what to compare. Keeping each group together is
        # required by the tree-ranking model.
        rows.sort(key=lambda r: (r["group"], str(r["product_id"])))
        if not rows:
            raise ValueError(f"empty {name} split")
        splits[name] = rows
    # Step 6: record how much usable data remains and how labels are distributed.
    # Counts describe this selected experiment, not a claimed model accuracy.
    summary = {
        name: {
            "rows": len(rows),
            "queries": len({r["group"] for r in rows}),
            "labels": dict(Counter(r["esci_label"] for r in rows)),
        }
        for name, rows in splits.items()
    }
    for name, rows in splits.items():
        labels_by_group = {}
        for row in rows:
            # setdefault creates an empty list only when this group is first seen.
            # Then append adds the current label to the list for that group.
            labels_by_group.setdefault(row["group"], []).append(row["esci_label"])
        sizes = [len(labels) for labels in labels_by_group.values()]
        summary[name]["constant_label_queries"] = sum(
            len(set(labels)) == 1 for labels in labels_by_group.values()
        )
        summary[name]["candidates_min_max"] = [min(sizes), max(sizes)]
    membership = {name: sorted({r["group"] for r in rows}) for name, rows in splits.items()}
    # A new query can still mention a product seen in training. Count that
    # overlap separately; different query groups do not guarantee new products.
    train_ids = {str(r["product_id"]) for r in splits["train"]}
    return splits, {
        "counts": dict(counts),
        "splits": summary,
        "query_membership": membership,
        "seed": seed,
        "validation_fraction": validation_fraction,
        "test_seen_product_rows": sum(str(r["product_id"]) in train_ids for r in splits["test"]),
    }


def load_esci(directory: Path, **options) -> tuple[dict, dict]:
    """Read the two official local Parquet files and prepare a small experiment.

    Parquet is a file format for tables. directory must contain the two expected
    filenames below. **options passes settings such as seed and query limits on
    to prepare_rows using their names.

    Check repeated test queries before taking a smaller sample. Read product text
    in batches to avoid keeping the entire product file in memory. Return splits
    and a manifest including source-file fingerprints. No download happens here.
    Missing packages/files or bad data raise errors for the calling CLI to handle.
    """
    examples_path = directory / "shopping_queries_dataset_examples.parquet"
    products_path = directory / "shopping_queries_dataset_products.parquet"
    # A downloaded GitHub ZIP can name these files .parquet even when they
    # only contain a link description. Read a few bytes to catch that case.
    for path in (examples_path, products_path):
        with path.open("rb") as stream:
            if stream.read(42).startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise ESCIPointerError("ESCI download contains Git LFS pointers")
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    # Step 1: read only US/small-version example rows. pandas represents the
    # result as a table called a DataFrame.
    examples = pd.read_parquet(
        examples_path, filters=[("product_locale", "==", "us"), ("small_version", "==", 1)]
    )
    if (
        examples[["query", "query_id", "product_id"]].isna().any().any()
        or not examples["query"].map(lambda q: isinstance(q, str) and bool(q.strip())).all()
    ):
        raise ValueError("missing/invalid query identity in source")
    if (
        not examples["esci_label"].isin(GAINS).all()
        or not examples["split"].isin(["train", "test"]).all()
    ):
        raise ValueError("invalid source label/split")
    # Step 2: .map applies normalize_query to each query cell. .assign adds a
    # temporary comparison column. Use ALL official test queries for this check,
    # including ones that will not be selected for the small experiment.
    examples = examples.assign(_norm=examples["query"].map(normalize_query))
    original_rows = len(examples)
    official_test = examples[examples["split"] == "test"]
    # For pandas columns, & means both conditions and | means either condition,
    # checked separately for every row. .isin(...) asks whether a value is in a set.
    overlaps = (examples["split"] == "train") & (
        examples["_norm"].isin(set(official_test["_norm"]))
        | examples["query_id"].isin(set(official_test["query_id"]))
    )
    overlap_groups = int(examples.loc[overlaps, "query_id"].nunique())
    # overlaps is a column of True/False decisions. ~ reverses them. Selecting
    # examples[mask] keeps the rows whose mask is True, so remove overlapping training
    # rows.
    examples = examples[~overlaps]
    # Step 3: choose a manageable number of whole queries before loading product
    # text. This reduces stored data; scanning/fingerprinting the files still takes
    # time.
    selected = []
    for split in ("train", "test"):
        subset = examples[examples["split"] == split]
        limit = options.get("max_test_queries" if split == "test" else "max_train_queries")
        if split == "train" and limit:
            import math

            # Ask for extra training-pool queries because some will later become
            # validation. ceil rounds upward. prepare_rows still applies the final caps.
            limit = math.ceil(limit / (1 - options.get("validation_fraction", 0.2)))
        ids = sorted(set(subset["query_id"]), key=str)
        if limit and len(ids) > limit:
            ids = random.Random(options.get("seed", 42)).sample(ids, limit)
        selected.append(subset[subset["query_id"].isin(ids)])
    examples = pd.concat(selected).drop(columns="_norm")
    # Step 4: remember which products those queries need in one Arrow array.
    # Scan 4096 rows at a time. Reuse that array instead of converting the whole
    # wanted-ID set to a pandas column afresh for each batch.
    needed_ids = pa.array(sorted({str(id_) for id_ in examples["product_id"]}), type=pa.string())
    products = []
    for batch in pq.ParquetFile(products_path).iter_batches(
        batch_size=4096, columns=["product_id", "product_locale", *TEXT_FIELDS]
    ):
        # is_in answers "do we need this ID?" once per row. The second check
        # limits matches to US records, since an ID can exist in several locales.
        matching_ids = pc.is_in(batch["product_id"].cast(pa.string()), value_set=needed_ids)
        matching_locale = pc.equal(batch["product_locale"], "us")
        # Keep only rows that pass both checks. to_pylist makes one dictionary per
        # kept row and turns missing text into Python None for prepare_rows.
        products.extend(batch.filter(pc.and_(matching_ids, matching_locale)).to_pylist())
    # Step 5: pass ordinary row dictionaries to the common checking/splitting
    # function. The two values it returns are unpacked into splits and manifest.
    splits, manifest = prepare_rows(examples.to_dict("records"), products, **options)
    manifest["source_rows_in_scope_before_sampling"] = original_rows
    manifest["global_train_groups_overlapping_official_test"] = overlap_groups
    # Record the fingerprints/sizes of the actual files. This lets a later run
    # check whether it is using the same bytes, rather than trusting filenames alone.
    manifest["source_files"] = {
        p.name: {"sha256": file_hash(p), "bytes": p.stat().st_size}
        for p in (examples_path, products_path)
    }
    return splits, manifest
