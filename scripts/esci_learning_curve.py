"""Prepare a fixed ESCI study and measure training-size effects on validation.

Run this file from the project root with src on PYTHONPATH. The prepare step
creates new data folders. The measure step reads only train and validation and
writes one result file for the requested size. The select step records the size.
Use the ordinary product_ranker CLI for held-out evaluation. Then compare-reference
scores the saved original model on the same held-out queries.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from time import perf_counter

from product_ranker.artifacts import BundleScorer, read_json, write_json
from product_ranker.data import file_hash, load_esci
from product_ranker.experiment import (
    evaluate,
    fit_core_models,
    load_config,
    read_prepared,
    read_prepared_split,
    write_prepared,
)
from product_ranker.features import Features, row_pair
from product_ranker.metrics import paired_bootstrap
from product_ranker.models import predict

TRAIN_SIZES = (1500, 5000, 15000)
FINAL_TEST_QUERIES = 2000
SAMPLE_SEED = 2601


def query_keys(rows):
    """Return both kinds of query identity so repeated text cannot cross roles."""
    return {row["group"] for row in rows}, {row["normalized_query"] for row in rows}


def exclude_seen(rows, identities):
    """Drop every row whose query ID or normalized text is already reserved."""
    groups, texts = identities
    return [
        row for row in rows if row["group"] not in groups and row["normalized_query"] not in texts
    ]


def sample_order(rows, seed):
    """Shuffle sorted query IDs so sampling does not depend on source row order."""
    groups = sorted({row["group"] for row in rows})
    random.Random(seed).shuffle(groups)
    return groups


def prepare_study(raw, reference, smoke, output):
    """Keep the reference validation fixed and create larger nested train sets.

    The wider pool uses the same checked ESCI join as the standard workflow.
    Previously evaluated test queries are excluded by ID and normalized text.
    Write the final holdout in each size folder so the normal CLI can use it.
    """
    if output.exists():
        raise FileExistsError(output)
    base, base_manifest = read_prepared(reference)
    smoke_manifest = read_json(smoke / "manifest.json")
    smoke_test = read_prepared_split(smoke, smoke_manifest, "test")
    # Request slightly more than we need. The extra pool rows cover queries that
    # turn out to be reserved for validation or already used in the reference.
    pool, source = load_esci(
        raw,
        seed=SAMPLE_SEED,
        validation_fraction=0.05,
        max_train_queries=TRAIN_SIZES[-1],
        max_test_queries=3000,
    )
    if (
        source["source_files"] != base_manifest["source_files"]
        or source["source_files"] != smoke_manifest["source_files"]
    ):
        raise ValueError("study and reference data fingerprints differ")
    base_train, validation = base["train"], base["validation"]
    base_groups = query_keys(base_train)[0]
    if len(base_groups) != TRAIN_SIZES[0]:
        raise ValueError("reference must contain the original 1,500 training queries")
    # Keep the first 1,500 exactly. Every larger size adds a longer prefix of
    # one shuffled list. Appending a prefix makes the sizes genuinely nested.
    extras = exclude_seen(pool["train"] + pool["validation"], query_keys(base_train + validation))
    added_groups = sample_order(extras, SAMPLE_SEED + 1)
    unseen_test = exclude_seen(pool["test"], query_keys(base["test"] + smoke_test))
    test_groups = set(sample_order(unseen_test, SAMPLE_SEED + 2)[:FINAL_TEST_QUERIES])
    test = [row for row in unseen_test if row["group"] in test_groups]
    if (
        len(added_groups) < TRAIN_SIZES[-1] - len(base_groups)
        or len(test_groups) != FINAL_TEST_QUERIES
    ):
        raise ValueError("pool is too small after removing previously used queries")
    # These checks use labels only to describe the cohort and to verify split
    # integrity. No model predictions for the reserved test set are made here.
    common = {"validation": validation, "test": test}
    for size in TRAIN_SIZES:
        keep = set(added_groups[: size - len(base_groups)])
        train = base_train + [row for row in extras if row["group"] in keep]
        train.sort(key=lambda row: (row["group"], row["product_id"]))
        rows = {"train": train, **common}
        splits = {}
        membership = {}
        for name, items in rows.items():
            membership[name] = sorted(query_keys(items)[0])
            splits[name] = {
                "rows": len(items),
                "queries": len(membership[name]),
                "labels": dict(Counter(row["esci_label"] for row in items)),
            }
        for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
            if len(exclude_seen(rows[first], query_keys(rows[second]))) != len(rows[first]):
                raise ValueError("study split overlap")
        train_products = {row["product_id"] for row in train}
        manifest = {
            "seed": base_manifest["seed"],
            "sample_seed": SAMPLE_SEED,
            "source_rows_in_scope_before_sampling": source["source_rows_in_scope_before_sampling"],
            "source_files": source["source_files"],
            "pool_counts": source["counts"],
            "global_train_groups_overlapping_official_test": source[
                "global_train_groups_overlapping_official_test"
            ],
            "query_membership": membership,
            "splits": splits,
            "reference_train_sha256": base_manifest["prepared_hashes"]["train"],
            "reference_validation_sha256": base_manifest["prepared_hashes"]["validation"],
            "prior_test_sha256": [
                base_manifest["prepared_hashes"]["test"],
                smoke_manifest["prepared_hashes"]["test"],
            ],
            "test_seen_product_rows": sum(row["product_id"] in train_products for row in test),
        }
        write_prepared(output / str(size), rows, manifest)
        print(json.dumps({"size": size, "splits": splits}), flush=True)


def measure(prepared, output, config):
    """Fit and tune using only two splits, and save per-query validation scores."""
    started = perf_counter()
    if output.exists():
        raise FileExistsError(output)
    manifest = read_json(prepared / "manifest.json")
    if config["seed"] != manifest["seed"] or config["semantic_path"] is not None:
        raise ValueError("the learning curve uses the reference model seed and lexical features")
    rows = {name: read_prepared_split(prepared, manifest, name) for name in ("train", "validation")}
    if len(exclude_seen(rows["train"], query_keys(rows["validation"]))) != len(rows["train"]):
        raise ValueError("training overlaps validation")
    pairs = {name: [row_pair(row) for row in items] for name, items in rows.items()}
    features = Features(max_features=config["max_features"], text_mode=config["text_mode"])
    print("Fitting a fresh TF-IDF vocabulary on this training subset", flush=True)
    features.fit(pairs["train"])
    print("Building training and validation match features", flush=True)
    x = {name: features.transform_batches(items) for name, items in pairs.items()}
    print("Fitting and selecting rankers on validation", flush=True)
    systems, settings = fit_core_models(rows, x, config)
    scores = {
        name: evaluate(rows["validation"], predict(model, x["validation"], booster))[0]
        for name, (model, booster) in systems.items()
    }
    write_json(
        output,
        {
            "queries": manifest["splits"]["train"]["queries"],
            "training_rows": len(rows["train"]),
            "validation_queries": manifest["splits"]["validation"]["queries"],
            "train_sha256": manifest["prepared_hashes"]["train"],
            "validation_sha256": manifest["prepared_hashes"]["validation"],
            "elapsed_seconds": perf_counter() - started,
            "config": config,
            "settings": settings,
            "validation": scores,
        },
    )
    print(json.dumps({name: score["macro"] for name, score in scores.items()}), flush=True)


def select_size(measurements, output):
    """Freeze the size with the best LambdaMART validation result before test.

    Require the same validation bytes and model settings at every size. An
    exact tie favors fewer queries so it takes less computation to reproduce.
    """
    records = [read_json(path) for path in measurements]
    sizes = {record["queries"] for record in records}
    first = records[0]
    if (
        len(sizes) < 2
        or len(sizes) != len(records)
        or sizes - set(TRAIN_SIZES)
        or any(
            record["validation_sha256"] != first["validation_sha256"]
            or record["config"] != first["config"]
            for record in records
        )
    ):
        raise ValueError(
            "measurements must have distinct sizes and a common validation split and config"
        )
    ranked = sorted(
        records,
        key=lambda r: (-r["validation"]["lambdamart"]["macro"]["ndcg@10"], r["queries"]),
    )
    best = ranked[0]
    decision = {
        "criterion": "highest LambdaMART validation NDCG@10; ties favor smaller training sets",
        "measured_sizes": sorted(sizes),
        "selected_train_queries": best["queries"],
        "selected_train_sha256": best["train_sha256"],
        "validation_sha256": best["validation_sha256"],
        "selected_validation_ndcg@10": best["validation"]["lambdamart"]["macro"]["ndcg@10"],
        "measurement_sha256": {path.name: file_hash(path) for path in measurements},
    }
    write_json(output, decision)
    print(json.dumps(decision), flush=True)


def compare_reference(prepared, reference_run, final_run, output):
    """Score the frozen 1,500-query ranker on the same fresh test pairs.

    The original report used a different set of queries. Rescoring the original
    bundle makes a paired comparison possible. Call only after the final run.
    """
    manifest = read_json(prepared / "manifest.json")
    previous = read_json(reference_run / "data-manifest.json")
    final = read_json(final_run / "data-manifest.json")
    if (
        final != manifest
        or previous["source_files"] != manifest["source_files"]
        or previous["prepared_hashes"]["train"] != manifest["reference_train_sha256"]
        or previous["prepared_hashes"]["validation"] != manifest["reference_validation_sha256"]
        or previous["prepared_hashes"]["test"] not in manifest["prior_test_sha256"]
    ):
        raise ValueError("reference and final run do not match the study manifest")
    target = read_json(final_run / "results.json")["test"]["lambdamart"]
    scorer = BundleScorer(reference_run / "bundle")
    if scorer.model["kind"] != "lambdamart" or scorer.features.text_mode != "rich":
        raise ValueError("reference bundle must be the original rich-text LambdaMART")
    rows = read_prepared_split(prepared, manifest, "test")
    x = scorer.features.transform_batches([row_pair(row) for row in rows])
    baseline, _ = evaluate(rows, predict(scorer.model, x, scorer.booster))
    queries = sorted(target["per_query"])
    if set(queries) != set(baseline["per_query"]):
        raise ValueError("final results and reference contain different test queries")
    # Compare both models on a query before resampling it. This accounts for
    # the fact that a difficult query can lower the scores of both models.
    differences = {
        metric: paired_bootstrap(
            [target["per_query"][q][metric] for q in queries],
            [baseline["per_query"][q][metric] for q in queries],
            seed=manifest["seed"],
        )
        for metric in ("ndcg@10", "first_bad")
    }
    result = {
        "reference_bundle_version": scorer.version,
        "test_sha256": manifest["prepared_hashes"]["test"],
        "test_queries": len(queries),
        "reference": baseline,
        "selected_train_queries": manifest["splits"]["train"]["queries"],
        "selected_macro": target["macro"],
        "selected_minus_reference": differences,
    }
    write_json(output, result)
    print(json.dumps(differences), flush=True)


def main():
    """Run a local preparation or validation job using explicit paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--raw", type=Path, default=Path("data/raw"))
    prep.add_argument("--reference", type=Path, default=Path("data/prepared-esci-cpu"))
    prep.add_argument("--smoke", type=Path, default=Path("data/prepared-esci-smoke"))
    prep.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("measure")
    run.add_argument("--prepared", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--config", type=Path, default=Path("configs/esci-cpu.json"))
    selection = commands.add_parser("select")
    selection.add_argument("--measurements", nargs="+", type=Path, required=True)
    selection.add_argument("--output", type=Path, required=True)
    comparison = commands.add_parser("compare-reference")
    comparison.add_argument("--prepared", type=Path, required=True)
    comparison.add_argument("--reference-run", type=Path, default=Path("artifacts/esci-cpu"))
    comparison.add_argument("--final-run", type=Path, required=True)
    comparison.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_study(args.raw, args.reference, args.smoke, args.output)
    elif args.command == "measure":
        measure(args.prepared, args.output, load_config(args.config))
    elif args.command == "select":
        select_size(args.measurements, args.output)
    else:
        compare_reference(args.prepared, args.reference_run, args.final_run, args.output)


if __name__ == "__main__":
    main()
