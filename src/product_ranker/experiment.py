"""Connect data preparation, model comparison, evaluation and simulated learning.

The terminal commands in cli.py call prepare() or run(). prepare saves the
checked data splits. run trains models, chooses settings on validation, checks
the fixed choices on test, and saves results. It does not download or deploy.

Names used below: rows = labelled example dictionaries; pairs = (query,product)
inputs; x = tables of numeric features; model/m = saved settings/numbers;
booster/b = the optional LightGBM tree object. A split is train, validation or test.
Keep these separate: training teaches, validation chooses, test reports.
"""

import importlib.metadata
import json
import platform
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from time import perf_counter

from .artifacts import read_json, save_bundle, write_json
from .data import file_hash
from .diagnostics import ranking_diagnostics
from .features import Features, row_pair
from .metrics import paired_bootstrap, query_metrics
from .models import predict, train_logistic, train_ranker

# These defaults define a small experiment; they are not measured results.
# Each key may be overridden by the same key in configs/smoke.json.
DEFAULT_CONFIG = {
    # Repeat the same random choices when other inputs stay the same.
    "seed": 42,
    # Cap whole queries separately in training/validation, not individual rows.
    "max_train_queries": 300,
    # Use at most this many official test queries in the small experiment.
    "max_test_queries": 100,
    # Reserve part of training query text to choose settings; test stays separate.
    "validation_fraction": 0.2,
    # Maximum tracked TF-IDF words/phrases, NOT the final match-feature count.
    "max_features": 20000,
    # Maximum number of boosted trees; validation may stop fitting earlier.
    "n_estimators": 100,
    # Limit LightGBM training CPU workers.
    "threads": 2,
    # None turns off the optional meaning model; otherwise use a trusted local folder.
    "semantic_path": None,
    # The encoder can use titles alone while lexical features stay full text.
    "semantic_text_mode": "rich",
    # rich includes title/body/brand; title uses title alone.
    "text_mode": "rich",
    # Repeat the simulation under three random sequences, not three sets of new users.
    "bandit_seeds": [42, 43, 44],
}


def load_config(path: Path) -> dict:
    """Read experiment settings, filling in defaults for missing settings.

    path is a small local JSON file. Return a complete settings dictionary after
    checking names, types and ranges. Unknown keys cause an error so a spelling
    mistake cannot silently choose an unintended experiment. No training happens.
    """

    user = read_json(path, limit=16384)
    if not isinstance(user, dict) or set(user) - set(DEFAULT_CONFIG):
        raise ValueError("unknown configuration keys")
    # ** unpacks dictionary entries into a NEW dictionary. Later entries win,
    # so user values replace defaults without changing DEFAULT_CONFIG itself.
    c = {**DEFAULT_CONFIG, **user}
    for name, upper in (
        ("max_train_queries", 100000),
        ("max_test_queries", 100000),
        ("max_features", 100000),
        ("n_estimators", 1000),
        ("threads", 8),
    ):
        lower = 2 if name in {"max_train_queries", "max_test_queries"} else 1
        # Require actual integers. In Python True behaves like integer 1 in some
        # checks, but it should not be accepted as a worker/query budget.
        if type(c[name]) is not int or not lower <= c[name] <= upper:
            raise ValueError(f"invalid configuration: {name}")
    if type(c["seed"]) is not int or not 0 <= c["seed"] < 2**32:
        raise ValueError("invalid seed")
    if type(c["validation_fraction"]) not in (int, float) or not 0 < c["validation_fraction"] < 0.5:
        raise ValueError("invalid validation_fraction")
    if (
        c["text_mode"] not in {"title", "rich"}
        or (c["semantic_path"] is not None and not isinstance(c["semantic_path"], str))
        or c["semantic_text_mode"] not in {"title", "rich"}
    ):
        raise ValueError("invalid feature configuration")
    if (
        not isinstance(c["bandit_seeds"], list)
        or not 1 <= len(c["bandit_seeds"]) <= 10
        or any(type(s) is not int or not 0 <= s < 2**32 for s in c["bandit_seeds"])
        or len(set(c["bandit_seeds"])) != len(c["bandit_seeds"])
    ):
        raise ValueError("invalid bandit seeds")
    return c


def evaluate(rows, scores):
    """Score the product ORDER for each query, then average over queries.

    rows supplies query/product/label dictionaries; scores supplies matching model
    numbers in the same order. Group by query, sort products, and call
    query_metrics.
    Return (summary, predictions). summary has per-query and average metrics;
    predictions has product IDs, labels, scores and positions for later inspection.
    Each query counts once in the average, even if some have more products.
    """

    grouped = defaultdict(list)
    # Step 1: zip pairs each row with its score. strict=True catches unequal
    # lengths instead of silently ignoring extra rows/scores.
    for row, score in zip(rows, scores, strict=True):
        grouped[row["group"]].append((row, float(score)))
    per_query, predictions = {}, []
    for key, items in sorted(grouped.items()):
        # Step 2: each pair is (row,score). Sort by negative score (largest first),
        # then product ID for ties. File row order is not known to be retrieval order.
        items.sort(key=lambda pair: (-pair[1], str(pair[0]["product_id"])))
        per_query[key] = query_metrics([row["esci_label"] for row, _ in items])
        for position, (row, score) in enumerate(items, 1):
            predictions.append(
                {
                    "group": key,
                    "product_id": str(row["product_id"]),
                    "label": row["esci_label"],
                    "score": score,
                    "position": position,
                }
            )
    if not per_query:
        raise ValueError("no evaluation queries")
    # Step 3: a dictionary comprehension builds one average per metric.
    # fmean is the ordinary mean. Averaging 0/1 flags gives their fraction of queries.
    average = {
        metric: fmean(v[metric] for v in per_query.values())
        for metric in next(iter(per_query.values()))
    }
    return {"macro": average, "per_query": per_query}, predictions


def read_prepared(directory: Path):
    """Read previously prepared splits and check that they have not changed.

    directory contains a manifest and train/validation/test JSONL files. JSONL means
    one JSON object per line. Compare file fingerprints, then read rows and reject
    empty lists or repeated query text across splits. Return (rows, manifest).
    This reads local files only; missing/bad/changed data raises an error.
    """

    manifest = read_json(directory / "manifest.json")
    rows = {
        name: read_prepared_split(directory, manifest, name)
        for name in ("train", "validation", "test")
    }
    # Make a set of comparison query texts for each split. The & checks below
    # find texts shared by two sets: they must not cross train/validation/test roles.
    texts = {s: {r["normalized_query"] for r in rs} for s, rs in rows.items()}
    if (
        texts["train"] & texts["test"]
        or texts["train"] & texts["validation"]
        or texts["validation"] & texts["test"]
    ):
        raise ValueError("prepared splits overlap by query text")
    return rows, manifest


def read_prepared_split(directory: Path, manifest: dict, name: str) -> list[dict]:
    """Read one named split after checking its bytes against the manifest.

    Validation-only experiments can use this helper to avoid opening the test file.
    """
    if name not in {"train", "validation", "test"}:
        raise ValueError("unknown split")
    path = directory / f"{name}.jsonl"
    if file_hash(path) != manifest["prepared_hashes"][name]:
        raise ValueError("prepared split digest mismatch")
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if not rows:
        raise ValueError("empty prepared split")
    return rows


def prepare(data_dir: Path, output: Path, config: dict):
    """Read the official local data and save checked train/validation/test files.

    data_dir contains the source files. output must be a new folder. config is a
    dictionary already checked by load_config. Send split settings to load_esci,
    save rows one per line, then save their fingerprints in the manifest.
    Return row/query counts for display. A failed write can leave a partial folder.
    """

    from .data import load_esci

    rows, manifest = load_esci(
        data_dir,
        **{
            k: config[k]
            for k in ("seed", "validation_fraction", "max_train_queries", "max_test_queries")
        },
    )
    write_prepared(output, rows, manifest)
    return manifest["splits"]


def write_prepared(output: Path, rows: dict, manifest: dict) -> None:
    """Save joined rows in a new folder and record their file fingerprints."""
    # Refuse an existing folder so an earlier experiment stays reproducible.
    output.mkdir(parents=True, exist_ok=False)
    manifest["prepared_hashes"] = {}
    for name, split in rows.items():
        path = output / f"{name}.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            for row in split:
                # Turn one row into JSON text and append a newline. Each line is a
                # separate
                # record. Unicode remains readable; NaN/infinity are refused.
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        manifest["prepared_hashes"][name] = file_hash(path)
    write_json(output / "manifest.json", manifest)


def fit_core_models(rows, x, config):
    """Fit the two supervised models and select settings using validation NDCG@10.

    `rows` contains labels and `x` holds the matching feature tables. Only the
    training and validation entries are read. Return fitted models and trial scores.
    """
    systems = {"tfidf": ({"kind": "tfidf"}, None)}
    validation = {}
    best_logistic = best_ranker = -1.0
    # The logistic model predicts E/S from the matching features for each product.
    for strength in (0.1, 1.0):
        model = train_logistic(x["train"], rows["train"], seed=config["seed"], c=strength)
        score = predict(model, x["validation"])
        quality = evaluate(rows["validation"], score)[0]["macro"]["ndcg@10"]
        validation[f"logistic_C={strength}"] = quality
        if quality > best_logistic:
            systems["logistic"] = (model, None)
            best_logistic = quality
    # LambdaMART uses all four grades and compares products within each query.
    for leaves in (7, 15):
        model, booster = train_ranker(
            x["train"],
            rows["train"],
            x["validation"],
            rows["validation"],
            seed=config["seed"],
            n_estimators=config["n_estimators"],
            threads=config["threads"],
            leaves=leaves,
        )
        quality = evaluate(rows["validation"], predict(model, x["validation"], booster))[0][
            "macro"
        ]["ndcg@10"]
        validation[f"lambdamart_leaves={leaves}"] = quality
        if quality > best_ranker:
            systems["lambdamart"] = (model, booster)
            best_ranker = quality
    return systems, validation


def run(prepared: Path, output: Path, config: dict, *, bandits: bool = True):
    """Run the small supervised-model comparison and optional bandit study.

    prepared is the checked split folder; output must be new; config contains
    validated settings. bandits=True also runs simulated feedback experiments.

    Follow the numbered comments: load data, learn feature rules, compare model
    settings on validation, freeze the choice, evaluate test, save the candidate
    model/results, and optionally run simulation. Return a small final summary.

    This trains local models and writes files. Errors are passed to the CLI and
    may leave incomplete output. A saved candidate is not a deployed model, and
    only a real successful run establishes measured results.
    """

    from sklearn.metrics import (
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    # Step 1: load the exact prepared splits and check matching settings.
    # The manifest records which seed was used when choosing those splits.
    rows, manifest = read_prepared(prepared)
    if config["seed"] != manifest["seed"]:
        raise ValueError("config seed differs from prepared split")
    if output.exists():
        raise ValueError("choose a new experiment output directory")
    # Step 2: create text-only model inputs separately from labels. The outer
    # dictionary has one entry per split; the inner list has one query/product pair
    # per row. s is a split name, rs is its list of rows.
    pairs = {s: [row_pair(r) for r in rs] for s, rs in rows.items()}
    features = Features(
        max_features=config["max_features"],
        text_mode=config["text_mode"],
        semantic_path=config["semantic_path"],
        semantic_text_mode=config.get("semantic_text_mode", "rich"),
    ).fit(pairs["train"])
    # Fit was called on training only. Now transform every split with those
    # SAME rules. x["train"] is one numeric table; x["test"] is another.
    x = {s: features.transform_batches(ps) for s, ps in pairs.items()}
    systems, validation = fit_core_models(rows, x, config)
    if features.encoder:
        systems = {"tfidf": systems["tfidf"], "semantic": ({"kind": "semantic"}, None), **systems}
    # Step 3: train another version using titles only. This is an ablation:
    # remove information and see whether it mattered. It needs its own word rules.
    title_features = Features(max_features=config["max_features"], text_mode="title").fit(
        pairs["train"]
    )
    title_x = {s: title_features.transform_batches(ps) for s, ps in pairs.items()}
    # Match the chosen tree size across feature comparisons. Each version can
    # still stop at its own best validation iteration.
    ablation_leaves = systems["lambdamart"][0]["leaves"]
    systems["title_lambdamart"] = train_ranker(
        title_x["train"],
        rows["train"],
        title_x["validation"],
        rows["validation"],
        seed=config["seed"],
        n_estimators=config["n_estimators"],
        threads=config["threads"],
        leaves=ablation_leaves,
    )
    if features.encoder:
        systems["lexical_lambdamart"] = train_ranker(
            x["train"],
            rows["train"],
            x["validation"],
            rows["validation"],
            seed=config["seed"],
            n_estimators=config["n_estimators"],
            threads=config["threads"],
            leaves=ablation_leaves,
            # When meaning features exist, these positions keep the first nine lexical
            # columns only. That separate model checks the effect of removing the
            # meaning column.
            columns=list(range(9)),
        )
    # Step 4: compare all final model choices on validation in their matching
    # feature tables. m means model settings and b means the optional tree object.
    val_quality = {
        name: evaluate(
            rows["validation"],
            predict(m, title_x["validation"] if name == "title_lambdamart" else x["validation"], b),
        )[0]["macro"]["ndcg@10"]
        for name, (m, b) in systems.items()
    }
    # max searches model names; key=val_quality.get tells it to compare their
    # validation scores. Freeze the winner BEFORE seeing test results.
    winner = max(val_quality, key=val_quality.get)
    # Save purely lexical models without loading an encoder at serving time.
    lexical_features = features
    if features.encoder:
        lexical_features = Features.from_dict(
            {**features.to_dict(), "encoder_generation": None, "names": features.names[:-1]}
        )
    # Keep the winning model paired with the word rules that trained it.
    features_for = {
        "title_lambdamart": title_features,
        "tfidf": lexical_features,
        "lexical_lambdamart": lexical_features,
    }
    chosen_features = features_for.get(winner, features)
    chosen_x = title_x if winner == "title_lambdamart" else x
    output.mkdir(parents=True)
    write_json(output / "config.json", config)
    write_json(output / "data-manifest.json", manifest)
    # Step 5: evaluate the already chosen systems on test and save their orders.
    # These outputs support later error analysis; do not retune models using them.
    summaries = {}
    baselines = [n for n in ("tfidf", "semantic", "logistic") if n in systems]
    baseline = max(baselines, key=val_quality.get)
    comparison_predictions = {}
    for name, (m, b) in systems.items():
        values = title_x["test"] if name == "title_lambdamart" else x["test"]
        result, predictions = evaluate(rows["test"], predict(m, values, b))
        summaries[name] = result
        if name in {winner, baseline}:
            comparison_predictions[name] = predictions
        write_json(output / f"predictions-{name}.json", predictions)

    # Choose the comparison baseline on validation too, then compare the two
    # systems on matching test queries. paired_bootstrap estimates uncertainty.
    def paired_difference(left, right, metric="ndcg@10"):
        """Compare the same test queries, in the same order, for two models."""
        left_queries = summaries[left]["per_query"]
        right_queries = summaries[right]["per_query"]
        keys = sorted(left_queries)
        return paired_bootstrap(
            [left_queries[k][metric] for k in keys],
            [right_queries[k][metric] for k in keys],
            seed=config["seed"],
        )

    comparison = paired_difference(winner, baseline)
    # Report the ranker's result even when a baseline wins validation. Otherwise
    # comparing the selected model to itself can hide the main research question.
    ablations = {
        "ranker_vs_strongest_baseline": paired_difference("lambdamart", baseline),
        "ranker_vs_logistic": paired_difference("lambdamart", "logistic"),
        "ranker_vs_title_only": paired_difference("lambdamart", "title_lambdamart"),
    }
    if "lexical_lambdamart" in systems:
        ablations["ranker_vs_lexical_only"] = paired_difference("lambdamart", "lexical_lambdamart")
    # Step 6: also check yes/no classification. Choose the score threshold on
    # validation F1, then report test precision/recall/F1 and confusion matrix.
    # This is a separate diagnostic, not proof of better product order.
    logistic = systems["logistic"][0]
    vp, tp = predict(logistic, x["validation"]), predict(logistic, x["test"])
    vy, ty = ([int(r["esci_label"] in {"E", "S"}) for r in rows[s]] for s in ("validation", "test"))
    threshold = max((0.3, 0.5, 0.7), key=lambda t: f1_score(vy, vp >= t, zero_division=0))
    binary = {
        "threshold": threshold,
        "average_precision": float(average_precision_score(ty, tp)),
        "f1": float(f1_score(ty, tp >= threshold, zero_division=0)),
        "precision": float(precision_score(ty, tp >= threshold, zero_division=0)),
        "recall": float(recall_score(ty, tp >= threshold, zero_division=0)),
        "confusion_matrix_0_1": confusion_matrix(ty, tp >= threshold, labels=[0, 1]).tolist(),
        "majority_positive": float(fmean(int(r["esci_label"] in {"E", "S"}) for r in rows["train"]))
        >= 0.5,
    }
    # Step 7: unpack the chosen (settings,trees) pair and save it locally.
    # No app is automatically switched to this model; promotion is a separate decision.
    m, booster = systems[winner]
    save_bundle(output / "bundle", chosen_features, m, booster)
    # Save the validation-selected baseline too. Timing it on the same requests
    # gives a fair resource comparison with the selected model.
    if winner != baseline:
        baseline_model, baseline_booster = systems[baseline]
        save_bundle(
            output / "baseline-bundle",
            features_for.get(baseline, features),
            baseline_model,
            baseline_booster,
        )
    if features.encoder:
        # Keep both ablation arms available for timing even if validation picks
        # another model. The lexical arm must load without paying for an encoder.
        save_bundle(
            output / "lexical-ranker-bundle", lexical_features, *systems["lexical_lambdamart"]
        )
        save_bundle(output / "semantic-ranker-bundle", features, *systems["lambdamart"])
    versions = {
        name: importlib.metadata.version(name)
        for name in ("numpy", "pandas", "pyarrow", "scikit-learn", "lightgbm")
    }
    report = {
        "status": "measured_offline_subset",
        "selected_on_validation": winner,
        "semantic_comparison": "executed"
        if features.encoder
        else "not run: no local encoder supplied",
        "validation_search": validation,
        "validation_ndcg": val_quality,
        "test": summaries,
        "strongest_validation_baseline": baseline,
        "paired_ndcg_difference": comparison,
        "paired_ranker_vs_logistic_first_bad": paired_difference(
            "lambdamart", "logistic", "first_bad"
        ),
        **(
            {
                "paired_semantic_vs_lexical_first_bad": paired_difference(
                    "lambdamart", "lexical_lambdamart", "first_bad"
                )
            }
            if features.encoder
            else {}
        ),
        "paired_ablation_differences": ablations,
        "ranking_diagnostics": ranking_diagnostics(
            rows["train"],
            rows["test"],
            summaries[winner]["per_query"],
            summaries[baseline]["per_query"],
            comparison_predictions[winner],
            comparison_predictions[baseline],
        ),
        "binary_diagnostic": binary,
        "promotion_status": "candidate only: no host deployment or default-model promotion performed",
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "versions": versions,
        },
        "feature_names": chosen_features.names,
    }
    # Step 8: fixed supervised scores help build the simulated choice pools.
    # The bandit study stays separate from the normal product-ordering request.
    scores = {s: predict(m, chosen_x[s], booster) for s in rows}
    if bandits:
        from .study import run_bandit_study

        report["bandit"] = run_bandit_study(rows, chosen_x, scores, output, config["bandit_seeds"])
    report["inference_scoring_ms"] = []
    # Step 9: time only repeated scoring of up to 100 already-converted rows.
    # This leaves out text encoding/loading, so it is NOT complete request latency
    # or enough evidence for a p95 performance claim.
    for _ in range(20):
        started = perf_counter()
        predict(m, chosen_x["test"][:100], booster)
        report["inference_scoring_ms"].append((perf_counter() - started) * 1000)
    report["timing_scope"] = (
        "20 warm scoring-only samples, <=100 rows; excludes feature encoding; no p95 claim"
    )
    # Step 10: save the final report after the other steps finish. A partial
    # folder without completed results must not be reported as a successful experiment.
    write_json(output / "results.json", report)
    return {
        "selected_on_validation": winner,
        "test_ndcg@10": report["test"][winner]["macro"]["ndcg@10"],
    }
