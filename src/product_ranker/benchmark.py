"""Measure the local ranking path with product text from a prepared test split."""

import os
import platform
from math import ceil
from statistics import median
from time import perf_counter

from .artifacts import BundleScorer, read_json
from .contracts import rank
from .experiment import read_prepared_split
from .features import product_text, row_pair
from .models import predict


def _time(operation):
    """Return elapsed milliseconds and the operation's result."""
    started = perf_counter()
    result = operation()
    return (perf_counter() - started) * 1000, result


def _distribution(samples):
    """Keep samples and use the nearest-rank convention for p95."""
    ordered = sorted(samples)
    return {
        "samples_ms": samples,
        "p50_ms": median(samples),
        "p95_ms": ordered[ceil(0.95 * len(ordered)) - 1],
    }


def _resources():
    """Read process/host memory if psutil is installed, and label unavailable values."""
    try:
        import psutil

        usage = psutil.Process().memory_info()
        return {
            "rss_bytes": usage.rss,
            "process_lifetime_peak_working_set_bytes": getattr(usage, "peak_wset", None),
            "system_ram_bytes": psutil.virtual_memory().total,
        }
    except (ImportError, OSError):
        return {"rss_bytes": None, "system_ram_bytes": None}


def benchmark(prepared, bundle, *, semantic_path=None, repeats=30):
    """Time loading, feature creation, scoring and the public ranking call.

    Candidate sets can combine distinct test products from multiple queries to
    reach K=100. This measures local compute on real product text. The labels
    in these mixed sets are unused, so timing says nothing about their quality.
    """
    if not 20 <= repeats <= 200:
        raise ValueError("benchmark repeats must be between 20 and 200")
    # Benchmark uses held-out products only. Loading the large training split
    # would inflate memory use without affecting a single timed request.
    manifest = read_json(prepared / "manifest.json")
    rows = read_prepared_split(prepared, manifest, "test")
    first_query, _ = row_pair(rows[0])
    products = {}
    for row in rows:
        _, candidate = row_pair(row)
        products.setdefault(candidate.id, candidate)
        if len(products) == 100:
            break
    del rows
    candidates = list(products.values())
    memory_before = _resources()
    # This times the first load in this invocation. OS disk caches are uncontrolled.
    load_ms, scorer = _time(lambda: BundleScorer(bundle, semantic_path=semantic_path))
    encoder = scorer.features.encoder
    revision = manifest["prepared_hashes"]["test"]
    workloads = {}
    for k in (10, 25, 50, 100):
        if len(candidates) < k:
            workloads[str(k)] = {"status": "insufficient distinct held-out products"}
            continue
        group = candidates[:k]
        pairs = [(first_query, candidate) for candidate in group]

        def request(group=group):
            """Run the normal ranking entry point and require actual scores."""
            result = rank(first_query, group, "benchmark", revision, scorer)
            if result.status != "ok":
                raise ValueError("benchmark scorer returned fallback")
            return result

        request()
        matrix = scorer.features.transform(pairs)

        def scoring(matrix=matrix):
            """Score already converted features to isolate model cost."""
            return predict(scorer.model, matrix, scorer.booster)

        warm_times = [_time(request)[0] for _ in range(repeats)]
        feature_times = [
            _time(lambda pairs=pairs: scorer.features.transform(pairs))[0] for _ in range(repeats)
        ]
        workload = {
            "status": "measured",
            "warm_rank": _distribution(warm_times),
            "warm_features": _distribution(feature_times),
            "scoring_only": _distribution([_time(scoring)[0] for _ in range(repeats)]),
        }
        if encoder is not None:
            product_strings = [
                scorer.features.semantic_product_text(title, body)
                for title, body in (product_text(c, scorer.features.text_mode) for c in group)
            ]
            uncached, query_encoded, product_lookup = [], [], []
            for _ in range(repeats):
                # Clear only model embedding memory. The model and local process stay warm.
                encoder.cache.clear()
                uncached.append(_time(request)[0])
                product_lookup.append(_time(lambda texts=product_strings: encoder.encode(texts))[0])
                encoder.cache.pop(first_query, None)
                query_encoded.append(_time(lambda: encoder.encode([first_query]))[0])
            workload.update(
                uncached_embeddings_rank=_distribution(uncached),
                uncached_query_encoding=_distribution(query_encoded),
                cached_product_embedding_lookup=_distribution(product_lookup),
            )
        workloads[str(k)] = workload

    fallback_ms, fallback = _time(
        lambda: rank(first_query, candidates, "benchmark-fallback", revision)
    )
    return {
        "scope": "Single local process with mixed held-out products. OS cache uncontrolled.",
        "model_version": scorer.version,
        "input_test_sha256": revision,
        "cpu": platform.processor() or None,
        "logical_cpus": os.cpu_count(),
        "platform": platform.platform(),
        "lightgbm_prediction_threads": 2 if scorer.booster is not None else None,
        "bundle_bytes": sum(path.stat().st_size for path in bundle.iterdir() if path.is_file()),
        "encoder_configured": encoder is not None,
        "first_bundle_load_ms": load_ms,
        "samples_per_distribution": repeats,
        "memory_before_load": memory_before,
        "memory_after_benchmark": _resources(),
        "workloads": workloads,
        "single_missing_scorer_fallback": {"status": fallback.status, "ms": fallback_ms},
    }
