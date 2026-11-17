"""Exercise the new evidence paths with clearly synthetic test-only data."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from test_data import fixture

from product_ranker import Candidate
from product_ranker.artifacts import save_bundle, write_json
from product_ranker.benchmark import benchmark
from product_ranker.cli import main
from product_ranker.data import TEXT_FIELDS, file_hash, load_esci, prepare_rows
from product_ranker.diagnostics import ranking_diagnostics
from product_ranker.experiment import evaluate
from product_ranker.features import Features, row_pair
from product_ranker.models import predict, train_logistic
from product_ranker.study import run_bandit_study

READY = all(importlib.util.find_spec(name) for name in ("numpy", "sklearn"))


def test_prepare_explains_git_lfs_pointer(capsys):
    """Tell the user exactly why a .parquet file has no data rows."""
    with TemporaryDirectory() as folder:
        path = Path(folder) / "shopping_queries_dataset_examples.parquet"
        path.write_bytes(
            b"version https://git-lfs.github.com/spec/v1\noid sha256:example\nsize 10000\n"
        )
        output = Path(folder) / "prepared"
        assert main(["prepare", "--data-dir", folder, "--output", str(output)]) == 2
        assert json.loads(capsys.readouterr().err)["error"] == "esci_lfs_pointer"
        assert not output.exists()


def test_parquet_prepare_keeps_matching_locale_and_nullable_text():
    """Read a tiny Parquet copy of the fixture and preserve the expected join."""
    pytest.importorskip("pandas")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    examples, products = fixture()
    # None writes a missing value to Parquet. The loader should keep the product
    # and turn that field into an empty string during preparation.
    products = [{**dict.fromkeys(TEXT_FIELDS), **product} for product in products]
    foreign = {**products[0], "product_locale": "jp", "product_title": "wrong locale"}
    # The foreign row has a wanted ID. It must be discarded by the locale check.
    with TemporaryDirectory() as folder:
        directory = Path(folder)
        pq.write_table(
            pa.Table.from_pylist([foreign, *products]),
            directory / "shopping_queries_dataset_products.parquet",
        )
        pq.write_table(
            pa.Table.from_pylist(examples),
            directory / "shopping_queries_dataset_examples.parquet",
        )
        actual, manifest = load_esci(directory)
    expected, _ = prepare_rows(examples, products)
    assert actual == expected
    assert manifest["counts"]["input_products"] == len(products)


def test_esci_adapter_replaces_controls_in_product_text():
    """Keep source judgments and IDs while making product text usable."""
    row = {
        "query": "winter coat",
        "product_id": "coat-1",
        "product_title": "Waterproof\x0ecoat",
        "product_description": "Wash cold\nHang dry",
        "product_bullet_point": "Wool\x02lining",
        "product_brand": "Test\x17Brand",
        "esci_label": "E",
    }
    query, product = row_pair(row)
    assert query == "winter coat"
    assert product == Candidate(
        "coat-1", "Waterproof coat", "Wool lining Wash cold\nHang dry", "Test Brand"
    )
    # Direct requests still reject the raw control characters at the boundary.
    with pytest.raises(ValueError, match="invalid control character"):
        Candidate("coat-1", row["product_title"])


def test_slices_compare_the_same_query():
    """Check that missing text and unseen products keep the full query together."""
    train = [{"product_locale": "us", "product_id": "a"}]
    held_out = [
        {
            "group": "query",
            "normalized_query": "jacket",
            "product_locale": "us",
            "product_id": product_id,
            "product_title": title,
            "product_description": "description",
            "esci_label": label,
        }
        for product_id, title, label in (("a", "jacket", "E"), ("b", "", "I"))
    ]
    good, good_order = evaluate(held_out, [2, 1])
    poor, poor_order = evaluate(held_out, [1, 2])
    details = ranking_diagnostics(
        train, held_out, good["per_query"], poor["per_query"], good_order, poor_order
    )
    assert details["slices"]["some_unseen_products"]["queries"] == 1
    assert details["slices"]["some_missing_text"]["mean_difference"] > 0
    assert details["examples"][0]["baseline_first"]["label"] == "I"


@pytest.mark.skipif(not READY, reason="NumPy and scikit-learn required")
def test_simulation_and_timing_use_a_saved_model():
    """Fit a toy logistic bundle, reload it, and exercise both evidence paths."""
    with TemporaryDirectory() as folder:
        _exercise_simulation_and_timing(Path(folder))


def _exercise_simulation_and_timing(tmp_path: Path):
    """Keep all temporary fixture results in a dedicated directory."""
    examples, products = fixture()
    rows, _ = prepare_rows(examples, products)
    pairs = {split: [row_pair(r) for r in records] for split, records in rows.items()}
    features = Features().fit(pairs["train"])
    matrices = {split: features.transform(ps) for split, ps in pairs.items()}
    model = train_logistic(matrices["train"], rows["train"])
    scores = {split: predict(model, x) for split, x in matrices.items()}
    sim = run_bandit_study(rows, matrices, scores, tmp_path, [42])
    assert sim["seeds"][0]["prequential"]["linucb"]["contexts"] == 2
    assert sim["seeds"][0]["frozen_ope"]["static"]["events"] == 2

    # Duplicate the fixture's text under fresh IDs only to test the timing route.
    # These are not measured real-data workloads or model quality evidence.
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    hashes = {}
    for split, items in rows.items():
        path = prepared / f"{split}.jsonl"
        if split == "test":
            items = [{**items[i % len(items)], "product_id": str(i)} for i in range(25)]
        path.write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")
        hashes[split] = file_hash(path)
    write_json(prepared / "manifest.json", {"prepared_hashes": hashes})
    bundle = tmp_path / "bundle"
    save_bundle(bundle, features, model)
    timing = benchmark(prepared, bundle, repeats=20)
    assert len(timing["workloads"]["10"]["warm_rank"]["samples_ms"]) == 20
    assert timing["workloads"]["25"]["status"] == "measured"
    assert timing["workloads"]["100"]["status"] == "insufficient distinct held-out products"
    assert timing["single_missing_scorer_fallback"]["status"] == "fallback"
