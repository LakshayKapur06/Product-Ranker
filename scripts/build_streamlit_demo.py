"""Export the measured rankers and four checked ESCI cases into a deploy folder."""

import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np

from product_ranker.artifacts import BundleScorer, read_json, write_json
from product_ranker.data import file_hash
from product_ranker.experiment import read_prepared_split
from product_ranker.features import row_pair
from product_ranker.models import predict

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "examples" / "streamlit-demo"
COHORT = ROOT / "data" / "prepared-esci-scaling" / "5000"
RUN = ROOT / "artifacts" / "esci-minilm"
WEIGHTS = ROOT / "data" / "models" / "all-MiniLM-L6-v2"
QUERIES = (
    "small utility trailer for car",
    "slip on sandels for men",
    "noodle and boo hair spray",
    "t56 transmission",
)
ARMS = {
    "lexical": ("lexical-ranker-bundle", "lexical_lambdamart", "Lexical LambdaMART"),
    "hybrid": ("semantic-ranker-bundle", "lambdamart", "LambdaMART + MiniLM"),
}


def build(output: Path) -> None:
    """Verify that the exported features and tree scores reproduce saved evidence."""
    if output.exists():
        raise FileExistsError(output)
    manifest = read_json(COHORT / "manifest.json")
    if manifest != read_json(RUN / "data-manifest.json"):
        raise ValueError("model and test cohort differ")
    rows = read_prepared_split(COHORT, manifest, "test")
    scorers = {
        arm: BundleScorer(RUN / bundle, semantic_path=str(WEIGHTS) if arm == "hybrid" else None)
        for arm, (bundle, _, _) in ARMS.items()
    }
    groups = {row["group"] for row in rows if row["query"] in QUERIES}
    recorded = {
        arm: {
            (row["group"], row["product_id"]): row["score"]
            for row in read_json(RUN / f"predictions-{name}.json")
            if row["group"] in groups
        }
        for arm, (_, name, _) in ARMS.items()
    }
    cases = []
    for query in QUERIES:
        items = [row for row in rows if row["query"] == query]
        if not items or len({row["group"] for row in items}) != 1 or len(items) > 100:
            raise ValueError(f"query must resolve to one bounded example: {query}")
        pairs = [row_pair(row) for row in items]
        features = scorers["hybrid"].features.transform(pairs)
        lexical = scorers["lexical"].features.transform(pairs)
        np.testing.assert_array_equal(features[:, :9], lexical)
        for arm, scorer in scorers.items():
            actual = predict(scorer.model, features, scorer.booster)
            expected = [recorded[arm][(row["group"], row["product_id"])] for row in items]
            np.testing.assert_allclose(actual, expected, atol=1e-12)
        cases.append(
            {
                "query": query,
                "candidates": [
                    {
                        "id": p.id,
                        "title": p.title,
                        "label": row["esci_label"],
                        "features": vector.tolist(),
                    }
                    for (_, p), row, vector in zip(pairs, items, features, strict=True)
                ],
            }
        )

    report = read_json(RUN / "results.json")
    output.mkdir(parents=True)
    for name in ("streamlit_app.py", "demo.css", "ranking_core.py", "requirements.txt", "packages.txt"):
        copyfile(SOURCE / name, output / name)
    (output / ".streamlit").mkdir()
    copyfile(ROOT / ".streamlit" / "config.toml", output / ".streamlit" / "config.toml")
    copyfile(SOURCE / "DEPLOY_README.md", output / "README.md")
    copyfile(ROOT / "src" / "product_ranker" / "metrics.py", output / "metrics.py")
    source_license = ROOT / "esci-data-main"
    if not (source_license / "NOTICE").is_file():
        # The published repository carries these two files at its root.
        source_license = ROOT
    for name in ("LICENSE", "NOTICE"):
        copyfile(source_license / name, output / name)
    models, scores = {}, {}
    for arm, (bundle, name, label) in ARMS.items():
        tree_path = RUN / bundle / "ranker.txt"
        copyfile(tree_path, output / f"{arm}.txt")
        models[arm] = {"sha256": file_hash(tree_path), "columns": scorers[arm].model["columns"]}
        macro = report["test"][name]["macro"]
        scores[label] = {"ndcg": macro["ndcg@10"], "first_bad": macro["first_bad"]}
    write_json(
        output / "demo_data.json",
        {
            "cases": cases,
            "models": models,
            "study": {"queries": manifest["splits"]["test"]["queries"], "scores": scores},
        },
    )
    print(
        f"Exported {len(cases)} cases and {sum(len(c['candidates']) for c in cases)} judged pairs with native score parity."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
