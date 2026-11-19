"""Load the read-only demo package and score its finite, bounded test cases."""

import hashlib
import json

from metrics import query_metrics

ARMS = {"Lexical LambdaMART": "lexical", "LambdaMART + MiniLM": "hybrid"}
LABELS = {"E": "Exact", "S": "Substitute", "C": "Complement", "I": "Irrelevant"}


def read_demo_data(root):
    """Read the bundled study summary and candidate features."""
    return json.loads((root / "demo_data.json").read_text(encoding="utf-8"))


def load_demo(root, *, data=None):
    """Load fixed local model filenames, verifying the exported tree bytes."""
    # The page can render its study summary before these scientific imports.
    import lightgbm as lgb
    import numpy as np

    if data is None:
        data = read_demo_data(root)
    cases = data["cases"]
    if not 1 <= len(cases) <= 8 or len({case["query"] for case in cases}) != len(cases):
        raise ValueError("invalid demo cases")
    models = {}
    for label, arm in ARMS.items():
        path = root / f"{arm}.txt"
        config = data["models"][arm]
        if (
            path.stat().st_size > 1_000_000
            or hashlib.sha256(path.read_bytes()).hexdigest() != config["sha256"]
        ):
            raise ValueError("changed demo model")
        booster = lgb.Booster(model_file=str(path))
        if config["columns"] != list(range(booster.num_feature())):
            raise ValueError("unexpected model feature order")
        models[label] = (booster, config["columns"])
    for case in cases:
        rows = case["candidates"]
        if not 1 <= len(rows) <= 100 or len({r["id"] for r in rows}) != len(rows):
            raise ValueError("invalid candidate group")
        matrix = np.asarray([r["features"] for r in rows], dtype=float)
        if matrix.shape != (len(rows), 10) or not np.isfinite(matrix).all():
            raise ValueError("invalid demo feature matrix")
    return cases, models, data["study"]


def rank_case(case, model):
    """Score one fixed case; use product ID to break ties like offline evaluation."""
    import numpy as np

    tree, columns = model
    rows = case["candidates"]
    matrix = np.asarray([r["features"] for r in rows], dtype=float)
    scores = tree.predict(matrix[:, columns], num_threads=1)
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite model prediction")
    order = sorted(range(len(rows)), key=lambda i: (-scores[i], rows[i]["id"]))
    results = [
        {
            "Rank": rank,
            "Product": rows[i]["title"],
            "ESCI judgment": LABELS[rows[i]["label"]],
            "Product ID": rows[i]["id"],
        }
        for rank, i in enumerate(order, 1)
    ]
    return results, query_metrics([rows[i]["label"] for i in order])
