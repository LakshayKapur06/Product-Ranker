"""Train models and use them to give each query/product pair a score.

A "feature" is a number describing a match, such as title-word overlap.
x is a table: each row is one query/product pair, each column one feature.
rows contains the matching labels and query IDs in the SAME row order.

Logistic regression learns yes/no relevance. LambdaMART learns product order
within each query. experiment.py trains/selects them; artifacts.py reloads saved
models and calls predict(). Numerical packages are imported only when needed.
"""

from .metrics import GRADES


def groups(rows):
    """Count how many consecutive product rows belong to each query.

    For queries [a,a,b], return [2,1]. LightGBM needs these counts to know which
    products to compare with each other. Refuse [a,b,a]: a's rows must be together.
    This function checks the order; it does not sort the input itself.
    """

    # result will hold group sizes. previous remembers the last query we saw.
    # None means no query has been seen yet.
    result, previous = [], None
    # A set stores unique query names. It catches a query that returns later
    # after another query, which would break the grouping.
    seen = set()
    for row in rows:
        key = row["group"]
        if key != previous:
            if key in seen:
                raise ValueError("non-contiguous ranking groups")
            seen.add(key)
            result.append(0)
            previous = key
        # Index -1 means the last item in a list. Add one product to the group
        # we are currently counting; += updates the existing count.
        result[-1] += 1
    return result


def train_logistic(x, rows, *, seed=42, c=1.0):
    """Teach a yes/no relevance model using training examples.

    x: the number table. rows: labels in matching row order. E/S become 1; C/I 0.
    First put columns on comparable scales, then learn their weights. c controls
    how strongly very large weights are discouraged; larger c means less restraint.

    Return the learned numbers in a dictionary we can save. This does not save a
    file or use test examples. Both yes and no examples are required.
    """

    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    # fit learns each column's average and spread from training only. Later,
    # transform subtracts that average and divides by the spread. Otherwise a long
    # word count could dominate a small similarity value just because of its units.
    scaler = StandardScaler().fit(x)
    # For each row, ask whether its label is E or S. dtype=int turns True/False
    # into 1/0. y is the answer the model should learn for each training row.
    y = np.asarray([r["esci_label"] in {"E", "S"} for r in rows], dtype=int)
    if len(np.unique(y)) != 2:
        raise ValueError("training requires both binary relevance classes")
    classifier = LogisticRegression(C=c, max_iter=1000, random_state=seed).fit(
        scaler.transform(x), y
    )
    # Save plain lists/numbers rather than the whole Python object. mean and
    # scale are the column adjustments; coef is the learned weight of each column;
    # intercept is a starting score added for every example.
    return {
        "kind": "logistic",
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": classifier.coef_[0].tolist(),
        "intercept": float(classifier.intercept_[0]),
        "C": c,
    }


def train_ranker(
    x,
    rows,
    vx,
    validation,
    *,
    seed=42,
    n_estimators=100,
    threads=2,
    leaves=15,
    min_child=20,
    columns=None,
):
    """Teach a tree-based model to put better products earlier within each query.

    x/rows are training numbers/labels; vx/validation are separate checking data.
    columns optionally chooses which feature columns to use. n_estimators limits
    the number of trees; leaves/min_child limit their complexity; threads limits
    CPU workers. seed helps repeat the experiment.

    Return a settings dictionary and the fitted LightGBM object (the Booster).
    Stop adding trees when validation stops improving. Test data is never used
    to choose when to stop. No model file is written by this function.
    """

    import lightgbm as lgb

    # shape[1] is the number of columns. range creates their 0-based positions.
    # If no subset was requested, use them all. Remember the chosen positions for
    # prediction.
    columns = list(range(x.shape[1])) if columns is None else columns
    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        label_gain=[0, 0.01, 0.1, 1],
        n_estimators=n_estimators,
        num_leaves=leaves,
        min_child_samples=min_child,
        learning_rate=0.05,
        reg_lambda=1,
        n_jobs=threads,
        verbosity=-1,
        random_state=seed,
        deterministic=True,
        force_col_wise=True,
    )
    # x[:, columns] means "every row, only these columns". GRADES changes labels
    # into the integer values the model expects. group supplies the query sizes.
    # early_stopping(15) stops after 15 rounds without better validation quality.
    ranker.fit(
        x[:, columns],
        [GRADES[r["esci_label"]] for r in rows],
        group=groups(rows),
        eval_set=[(vx[:, columns], [GRADES[r["esci_label"]] for r in validation])],
        eval_group=[groups(validation)],
        eval_at=[10],
        callbacks=[lgb.early_stopping(15, verbose=False)],
    )
    return {
        "kind": "lambdamart",
        "columns": columns,
        "leaves": leaves,
        "best_iteration": ranker.best_iteration_,
    }, ranker.booster_


def predict(model, x, booster=None):
    """Give one score per input row using an already-trained/saved model.

    model says which scoring method and saved numbers to use. x must use the same
    feature columns as training. booster contains the trees for LambdaMART only.

    Similarity methods read cosine columns. Logistic regression uses saved column
    scales and learned weights. LambdaMART asks the saved trees for scores.
    Return a list-like NumPy array of ordinary numbers; no training happens here.
    Unknown models or invalid numerical output raise ValueError.
    """

    import numpy as np

    kind = model["kind"]
    if kind == "tfidf":
        # The colon means all rows. Column 0 is title similarity; column 1 is body
        # similarity. This simple baseline gives body similarity half as much weight.
        result = x[:, 0] + 0.5 * x[:, 1]
    elif kind == "semantic":
        # -1 selects the last column, which is semantic similarity when this method
        # is configured. Keep the model and its feature list together.
        result = x[:, -1]
    elif kind == "logistic":
        scale = np.asarray(model["scale"])
        if np.any(scale <= 0):
            raise ValueError("invalid feature scales")
        # First apply the saved column adjustments. @ then multiplies each feature
        # by its learned weight and adds the results. Add intercept to get a raw score
        # called a logit. NumPy applies the saved column values across all rows
        # automatically.
        logits = ((x - np.asarray(model["mean"])) / scale) @ np.asarray(model["coef"]) + model[
            "intercept"
        ]
        # The sigmoid formula squeezes the raw score between 0 and 1. clip limits
        # very large inputs so exp() does not overflow. A number near 1 is still a model
        # estimate, not proof that a product meets the request.
        result = 1 / (1 + np.exp(-np.clip(logits, -700, 700)))
    elif kind == "lambdamart" and booster is not None:
        result = booster.predict(x[:, model["columns"]], num_threads=2)
    else:
        raise ValueError("model is not ready")
    # isfinite checks for ordinary numbers instead of NaN/infinity; .all()
    # requires every score to pass. The calling ranking code can use original order
    # if this raises an error.
    if not np.isfinite(result).all():
        raise ValueError("nonfinite model output")
    return result
