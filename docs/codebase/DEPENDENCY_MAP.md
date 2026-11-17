# Dependency direction

```text
cli -> contracts, artifacts
cli -> experiment (prepare/run/example only), bandits (ope only)
contracts -> standard library only
integration -> contracts
metrics -> standard library only
data -> metrics; pandas/pyarrow only for local Parquet loading
features -> contracts; sklearn on construction, numpy on transform
features.LocalEncoder -> sentence-transformers only when a local path is supplied
models -> metrics; sklearn/lightgbm/numpy in fitting/prediction functions
artifacts -> data.file_hash; features/models/lightgbm on bundle loading/scoring
experiment -> data, features, models, metrics, artifacts; study after model evaluation
study -> bandits, artifacts, metrics; numpy inside numerical operations
bandits -> standard library estimators; numpy only for LinearBandit
```

This map was traced from static imports and direct calls. There is no framework
route registration or application plugin mechanism. The operator-provisioned
Sentence Transformers model has its own internal library/module loading, so the
encoder directory must remain trusted even with `trust_remote_code=False`.

`pyproject.toml` declares NumPy, pandas, PyArrow, scikit-learn and LightGBM as core
installation dependencies. Sentence Transformers is an optional extra. The lazy
source path lets validation/fallback run through `PYTHONPATH` while installation is
blocked; it is not evidence that the full installed distribution is dependency-free.

The CPU experiment exercised the core scientific dependencies. Each run records the
observed versions in `results.json`, and the [validation report](../../reports/VALIDATION.md)
records the local environment. The declared dependency ranges describe supported
installation requirements.
