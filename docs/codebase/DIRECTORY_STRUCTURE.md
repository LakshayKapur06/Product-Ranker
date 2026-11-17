# Directory and module guide

| Path | Responsibility |
|---|---|
| `src/product_ranker/__init__.py` | Exports Candidate, RankResult and rank; no model import side effect. |
| `__main__.py`, `cli.py` | Entry point for rank, prepare, run, example, benchmark and ope. |
| `contracts.py` | Immutable candidate DTOs, validation, stable ID permutation and fallback. |
| `integration.py` | Apply a valid result to host records after identity checks. |
| `data.py` | ESCI join integrity, query-aware sampling/splits, streaming product scan and hashes. |
| `features.py` | Train-fitted TF-IDF interactions, streamed word counts for larger fits and optional local frozen encoder. |
| `models.py` | Contiguous query groups, logistic regression, LambdaMART and prediction. |
| `artifacts.py` | Bounded strict JSON, native model bundles and digest checks. |
| `experiment.py` | Config validation, preparation, validation selection, held-out report and orchestration. |
| `bandits.py` | Shared-feature linear UCB and fixed-policy counterfactual estimators. |
| `study.py` | Label-derived chosen-feedback simulation and separate frozen-policy logs. |
| `scripts/esci_learning_curve.py` | Fixed-cohort preparation, validation-only learning curve, training-size selection and fresh-test comparison to the frozen reference. |
| `tests/` | Explicit synthetic mathematical, contract and integrity fixtures; conditional ML smoke tests. |
| `configs/smoke.json` | Small CPU-first experiment settings; not a completed experiment. |
| `examples/README.md` | Generic consumer commands and future VoiceCart adapter boundary. |
| `security/` | Focused coverage, scan triage and limits. |
| `interview-preparation/` | Shared evidence and two role-specific preparation tracks. |
| `reports/` | Actual validation outcomes and source snapshot; no invented performance. |

`.venv/` is local tooling. `.local/` contains recovered package-cache wheels and tool
outputs. Both are ignored. Raw `data/` and model/run `artifacts/` are ignored too;
they are not populated with synthetic benchmark results. Generated build metadata
is excluded from the authored source map.

There are no migrations, routes, browser assets or vendor SDKs to map in this version.
