# Reading the smoke configuration

`smoke.json` is a small settings file. JSON does not allow comments, so the same
keys are explained beside the defaults in [experiment.py](../src/product_ranker/experiment.py)
and in this table. JSON `null` becomes Python `None` (no value). Quoted values are
text; unquoted `300` is a number. `load_config()` checks the settings before running.

| Key | Meaning of the supplied value |
|---|---|
| `seed: 42` | Repeat the same random choices when the other inputs stay the same. It is not an accuracy target. |
| `max_train_queries: 300` | Keep at most 300 whole queries in each train/validation split, with all their products. Validation may be smaller. |
| `max_test_queries: 100` | Keep at most 100 official test queries for this small run. |
| `validation_fraction: 0.2` | Reserve some training queries to choose model settings. Keep test separate for the final check. |
| `max_features: 20000` | Track at most this many words/phrases in TF-IDF. They are later summarized into 9 or 10 match-feature columns. |
| `n_estimators: 100` | Fit at most this many trees. Validation can stop the fitting earlier. |
| `threads: 2` | Use two CPU workers for LightGBM training. |
| `semantic_path: null` | Skip the optional meaning model. A path would need to name a trusted model folder already on this machine. |
| `text_mode: "rich"` | Use title/body/brand text. `title` instead uses title alone. |
| `bandit_seeds: [42,43,44]` | Repeat the simulated choices with different random draws. These are not new independent customers. |

These settings describe what to run; they are not results of an experiment.
Choose settings using validation, save them with the results, and avoid repeatedly
changing them after inspecting test scores.
