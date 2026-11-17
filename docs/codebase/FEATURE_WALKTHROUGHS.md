# Source walkthroughs

## A safe fallback without an ML installation

Trigger: `python -m product_ranker rank --input REQUEST.json` without `--model`.
`__main__` calls `cli.main`, which reads/validates the request and calls `rank`.
With nonempty candidates and no scorer, the result is `fallback`, reason
`scoring_unavailable`, original IDs and null scores. Empty candidates produce empty
success. Malformed input is rejected before model loading. Covered by
`TestContract` and `TestIO`; no source path returns invented relevance scores.

## Reject an obsolete ranking response

Trigger: a host receives a result after the catalogue revision changes or cancellation.
`integration.apply_result` compares request and catalogue revision and checks cancellation.
It retains the host's original order on mismatch. On a valid permutation, it returns
the same original dict objects in the new order. Covered by `TestContract`; no live
merchant integration is implied.

## Train and compare on local ESCI

Trigger: `prepare`, then `run`. Trace `experiment.prepare -> data.load_esci -> prepare_rows`,
then `experiment.run -> Features.fit/transform -> train_logistic/train_ranker -> evaluate`.
Each ranker receives contiguous query-group sizes and explicit direct ESCI gains.
Only validation selects settings. The runner records the held-out comparison and
optionally invokes `run_bandit_study`. The local ESCI smoke exercised that full flow.

## Measure the effect of training size

`scripts/esci_learning_curve.py prepare` uses the original training and validation
splits and the official ESCI files. It adds complete query groups to create nested
training sets. It reserves a new official test panel after removing IDs and normalized
query texts used by the smoke and reference runs. Manifests identify every split.

`measure` calls `read_prepared_split` for training and validation, builds features in
batches, and uses the same `fit_core_models` routine as the main experiment. Each size
starts with a fresh training-only TF-IDF fit. `select` records the size with the highest
LambdaMART validation NDCG@10 and the fingerprints of the measurements used. The
ordinary `run` command reads all three splits when it evaluates the selected study.

## Estimate a frozen policy from a supplied log

Trigger: `ope --input LOG.json`. `LoggedDecision` records selected action/reward,
logging/target distributions and reward predictions. `estimate_policy` checks support,
probabilities and event identity before calculating IPS, SNIPS, DR and ESS. Zero total
importance weight produces undefined SNIPS (`null`), not a false zero value. Tested
against a tiny known synthetic oracle by `TestOPE`; policy value is not real-world lift.
