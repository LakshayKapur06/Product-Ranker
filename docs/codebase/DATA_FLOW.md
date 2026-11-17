# Inputs, transformations and outputs

## Ranking request

1. `cli.main` reads at most 1 MiB with strict JSON: duplicate keys and NaN/Infinity are rejected.
2. `Candidate.from_dict` accepts only id/title/body/brand. `contracts.rank` validates query,
   request and revision identity, unique IDs and the 100-candidate ceiling.
3. A supplied local model directory is checked by `BundleScorer`; only fixed native/JSON
   filenames are accepted. Features are reconstructed with the saved vocabulary and IDF.
4. `score` transforms the query-product pairs and calls `models.predict`. Stable ties keep
   input order. Failure yields original IDs with null scores and explicit fallback status.
5. `integration.apply_result` rejects stale/cancelled/wrong-ID results and reconstructs an
   order from the original host objects. It does not copy model claims into price/stock fields.

## Data preparation

The loader reads US/small-version examples, checks source labels/identities, excludes
training overlaps against all official test query texts/IDs and samples whole query
groups. Product text is scanned in 4096-row batches for needed composite keys. The
pure `prepare_rows` function validates joins, counts duplicates/exclusions and creates
disjoint training/validation/test rows. Split JSONL and source/prepared hashes are
written to a new operator-selected local directory.

The Parquet path ran on both official files. Product scans remain linear in source
file size, even when training uses a query sample. Training on the full benchmark
would require a separate capacity check.

## Experiment and artifact creation

Features fit training only. Logistic C and ranker leaf count/early stopping use validation.
Title-only and, when available, semantic ablations are compared on the same splits.
The serving candidate is selected by validation NDCG, before test scores are evaluated.
Reports save per-query predictions, a paired query-bootstrap comparison, binary
diagnostics, versions and a native/JSON bundle. This is not automatic deployment.

## Simulated feedback

`study.contexts` builds the top-three pool from frozen scores and train-normalized
features. Policies see only features; `play` reveals the selected label-derived reward
after selection. Prequential test copies may update. Separate frozen policies are
evaluated from an epsilon-greedy logging stream with known propensities. OPE logs
use hashed context IDs and contain no raw customer query. They remain simulated data.
