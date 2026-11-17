# Implementation validation - 14 November 2026

## Frozen MiniLM follow-up on 27 November 2026

- MiniLM safetensors matched the publisher's pinned SHA-256. The offline smoke loaded with PyTorch `2.15.0+cpu` and Sentence Transformers `5.7.0`, and produced finite normalized 384-dimensional embeddings.
- The comparison completed on the fixed 5,000 / 375 / 2,000 query splits. Each of six rankings contains the same 40,280 held-out pairs and labels. The two ablation bundles reproduced the same demo IDs, scores and order as their respective saved offline predictions.
- Both benchmark commands exited 0 with 20 samples for each request-size distribution. The hybrid benchmark separately recorded cached and empty-cache latencies. The report includes the paired results, measurements and reproduction commands. [MiniLM evidence](ESCI_MINILM.md)
- The suite passed 60 tests and nine subtests with zero skips. It checks the saved semantic text rule and compatibility with older artifacts. LightGBM retained its non-failing `eval_set` deprecation warning. `pip check` reported no broken requirements.

## Training-size follow-up on 27 November 2026

- The 1,500-query training file and 375-query validation file are byte-identical to the reference. The three training cohorts are strictly nested. All use the same validation and test hashes. Normalized query text and IDs in the 2,000-query holdout are disjoint from both earlier test samples.
- The large streamed TF-IDF fit matched the reference template's 20,000 vocabulary positions and IDF values exactly on its training data. Batched feature parity and streamed fitting are covered by the scientific test suite. Cached bootstrap terms reproduced all six archived off-policy estimates and intervals exactly.
- The validation-only jobs completed at all three planned sizes. The 1,500-query job reproduced the original validation scores. The selection manifest was saved before the final `run`. Final validation scores for the chosen 5,000-query cohort equal the measurements used to select it.
- The final run and reference comparison completed. All 160,120 saved model predictions were checked against the 40,280 held-out pairs. The demo's order and scores matched saved predictions. Both bundles completed 30 timing calls at each of four list sizes. All four notebook code cells executed with the project Python interpreter and produced three charts.
- `pytest tests -q -rs` passed 59 tests and nine subtests with zero skips. Ruff lint and format checks passed. `pip check` reported no broken requirements. LightGBM emitted the existing non-failing `eval_set` deprecation warning. [Follow-up evidence](ESCI_FOLLOWUP.md)

## Official dataset verified on 27 November 2026

- PyArrow opened both full Parquet files in `data/raw`. The source metadata reports 2,621,288 query-product rows and 1,814,924 product rows across the complete files.
- The CPU smoke preparation read 601,354 US small-version rows before sampling and wrote 300 training, 75 validation and 100 official test query groups. The manifest matches both published file sizes and SHA-256 fingerprints.
- `prepare` and `run` exited 0 with `configs/smoke.json`. The smoke saved the validation-selected LambdaMART bundle, all four systems' predictions and three seeds of simulated bandit traces and policy estimates. LightGBM emitted an `eval_set` deprecation warning. The smoke was a pipeline check, and the main configuration was fixed before inspecting its outcome.
- The first larger preparation pass spent over 12 minutes matching product IDs. It was stopped before producing output. Matching in Arrow before converting only retained records to Python reproduced all three smoke JSONL files and the manifest byte for byte. The revised loader prepared 1,500 training, 375 validation and 600 test query groups in about 30 seconds on this machine.
- The first larger training attempt rejected unsupported control characters in three product-bullet records. The ESCI adapter now replaces those characters with spaces in the bounded model-input copy. Raw data and direct candidate validation are preserved.
- After both changes, `pytest tests -q -rs` passed 58 tests and nine subtests with zero skips. The two added regression tests exercise a Parquet locale/null join and the ESCI text adapter. Ruff lint and format checks passed. The LightGBM warning remained.
- The revised `prepare`, `run`, `example`, `rank` and `benchmark` commands exited 0. The CLI demo verified an exact ID permutation and finite scores for 16 candidates. All three review-notebook code cells ran in local Python and produced the two saved charts. [Measured report](ESCI_RESULTS.md)
- The separate GitHub source archive in the workspace still contains LFS pointer files. The workflow reads the verified data copies in `data/raw`. [Runbook](../docs/codebase/CONFIGURATION_GUIDE.md)

## Earlier follow-up after the library installation

- PyArrow 24.0.0 and LightGBM 4.7.0 import successfully. `pip check` passed.
- `pytest tests -q -rs` passed 56 tests and nine subtests with no skips. LightGBM emitted one deprecation warning for `eval_set`. Ruff check, format check and document checks passed.
- A separate temporary fixture run used actual Parquet files with made-up rows to exercise `prepare`, `run` with LambdaMART and the bandit study, `example`, `rank` and `benchmark`. It verified the wiring only.
- At that point only the 133-byte and 135-byte Git LFS pointers were present. The CLI reports this input error explicitly. The downloader's PowerShell syntax check passed, and its first attempt failed at the HTTPS connection to GitHub.

## Local follow-up on 27 November 2026

- Recovered and imported NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, SciPy 1.18.1, Matplotlib 3.11.2 and psutil 7.2.2 from local cached wheels.
- A previously skipped logistic round-trip test exposed NumPy integers in the saved vocabulary. Converted positions to Python integers before writing JSON. The test now passes.
- Implemented whole-query slice summaries, selected ranking disagreements and a benchmark command. Used the same tree leaf limit for the feature comparisons. Tested the simulation, policy estimates and benchmark with synthetic fixtures.
- `python -m pytest tests -q -rs` passed 54 tests with one LightGBM skip and nine passing subtests. Ruff check and format check passed. Benchmark CLI help worked. Project dependency checking still reports missing LightGBM and PyArrow.
- Direct PyPI and GitHub dataset connections failed, and neither official Parquet file was present locally. Real ESCI preparation, LambdaMART training, quality comparisons and real-data timings remain pending. The two published dataset fingerprints and the run commands are recorded in the [runbook](../docs/codebase/CONFIGURATION_GUIDE.md).

The sections below describe the 14 November snapshot.

This is a tested implementation start, not completion of the empirical ML study.
No Git metadata exists. The authored Python/config/package snapshot is identified
by SHA-256 entries in [verification.json](verification.json).

## Subsequent in-code documentation pass

The later comments/docstrings pass is recorded separately in
[COMMENT_DOCUMENTATION_QA.json](COMMENT_DOCUMENTATION_QA.json), including current
source hashes. All 21 authored Python modules, 115 functions and 19 classes now
have documentation; block comments explain the internal stages. Notebook code
cells and packaging/configuration notes are also annotated. Generated bytecode,
egg-info and third-party environment packages are intentionally excluded.

Comparing syntax trees with docstrings removed confirmed that executable Python
logic, signatures/defaults/decorators/annotations were unchanged. Parsed TOML values
and notebook code trees also match their pre-pass versions. The targeted rerun
passed lint/format and 49 tests, with the same four scientific skips. Introspection
docstrings intentionally changed. The original full verification record above is
retained as an earlier snapshot; no new training/security-scan results are claimed.

The latest revision simplifies those comments for a Python beginner, adding small
syntax examples and defining ML terms in plain language. The same QA file now
records this revision's before/after hashes, unchanged code trees and targeted
checks. The earlier documentation snapshot is retained in the ignored local backup.

## Executed checks

Run ` .\.venv\Scripts\python.exe scripts/verify.py ` from the project root.
The script uses the current interpreter and fixed, inspected local commands; it
does not install packages, contact services or train models.

| Check | Actual outcome |
|---|---|
| `python -m pytest tests -q` | 49 passed, 4 skipped; 9 subtests passed |
| `python -m ruff check src tests scripts` | Passed |
| `python -m ruff format --check src tests scripts` | Passed |
| `python -m pip check` with project source metadata visible | Exit 1: declared core NumPy/pandas/PyArrow/scikit-learn/LightGBM packages are missing |
| `python -m pip wheel --no-deps --no-build-isolation --no-index --cache-dir .local/pip-cache . --wheel-dir .local/dist` | Built `adaptive_product_ranking-0.1.0-py3-none-any.whl` |
| `python -m product_ranker --help` through source PYTHONPATH | Passed |
| Local documentation/notebook checks | 89 local links valid; balanced Markdown; three notebook code cells parsed with empty outputs |
| `python -m bandit -r src -f json` | Exit 1: eight low-severity scanner candidates; all source-triaged as non-vulnerability uses below |

Full command arguments and exit codes are in verification.json. Raw local outputs,
JUnit XML and Bandit JSON are under `.local/verification/`. The verifier intentionally
does not turn the Bandit exit 1 into a claimed clean scan. See the
[focused security review](../security/SECURITY_REVIEW.md).

The four skips are two NumPy linear-bandit tests and two scientific feature/model
round-trip tests. They must execute successfully after dependencies are installed.
Passing synthetic fixtures demonstrate invariants and mathematical calculations;
they are not ESCI relevance results.

## Environment and limitations

- Project-local `.venv`, bootstrapped with standalone Miniconda Python 3.13.11; no sibling project environment used.
- `os.cpu_count()` returned 12. CIM hardware/RAM inspection returned access denied.
- Package-index/GitHub requests from the shell failed with WinError 10013 due sandbox socket restrictions.
- Existing user pip-cache wheels supplied offline pytest, Ruff, Bandit and their dependencies. This did not make scientific packages available.
- The initial developer-tool-only pip check passed. After wheel construction exposed the project's source metadata, the complete dependency check correctly reports its five missing scientific requirements; the final verifier preserves exit 1.
- The first wheel build failed trying to write the global pip cache. Re-running with a workspace-local cache succeeded.
- NumPy, pandas, PyArrow, scikit-learn, LightGBM and Sentence Transformers are unavailable in this environment. They remain declared dependencies/source paths, not tested installed versions.
- Official ESCI Parquet files and a local encoder are absent. No data/model downloads, real-data preparation, training, semantic inference, held-out ranking comparison or adaptive bandit run succeeded here.
- No CVE/advisory database audit ran. `pip check` checks dependency consistency, not vulnerability status.
- No frontend, browser test, database, production service or VoiceCart runtime is part of this change.

## Acceptance work listed on 14 November

1. In a terminal with package access, install the reviewed project dependencies and obtain the official dataset files. Re-run all tests with zero scientific skips.
2. Execute the real small-data preparation/training workflow from the [runbook](../docs/codebase/CONFIGURATION_GUIDE.md). Inspect schema, joins, query exclusions and generated artifacts before increasing scale.
3. Run the optional local encoder comparison, complete the planned slice/error analysis and cold/warm K=10/25/50/100 latency/memory benchmark. The runner currently emits only scoring-time samples.
4. Verify the adaptive simulation and frozen-policy study on real held-out query contexts. Report results as label-derived simulation and inspect ESS/intervals.
5. Execute the provided thin [review notebook](../notebooks/results_review.ipynb), generate final plots and update interview evidence with real measured results. Its cells currently have empty outputs; no executed notebook or plots are claimed.

The user's approximate one-week deadline makes the CPU smoke experiment the next
priority. The optional GPU/fine-tuning path is deferred. No commit, push, deployment,
public site, real-user exploration or sibling application modification occurred.
