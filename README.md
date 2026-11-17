# Adaptive Product Ranking

**Query-driven product reranking with graded learning and contextual-bandit evaluation.**

A reusable Python library and CLI for ordering already-qualified products against a shopping request. VoiceCart is one potential consumer; the core does not depend on its database, speech stack or cart implementation.


## Streamlit demonstration

Select one of four held-out ESCI queries and choose **Compare rankings**. The two trained
LightGBM rankers score identical candidates live. The input feature vectors were exported
ahead of time for the fixed examples, including the frozen MiniLM title similarity.
Compare the top three products and their relevance judgments, then expand the full
candidate table to see how each product moved.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Deploy `streamlit_app.py` from `main` on Streamlit Community Cloud with Python 3.13.
The packaged trees and demo inputs are sufficient to run the app. See [the demo guide](DEPLOYMENT.md)
and the [full MiniLM report](reports/ESCI_MINILM.md) for the measured experiment.

The four examples include selected data from [Amazon Science ESCI](https://github.com/amazon-science/esci-data).
The included [license](LICENSE) and [notice](NOTICE) cover the upstream dataset excerpts.

## Current implementation

The project now contains:

- A bounded ranking contract, stable ID permutations, explicit fallback and a host helper that rejects stale/cancelled responses.
- ESCI data-integrity and query-separated splitting logic, direct-gain ranking metrics and paired-query bootstrap.
- Train-fitted TF-IDF interactions, logistic regression, LightGBM LambdaMART and a tested optional local MiniLM encoder.
- Shared-feature LinUCB/epsilon-greedy simulation and separate frozen-policy IPS/SNIPS/doubly robust evaluation with support and ESS checks.
- An experiment runner, native/JSON model bundles, reproducible configurations and a results-review notebook.

The core suite passed 60 tests with zero skips. On the fixed 2,000-query ESCI panel, adding one frozen MiniLM title-similarity feature raised LambdaMART from **0.700 to 0.715 NDCG@10** and lowered first-result C/I errors from **15.45% to 12.90%** versus the matched lexical arm. Both paired intervals exclude zero. [MiniLM results and reproduction](reports/ESCI_MINILM.md) · [Validation](reports/VALIDATION.md)

The earlier CPU study chose 5,000 training queries from a three-size learning curve. The tuned lexical ranker scored **0.702 NDCG@10** and is also a comparator in the MiniLM study. Static ranking earned the highest reward in the first-result feedback simulation. [Training-size and feedback results](reports/ESCI_FOLLOWUP.md) · [Original experiment](reports/ESCI_RESULTS.md)

All core libraries are installed, including PyArrow and LightGBM. The full ESCI Parquet files in `data/raw` are readable. PyArrow reports 2,621,288 example rows and 1,814,924 product rows across all locales and dataset versions.

The [machine-readable check results](reports/verification.json) record the original source verification snapshot. The measured CPU report lists the saved split manifest, predictions, timing samples and demo.

## Read the project

- [Source map and walkthroughs](docs/codebase/START_HERE.md)
- [Detailed design and evaluation contract](PROJECT_PLAN.md)
- [Focused security review](security/SECURITY_REVIEW.md)
- [Generic consumer / future VoiceCart integration](examples/README.md)
- [Training-size study and final held-out comparison](reports/ESCI_FOLLOWUP.md)
- [Matched MiniLM comparison and CPU serving cost](reports/ESCI_MINILM.md)
- [Results-review notebook](notebooks/results_review.ipynb)

## Setup and verification

A project-local `.venv` exists, using standalone Miniconda Python 3.13.11. Use this project's interpreter explicitly. The dependency check passes with the project on `PYTHONPATH`.

From a normal terminal with package access, after reviewing `pyproject.toml`:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
# Optional local encoder / notebook support, only when needed:
.\.venv\Scripts\python.exe -m pip install -e ".[dev,semantic,report]"
.\.venv\Scripts\python.exe scripts/verify.py
```

The verifier records actual exits, skipped tests and dependency availability; it does not run a real experiment or certify empirical completion. For source-only checks without installation:

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m product_ranker --help
```

## Real-data CPU workflow

On a fresh setup, run the downloader from a PowerShell session with internet access. It checks both files against the published sizes and SHA-256 hashes before placing them in `data/raw`. [Amazon Science ESCI](https://github.com/amazon-science/esci-data)

```powershell
.\scripts\fetch-esci.ps1
```

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
.\.venv\Scripts\python.exe -m product_ranker prepare --data-dir data/raw --config configs/esci-cpu.json --output data/prepared-esci-cpu
.\.venv\Scripts\python.exe -m product_ranker run --prepared data/prepared-esci-cpu --config configs/esci-cpu.json --output artifacts/esci-cpu
.\.venv\Scripts\python.exe -m product_ranker example --prepared data/prepared-esci-cpu --output artifacts/esci-cpu/demo-request.json
.\.venv\Scripts\python.exe -m product_ranker rank --input artifacts/esci-cpu/demo-request.json --model artifacts/esci-cpu/bundle --output artifacts/esci-cpu/demo-response.json
.\.venv\Scripts\python.exe -m product_ranker benchmark --prepared data/prepared-esci-cpu --model artifacts/esci-cpu/bundle --output artifacts/esci-cpu/benchmark.json
```

Use new output paths when repeating the run. The CPU config caps training at 1,500 queries and test at 600. Use `configs/smoke.json` for a shorter 300-training-query and 100-test-query check. Both leave semantic encoding disabled. [File fingerprints and timing methodology](docs/codebase/CONFIGURATION_GUIDE.md)

## Boundaries and delivery priorities

The host owns retrieval, hard constraints, exact/structured priorities, price, inventory, presentation and cart actions. The ranker returns the same candidate IDs without filtering. Call once per host-authorized ranking group.

ESCI contains relevance judgments, not human exposure logs. The bandit reward is explicitly simulated relevance utility; it cannot establish click, purchase or personalization lift. Default serving never explores or updates a policy. There is no frontend, HTTP service, database, cloud training or automatic retraining.

