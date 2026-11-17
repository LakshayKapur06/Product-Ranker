# Configuration and reproduction

The 27 November check recovered NumPy, pandas, scikit-learn, Matplotlib and psutil
from cached wheels. The user then installed PyArrow and LightGBM. The project
dependency check passes.

For the official [ESCI release files](https://github.com/amazon-science/esci-data/tree/main/shopping_queries_dataset),
run ` .\scripts\fetch-esci.ps1 ` in a PowerShell session with internet access.
It downloads the actual files to `data/raw` and checks the sizes and SHA-256
values below. The repository ZIP's tiny files are Git LFS pointers. The
`prepare` command reports `esci_lfs_pointer` when it sees one.

| File | Bytes | SHA-256 |
|---|---:|---|
| [shopping_queries_dataset_examples.parquet](https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset/shopping_queries_dataset_examples.parquet) | 51,286,808 | `4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a` |
| [shopping_queries_dataset_products.parquet](https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset/shopping_queries_dataset_products.parquet) | 1,108,857,465 | `25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265` |

Use the README's `benchmark` command after training. It records one first bundle
load with uncontrolled OS caching, repeated warm ranking, feature creation and
scoring at 10, 25, 50 and 100 products where the test split has enough distinct
products. With a semantic model, supply the same `--semantic-path` to also time
uncached ranking, query encoding and cached product lookups. Mixed test products
are used only for timing. Install `psutil` for process and system memory readings.

Use a project-local environment, not the unrelated Python executable on the current
PATH. The environment created here is `.venv` using the standalone Miniconda Python
3.13.11. Direct downloads remain unavailable in this environment.

From a normal terminal with package access, after reviewing `pyproject.toml`:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
# Only if a trusted local encoder is needed:
.\.venv\Scripts\python.exe -m pip install -e ".[dev,semantic]"
```

Keep the dataset source and revision with the local files. The repository publishes
its license alongside the data. [Source repository](https://github.com/amazon-science/esci-data)

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m product_ranker prepare --data-dir data/raw --config configs/smoke.json --output data/prepared-smoke
.\.venv\Scripts\python.exe -m product_ranker run --prepared data/prepared-smoke --config configs/smoke.json --output artifacts/smoke-run-01
```

These commands reproduce the local smoke run. Use fresh output directories because
the tools refuse existing outputs. The
smoke config sets seed 42, two LightGBM threads, a maximum 300 training/validation
queries per split, 100 test queries and 100 boosting iterations. Actual validation
count may be smaller. Use `configs/esci-cpu.json` and the [README commands](../../README.md)
to reproduce the larger sampled comparison.

`semantic_path: null` explicitly skips the encoder comparison. Set it to an
operator-provisioned trusted local model directory to enable a frozen encoder; the
loader requires local files, disabled remote code and safe-tensor model weights.
The encoder file digest must match at load time. No inference command contacts the Hub.

### Provision one frozen CPU encoder

On a machine with package and model-download access, use the project environment.
The model revision and allowed files keep the download reproducible. The workflow
uses safetensors weights and the published tokenizer and pooling configuration.

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install "sentence-transformers>=3.4,<6"
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41', local_dir='data/models/all-MiniLM-L6-v2', allow_patterns=['*.json','vocab.txt','model.safetensors','README.md'], ignore_patterns=['onnx/*','openvino/*'])"
```

Use `data/models/all-MiniLM-L6-v2` as `semantic_path` in a separate experiment
config. Pass the same local path to `rank` and `benchmark` for bundles that use it.
[Model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [PyTorch installation](https://pytorch.org/get-started/locally/)

The [matched MiniLM comparison](../../reports/ESCI_MINILM.md) uses
`configs/esci-minilm.json`. `semantic_text_mode: "title"` keeps only the title for
the encoder, while `text_mode: "rich"` retains the body and brand in the lexical
features. The bundle stores the encoder text rule so serving and benchmarking
use the same input as training. Older bundles use the original full-text rule.

`--no-bandits` is an explicit reduced-scope experiment. Normal `run` includes the
bandit study. `run` records 20 scoring samples on already converted rows. Use
`benchmark` for the separate model-loading and request-timing report.

Inspect `results.json`, per-model predictions, data/config manifests, native/JSON
bundle, `bandit-summary.json` and per-seed simulated logs. The
[results notebook](../../notebooks/results_review.ipynb) reads these saved files.
