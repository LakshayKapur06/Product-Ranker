# Does a frozen MiniLM feature improve product ranking?

This follow-up checks whether one pretrained similarity feature helps the existing LambdaMART ranker. The [training-size study](ESCI_FOLLOWUP.md) established the lexical reference and selected the 5,000-query training cohort.

## Experiment

Both arms use 5,000 training queries (100,385 judged pairs), 375 validation queries (7,795 pairs), and the same 2,000 test queries (40,280 pairs). The test panel was previously used for the lexical study. It remains separate from fitting and validation in this comparison.

- **Lexical LambdaMART** uses the nine existing features, including title and body TF-IDF cosine, overlap and text-availability signals.
- **LambdaMART + MiniLM** adds the cosine between the query and product title. Both texts are independently encoded as normalized 384-dimensional vectors. The lexical features retain body and brand data. Title-only encoding bounds CPU cost.
- **MiniLM cosine alone** ranks by that same new feature and shows how much the pretrained similarity does by itself.

Both tree rankers share the leaf limit chosen for the hybrid ranker by validation NDCG@10. Each uses validation for early stopping. The frozen encoder receives no weight updates. The paired comparison resamples complete test queries for both NDCG@10 and first-result C/I error rate.

The offline model is `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. The 90,868,376-byte safetensors file matched the published SHA-256 `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`. Local loading and normalized embedding output were verified with PyTorch `2.15.0+cpu`, Sentence Transformers `5.7.0` and Transformers `5.24.1`. [Pinned model and checksum](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/model.safetensors)

## Paired ranking results

| System | Validation NDCG@10 | Test NDCG@10 | Test NDCG@3 | Test first C/I |
|---|---:|---:|---:|---:|
| Lexical LambdaMART, matched leaf limit | 0.7109 | 0.6996 | 0.6443 | 15.45% |
| Lexical LambdaMART, previous study | 0.7135 | 0.7023 | 0.6455 | 15.65% |
| MiniLM cosine alone | 0.7129 | 0.7043 | 0.6469 | 12.95% |
| **LambdaMART + MiniLM** | **0.7286** | **0.7149** | **0.6629** | **12.90%** |

Validation selected seven leaves for the hybrid. The matched lexical arm uses the same limit. The previous lexical study chose 15 leaves separately. The hybrid improved on both comparators on the same test queries.

| Hybrid minus comparator | Δ NDCG@10 (paired 95% CI) | Δ first C/I in percentage points (paired 95% CI) |
|---|---:|---:|
| Matched lexical | +0.0153 [+0.0091, +0.0214] | −2.55 [−3.95, −1.15] |
| Previous tuned lexical | +0.0126 [+0.0063, +0.0193] | −2.75 [−4.10, −1.35] |

The first-result comparisons cover ESCI complement and irrelevant labels. Negative differences mean fewer such first results. All systems' saved rankings were checked against the same 40,280 judged query–product pairs.

The hybrid changed the first product for 964 test queries. For “noschelectric ranges for kitchen” (74400), it placed an electric range judged exact above replacement drip pans judged irrelevant. For “noodle and boo hair spray” (74263), it moved an irrelevant room spray ahead of the exact hair detangler selected by the lexical ranker. Brand similarity can still leave product type unresolved.

## CPU latency and demo

| Candidates | Lexical p50 / p95 (ms) | Hybrid, cached p50 / p95 (ms) | Hybrid, empty cache p50 / p95 (ms) |
|---:|---:|---:|---:|
| 10 | 2.6 / 12.2 | 10.8 / 12.7 | 293.6 / 310.8 |
| 25 | 29.5 / 33.5 | 28.8 / 35.0 | 839.4 / 864.7 |
| 50 | 58.2 / 63.4 | 62.7 / 71.8 | 1,460.5 / 1,577.3 |
| 100 | 77.7 / 93.7 | 95.4 / 103.3 | 2,509.0 / 2,688.5 |

![Paired quality gain and request latency with and without a warm embedding cache](esci-minilm-comparison.png)

Each cell summarizes 20 in-process ranking calls on the same workload per size, with separate process launches for the bundles. Cached timings repeat the same query and product titles. Empty-cache timings clear MiniLM's embedding cache before each request and include generating both query and product embeddings. At 100 candidates, a fresh query embedding alone had p95 35.6 ms. End-to-end latency for a new query with precomputed products was outside this benchmark. Requests exclude CLI startup and JSON I/O. The first bundle load took 2.16 seconds for lexical and 23.56 seconds for hybrid with uncontrolled OS cache state. The benchmark processes peaked at about 173 and 612 MiB of working set, respectively, including the held-out data reader. The 90.9 MB encoder weights are stored separately from the hybrid tree bundle.

Both saved bundles ranked the same 16 “t56 transmission” candidates. Each response preserved the candidate IDs, request ID and catalogue revision. Their orders and scores matched their saved offline predictions for that query. The hybrid configuration used four PyTorch CPU threads and the supervised study took about 51 minutes.

The hybrid had the best observed ranking quality on this panel. Its cached latency was close to the lexical model on repeated requests, while encoding 100 candidates on demand took about 2.69 seconds at p95. A latency-sensitive CPU host would need to measure cache hit rates and how often product text changes before relying on the cached figure. The [lexical policy simulation](ESCI_FOLLOWUP.md#first-result-feedback-simulation) still supplies the bandit results.

## Reproduction

Provision the [frozen encoder](../docs/codebase/CONFIGURATION_GUIDE.md#provision-one-frozen-cpu-encoder) and prepare the [fixed ESCI cohort](ESCI_FOLLOWUP.md#reproduce-the-study). Run from the project root in PowerShell. Use a fresh output folder for a repeat.

```powershell
$env:PYTHONPATH = 'src'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '2'
$env:TOKENIZERS_PARALLELISM = 'false'
$MiniPython = '.\.venv\Scripts\python.exe'
$MiniCohort = 'data/prepared-esci-scaling/5000'
$MiniRun = 'artifacts/esci-minilm'
$MiniWeights = 'data/models/all-MiniLM-L6-v2'
& $MiniPython -m product_ranker run --prepared $MiniCohort --config configs/esci-minilm.json --output $MiniRun --no-bandits
& $MiniPython -m product_ranker benchmark --prepared $MiniCohort --model "$MiniRun/lexical-ranker-bundle" --repeats 20 --output "$MiniRun/lexical-benchmark.json"
& $MiniPython -m product_ranker benchmark --prepared $MiniCohort --model "$MiniRun/semantic-ranker-bundle" --semantic-path $MiniWeights --repeats 20 --output "$MiniRun/semantic-benchmark.json"
```

The supervised comparison produces `results.json`, per-model predictions and both ablation bundles. The lexical bundle loads independently. The hybrid bundle records the encoder generation and title-only input rule for serving. The run folder also contains the common `demo-request.json`, both demo responses and the two raw timing files.
