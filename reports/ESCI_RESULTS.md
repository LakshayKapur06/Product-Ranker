# Adaptive Product Ranking on ESCI

Local CPU experiment on 27 November 2026. The [frozen configuration](../configs/esci-cpu.json) and [reproduction commands](../README.md#real-data-cpu-workflow) describe the run. The [validation record](VALIDATION.md) covers the earlier smoke and fixture checks.

The [follow-up study](ESCI_FOLLOWUP.md) compared three training sizes and evaluated the selected size on 2,000 fresh queries. This report describes the original 600-query evaluation.

## Question and scope

Can a learned ranker improve ordering within an already-qualified product list? The experiment compares a weighted TF-IDF cosine baseline (title plus half the body cosine), binary logistic relevance prediction, and graded LambdaMART. A title-only LambdaMART ablation measures the effect of removing body and brand information and refitting the vocabulary. The CPU experiment uses lexical features throughout. A frozen semantic encoder requires local weights and a separate experiment.

The library receives a query and a set of existing products. Its CLI returns the same product IDs in ranked order. The dataset provides judgments for the supplied candidates. It cannot establish catalogue-wide recall, current inventory, or the impact of this component on shoppers. VoiceCart could consume the same contract as other catalogue systems. [Generic consumer and host contract](../examples/README.md)

## Dataset and protocol

Both official Parquet files matched the published sizes and SHA-256 fingerprints. The complete source has 2,621,288 query-product examples and 1,814,924 product rows. Filtering to US records marked `small_version == 1` yielded 601,354 examples before sampling. Use the data under its published terms. [Source and fingerprints](../docs/codebase/CONFIGURATION_GUIDE.md)

The loader joins on product ID and locale. It checks candidate labels, duplicate keys and normalized query overlap against the official test queries before sampling whole groups. Validation comes from the official training partition. TF-IDF statistics and bandit feature normalization use training data. The 300-training-query smoke exercised the pipeline. The larger run had its query caps, settings and random seeds fixed before smoke results were available. The two runs use the same official partitions and may share queries, so the smoke is a systems check.

Three sampled rows contained unsupported control characters in the product bullet field. The benchmark adapter replaces these characters with spaces in the model input. It retains the source rows, IDs and labels. Direct serving requests continue to reject unsupported control characters.

| Split | Queries | Judged pairs | E | S | C | I |
|---|---:|---:|---:|---:|---:|---:|
| Train | 1,500 | 30,319 | 13,081 | 10,612 | 1,454 | 5,172 |
| Validation | 375 | 7,795 | 3,430 | 2,744 | 309 | 1,312 |
| Official test sample | 600 | 12,307 | 5,151 | 4,280 | 667 | 2,209 |

All 50,421 sampled judged pairs joined successfully. The source overlap check removed zero training query groups. In the test sample, 635 of 12,307 candidate rows reference products that also occur in the training sample. Query separation tests generalization to held-out queries. Testing exclusively new products would need a separate split. See `data-manifest.json` in the run folder.

The primary metric is query-macro NDCG@10 with direct gains `I=0`, `C=0.01`, `S=0.1` and `E=1`. Exact products therefore receive the highest reward for appearing early. Precision@3 and MRR treat E/S as positive. First-result C/I rate measures how often the first item is an accessory or irrelevant. The model and strongest baseline are selected on validation NDCG@10. Paired bootstrap intervals resample complete held-out query groups, using both methods' scores for each sampled query. [Evaluation specification](../PROJECT_PLAN.md)

## Ranking results

| System | Validation NDCG@10 | Test NDCG@10 | Test NDCG@3 | Test P@3 | Test MRR | First C/I |
|---|---:|---:|---:|---:|---:|---:|
| Weighted TF-IDF | 0.6588 | 0.6643 | 0.5871 | 0.8139 | 0.8940 | 16.0% |
| Logistic regression | 0.6705 | 0.6839 | 0.6195 | 0.8267 | 0.9077 | 14.7% |
| LambdaMART | 0.7052 | 0.6907 | 0.6337 | 0.8256 | 0.9016 | 15.5% |
| LambdaMART, title only | 0.6784 | 0.6676 | 0.6029 | 0.8150 | 0.8855 | 18.3% |

Validation selected LambdaMART with a 15-leaf limit and 13 boosting iterations. Logistic regression with `C=1.0` was the strongest baseline. LambdaMART's observed NDCG@10 advantage was **+0.0068**, with paired 95% interval **[−0.0060, +0.0194]** (2,000 query-bootstrap samples). The direction of the difference is uncertain, and logistic regression had fewer first-result C/I errors. With body and brand text, LambdaMART scored **+0.0231** above its title-only ablation, 95% interval **[+0.0124, +0.0338]**. The clearest measured improvement was adding text to the tree ranker. The evidence does not justify promoting it over logistic regression as a default.

![NDCG at 10 for the four ranking systems](esci-ranking.png)

### Error analysis

The 290 queries with at most three words gained a mean +0.0163 NDCG@10 over logistic regression. The 310 longer queries changed by −0.0022. The 294 queries with at least one missing-text candidate gained +0.0073. These slice means are descriptive. All 600 test queries contain at least one product absent from training, so the unseen-product slice covers the entire test set.

- **“fimibuke” (40337).** Both systems chose an exact match first. LambdaMART filled all ten top positions with exact matches. Logistic regression put its second exact match at 16. NDCG@10 captured the difference that a first-result check would miss.
- **“iphone xr usb” (54625).** Logistic regression placed the sole exact match first. LambdaMART placed a car charger judged to be an accessory first and moved the exact match to 11. The judged intent in this query favored a cable. Compatibility words alone are insufficient to resolve the product type.
- **Binary classification diagnostic.** Logistic regression reached average precision 0.8270. The validation-selected F1 threshold of 0.3 predicted E/S for every test pair, yielding F1 0.8677 with zero true negatives. This threshold exposes the high positive prevalence (76.6%). Its scores still produce a usable ranking when ordered continuously.

## Contextual-bandit protocol

The selected supervised model supplies a pool of up to three products per query. Each action chooses one first result. The shared linear policies use query-product features and the supervised score. After selection, the simulator reveals only the chosen item's ESCI gain to the learner. The evaluator can see all judgments to calculate regret against the best item in the pool and to measure the gap between that pool and the full candidate list.

The adaptive test compares static ranking, a linear reward learner with 10% random exploration, and LinUCB with a validation-selected uncertainty bonus. Each seed restarts from training state and shuffles the same held-out contexts. Separately, an epsilon-0.2 logging policy generates selected outcomes with known probabilities and full support in the pool. Frozen static and LinUCB rules are evaluated on those logged observations with IPS, SNIPS and doubly robust estimation. The evaluator can calculate their exact simulator values from judgments to check the estimates. Effective sample size (ESS) indicates how concentrated each estimator's importance weights are. This entire study measures simulated relevance utility.

### Simulated feedback results

| Policy | Mean reward | Cumulative regret | First C/I |
|---|---:|---:|---:|
| Static LambdaMART | 0.6385 | 139.10 | 15.5% |
| Epsilon-greedy | 0.6189 | 150.84 | 16.2% |
| LinUCB | 0.6174 | 151.74 | 16.7% |

The table averages seeds 42–44, with 600 decisions in each sequence. Validation selected LinUCB alpha 1.0. Static ranking had the highest mean simulated reward. The best product in the full judged list exceeded the best product in the three-item pool by 0.1297 mean gain. That amount of utility was outside the reach of every policy limited to the pool.

![Mean cumulative regret over 600 simulated decisions for each policy](esci-regret.png)

| Frozen target, seed 42 | Simulator value | IPS | SNIPS | DR | DR 95% interval | ESS / 600 |
|---|---:|---:|---:|---:|---|---:|
| Static | 0.6385 | 0.6438 | 0.6340 | 0.6345 | [0.5946, 0.6739] | 528.0 |
| Frozen LinUCB | 0.6116 | 0.5800 | 0.5984 | 0.5970 | [0.4983, 0.6893] | 73.2 |

ESS across the three logging draws was 506–533 for static and 70.1–76.5 for frozen LinUCB. The logging policy chooses the static first result most of the time. Choices outside that position each have probability 0.2/3, so a matching logged decision can contribute weight 15 to LinUCB. Full support therefore came with low effective sample size for the policy that changed the order. The seed-42 interval used 500 query resamples.

## CPU runtime and library demo

Measured on Windows 11 with 12 logical Intel CPUs, 15.7 GiB system RAM and two LightGBM prediction threads. The local run used Python 3.13.11, NumPy 2.5.5, pandas 3.1.1, PyArrow 24.0.0, scikit-learn 1.9.1 and LightGBM 4.7.0. The 0.93 MiB bundle took 1.87 seconds for the first load in the benchmark process, with uncontrolled OS caches.

| Candidates | Warm rank p50 / p95 (ms) | Feature creation p50 (ms) | Tree scoring p50 (ms) |
|---:|---:|---:|---:|
| 10 | 1.85 / 2.71 | 1.61 | 0.03 |
| 25 | 4.68 / 21.87 | 20.02 | 0.31 |
| 50 | 57.18 / 60.99 | 53.79 | 0.32 |
| 100 | 92.03 / 98.12 | 91.49 | 0.24 |

Each distribution has 30 sequential repeats. The warm ranking call includes input checks, feature creation, tree scoring and sorting. The feature and tree timers are measured in separate passes. The timing workloads assemble fixed-size lists from distinct held-out products and exclude CLI startup and JSON file I/O. The benchmark process used about 217 MiB resident memory before bundle load, 346 MiB at completion and 360 MiB peak, including its prepared-data reader. The missing-scorer case took 0.30 ms and returned explicit fallback.

The CLI demo ranked 16 judged candidates for “t tahari tops for women.” The response returned success, the same candidate ID set, the same request and catalogue revision, and finite scores. A catalogue client can apply that order to the original records.

## Reproducible outputs

The CPU workflow writes these files under `artifacts/esci-cpu/`.

- `data-manifest.json` and `config.json` record source fingerprints, split membership, exclusions and settings.
- `results.json` and `predictions-*.json` contain query metrics, confidence intervals and product ordering. `bundle/` holds the selected experiment model.
- `bandit-summary.json`, `simulation-*.json` and `ope-log-*.json` contain estimator summaries and per-seed decisions.
- `benchmark.json`, `demo-request.json` and `demo-response.json` contain the timing samples and verified example.

The [review notebook](../notebooks/results_review.ipynb) reads the saved CPU run. All three code cells were executed with the local Python interpreter and Matplotlib to produce the charts above. The notebook keeps its outputs clear for reuse.
