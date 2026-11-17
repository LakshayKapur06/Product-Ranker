# Does more training data improve product ranking?

The project reranks a product list already supplied by a catalogue or search system. This experiment asks how much a graded tree ranker benefits from additional labeled queries, and checks the resulting model against simpler methods on a fresh test sample. The earlier [600-query lexical experiment](ESCI_RESULTS.md) supplies the reference configuration and validation cohort.

**Result.** The 5,000-query model reached **0.7023 NDCG@10** on 2,000 fresh test queries, up from **0.6937** for the original frozen ranker and **0.6779** for logistic regression on the same candidates. Both paired NDCG intervals are above zero. The first-result error intervals leave the direction of that effect uncertain.

## Experimental design

The [study script](../scripts/esci_learning_curve.py) prepares nested training sets from the official US small-version ESCI partition. Each larger set keeps all queries and all judged candidates from the preceding size, and adds complete new groups. The original 375-query validation split is identical at every size. Both the original 1,500-query training file and the validation file reproduced byte for byte.

| Role | Queries | Judged query–product pairs |
|---|---:|---:|
| Training, reference | 1,500 | 30,319 |
| Training, medium | 5,000 | 100,385 |
| Training, large | 15,000 | 301,287 |
| Fixed validation | 375 | 7,795 |
| Fresh official test sample | 2,000 | 40,280 |

The three manifests record the same validation and test fingerprints. Query IDs and normalized query text exclude both earlier test samples from the fresh test set. Official membership stays unchanged. Products may recur across different queries, so this measures generalization to held-out queries with judged candidates. The raw Parquet fingerprints agree with the original experiment.

Every size fits a fresh TF-IDF vocabulary and IDF weights on its training data. The feature definitions, weighted TF-IDF baseline, logistic regularization grid and LambdaMART leaf grid stay fixed. More data can improve both vocabulary coverage and supervised fitting. The experiment measures their combined effect. The size decision uses LambdaMART validation NDCG@10, with the smaller size taking an exact tie. The measurement processes read only train and validation. The final run makes predictions on the new test sample after the size decision is saved. The saved original 1,500-query model is also scored on that same new panel to make a paired training-size comparison.

The largest fit counts occurrences and document frequencies by term, avoiding the full sparse document-term matrix before the vocabulary cap. A check against the original fitted model reproduced all 20,000 vocabulary positions and IDF values exactly. Offline feature transformation uses bounded batches and preserves row order so features remain aligned with labels.

NDCG@10 measures how close each top-ten ordering is to the ideal ordering of that query's judged candidates, averaged over queries. ESCI grades give exact matches the greatest weight. First-result C/I rate measures how often the first item is a complement or irrelevant, a practical check for voice ordering. The final comparison resamples queries in pairs to estimate uncertainty for differences on the same candidates. [Metric and split definitions](../PROJECT_PLAN.md)

## Validation learning curve

| Training queries | TF-IDF NDCG@10 | Logistic NDCG@10 | LambdaMART NDCG@10 | LambdaMART first C/I | Local run time |
|---:|---:|---:|---:|---:|---:|
| 1,500 | 0.6588 | 0.6705 | 0.7052 | 10.13% | 1.4 min |
| **5,000** | **0.6599** | **0.6779** | **0.7135** | 11.20% | 4.8 min |
| 15,000 | 0.6597 | 0.6771 | 0.7117 | 11.20% | 12.1 min |

The rule selected **5,000 queries**. The additional 3,500 training queries increased LambdaMART validation NDCG@10 by 0.0083. The next 10,000 produced a 0.0018 decrease on this validation split. First-result errors did not decline. These are descriptive measurements on one fixed validation split. Run times cover loading, fitting, feature generation and validation under ordinary local machine load, with two LightGBM workers. They show the cost of the larger experiment.

![Validation NDCG at 10 for three models and three training sizes](esci-learning-curve.png)

## Fresh held-out ranking

| System | NDCG@10 | NDCG@3 | Precision@3 | MRR | First C/I |
|---|---:|---:|---:|---:|---:|
| Weighted TF-IDF | 0.6616 | 0.5913 | 0.8318 | 0.8965 | 16.35% |
| Logistic regression | 0.6779 | 0.6165 | 0.8402 | 0.9036 | 15.30% |
| LambdaMART, title only | 0.6858 | 0.6312 | 0.8367 | 0.9087 | 14.80% |
| **LambdaMART, full text** | **0.7023** | **0.6455** | **0.8397** | **0.9030** | **15.65%** |

Expected NDCG@10 under uniformly random ordering was 0.5780. This expectation can be computed directly because every rank has the same expected gain under random ordering. The held-out queries contain 8 to 85 judged candidates apiece.

- **Primary comparison.** The full-text LambdaMART improved NDCG@10 over validation-selected logistic regression by **+0.0244**, paired 95% CI **[+0.0183, +0.0306]** (2,000 query resamples). Validation selected a 15-leaf limit and 57 boosting iterations.
- **Training-size comparison.** On these same test queries, the frozen 1,500-query LambdaMART scored **0.6937**. The 5,000-query model improved NDCG@10 by **+0.0085**, paired 95% CI **[+0.0042, +0.0134]**. The first C/I rate changed by **+1.00 percentage point**, 95% CI **[−0.10, +2.05]**. More training data helped the measured top-ten ordering. The direction of the first-result change remains uncertain.
- **Text ablation.** With body and brand text, LambdaMART gained **+0.0165** over title-only LambdaMART, 95% CI **[+0.0112, +0.0221]**. This is evidence for richer text under the tested lexical setup.
- **Voice tradeoff.** Compared with logistic regression, LambdaMART's first C/I rate changed by **+0.35 percentage points**, 95% CI **[−1.00, +1.65]**. The direction of the first-result effect is uncertain.

![NDCG at 10 on 2,000 fresh held-out queries](esci-followup-ranking.png)

The mean NDCG@10 difference over logistic regression was +0.0294 for 931 short queries (up to three whitespace-separated words) and +0.0200 for 1,069 longer queries. These slice means are descriptive. The report's main interval uses all 2,000 queries.

Two large disagreements illustrate the remaining errors. For “marscom patch” (65931), LambdaMART placed a judged exact topical patch first. Logistic regression placed an irrelevant embroidered flag patch first. For “soundstrem” (96332), logistic regression placed a Soundstream audio processor judged exact first. LambdaMART placed unrelated sound-deadening material first. The second case is a concrete reason to examine spelling and brand intent.

## First-result feedback simulation

The final selected ranker supplies at most three candidates per query. Each simulated learner sees the gain of its chosen item only. Metrics below average three seeded orders of the same 2,000 test queries. Regret measures missed gain against the best item in that three-item pool.

| Policy | Mean ESCI reward | Cumulative regret | First C/I |
|---|---:|---:|---:|
| Static LambdaMART | 0.6577 | 425.21 | 15.65% |
| Epsilon-greedy | 0.6319 | 477.00 | 16.03% |
| LinUCB | 0.6339 | 472.83 | 15.75% |

Static LambdaMART earned the most simulated reward. The mean oracle gap between the full judged list and the top-three pool was 0.1297, a constraint no policy inside the pool can overcome. These rewards come from ESCI relevance judgments.

![Cumulative simulated regret for the three policies](esci-followup-regret.png)

The separate frozen-policy evaluation sampled logged choices from a policy that explores 20% of the time. For seed 42, the frozen LinUCB simulator value was 0.6324, with IPS 0.6571, SNIPS 0.6417 and DR 0.6545 (DR 95% interval [0.5940, 0.7155]). Across the three seeds, effective sample size was 264–269 out of 2,000 events for frozen LinUCB versus 1,736–1,760 for the static target. The largest importance weight was 15 for frozen LinUCB. Thus a log can offer full support and still provide relatively little effective evidence about a policy that frequently changes the top item.

## Runtime and demonstration

| Candidates | LambdaMART p50 / p95 (ms) | Logistic p50 / p95 (ms) |
|---:|---:|---:|
| 10 | 11.2 / 14.2 | 11.4 / 13.3 |
| 25 | 31.0 / 34.2 | 31.8 / 35.3 |
| 50 | 59.6 / 64.6 | 62.1 / 68.3 |
| 100 | 86.2 / 89.6 | 85.7 / 92.9 |

The benchmark ran 30 warm in-process calls at each list size, with matching test products and separate Windows processes for the two bundles. The call includes feature conversion, model scoring and ordering. It excludes CLI startup and JSON file I/O. At 100 candidates, median scorer-only time was 0.67 ms for LambdaMART and 0.08 ms for logistic regression. Text feature calculation dominated request time. The first bundle loads were 2.61 and 2.92 seconds with uncontrolled OS caching. Bundle sizes were 1.01 and 0.91 MiB, and both benchmark processes peaked near 173 MiB of working set, including held-out data reading. This is a local workload measurement.

The CLI demo ranked 16 judged products for “t56 transmission.” The response preserved the request ID, catalogue revision and exact candidate ID set. All scores and the returned order matched the offline predictions for that query.

## Scope and presentation

The result supports the graded ranker for ordered product lists in this offline English/US evaluation. The first-result evidence is more limited. That matters for a voice host, which may surface one item. Static inference is the measured top-three simulation reference. A live integration would need its own evaluation of retrieved candidates and user outcomes. The [MiniLM follow-up](ESCI_MINILM.md) reuses this test panel to measure the effect of adding a frozen title-similarity feature.

For a short demonstration, show the learning curve, the paired held-out comparison, then the JSON demo. Close with the specific difference between ranking several products well and choosing one first result, using the first C/I interval and the bandit result. [Viva questions](../interview-preparation/08_MOCK_INTERVIEWS_AND_REVISION.md#questions-a-professor-may-ask-about-the-training-size-study)

## Reproduce the study

The commands run in PowerShell from the project root. Prepare the original CPU and smoke splits if their saved files are absent. The [original workflow](../README.md#real-data-cpu-workflow) and [smoke commands](../docs/codebase/CONFIGURATION_GUIDE.md) specify their settings. Supply `--smoke` or `--reference` if those split folders use different names. Use fresh output paths for a repeat.

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$StudyPython = '.\.venv\Scripts\python.exe'
$StudyData = 'data/prepared-esci-scaling'
$StudyResults = 'artifacts/esci-scaling'
& $StudyPython scripts/esci_learning_curve.py prepare --output $StudyData
New-Item -ItemType Directory -Path $StudyResults
foreach ($Size in @(1500, 5000, 15000)) {
    & $StudyPython scripts/esci_learning_curve.py measure --prepared "$StudyData/$Size" --output "$StudyResults/validation-$Size.json"
    if ($LASTEXITCODE -ne 0) { throw "Validation failed for $Size queries" }
}
$Measurements = Get-ChildItem "$StudyResults/validation-*.json" | ForEach-Object { $_.FullName }
& $StudyPython scripts/esci_learning_curve.py select --measurements $Measurements --output "$StudyResults/selection.json"
```

The saved `selection.json` points to the training size and hashes of the inputs used to choose it. The study uses the same model hyperparameter grid as `configs/esci-cpu.json`. The size-specific manifests hold the actual split sizes.

```powershell
$Decision = Get-Content "$StudyResults/selection.json" -Raw | ConvertFrom-Json
$Chosen = "$StudyData/$($Decision.selected_train_queries)"
$MeasurementsForChoice = Get-Content "$StudyResults/validation-$($Decision.selected_train_queries).json" -Raw | ConvertFrom-Json
$RunConfig = $MeasurementsForChoice.config
$RunConfig.max_train_queries = $Decision.selected_train_queries
$RunConfig.max_test_queries = 2000
$RunConfig | ConvertTo-Json | Set-Content "$StudyResults/final-config.json" -Encoding utf8
& $StudyPython -m product_ranker run --prepared $Chosen --config "$StudyResults/final-config.json" --output "$StudyResults/final"
if ($LASTEXITCODE -ne 0) { throw 'Final run failed' }
& $StudyPython scripts/esci_learning_curve.py compare-reference --prepared $Chosen --final-run "$StudyResults/final" --output "$StudyResults/reference-comparison.json"
& $StudyPython -m product_ranker benchmark --prepared $Chosen --model "$StudyResults/final/bundle" --output "$StudyResults/final/benchmark.json"
```

Run `benchmark` with `final/baseline-bundle` and a fresh output filename to reproduce the baseline timing. Local files under `artifacts/esci-scaling/` include `validation-*.json`, `selection.json` and `reference-comparison.json`. The `final/` folder contains predictions for all four models, both bundles, per-seed simulated logs, timings and the demo request and response. The [review notebook](../notebooks/results_review.ipynb) generated the charts using those saved outputs.
