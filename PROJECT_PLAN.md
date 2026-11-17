# Adaptive Product Ranking

**Learning-to-rank and contextual-bandit feedback for query-driven product recommendations**

The standalone library, CLI, ranking comparison and bandit simulation have run on a local CPU with verified official ESCI files. The measured follow-up compares three training sizes and checks the selected ranker on fresh held-out queries. This plan includes the optional frozen-encoder comparison. [Follow-up results](reports/ESCI_FOLLOWUP.md) · [Validation](reports/VALIDATION.md)

## 1. Motivation and project boundary

A product can be semantically related to a request without satisfying it. A search for a waterproof hiking jacket might surface a fashion jacket or a waterproofing accessory. In a voice interface, poor ordering is especially costly because the user may hear only a few results. The same problem occurs in storefronts, marketplaces and product-discovery APIs.

Build a reusable component that answers: **given a shopping request and an existing candidate list, which products should be presented first?** It learns relevance from judged query-product pairs, then studies whether limited feedback can improve the first recommendation. It must work independently of VoiceCart and its storage, speech and language-model providers.

This is query-conditioned, content-based recommendation and search reranking. Its first version does not have the user histories needed to substantiate long-term personalization, collaborative filtering or a recommendation home feed. Reusability means a stable product-ranking contract; transfer quality to a new catalogue still needs measurement.

### Research questions

1. Does graded learning-to-rank improve top-result quality over lexical similarity, frozen semantic similarity and a pointwise classifier on identical candidate lists?
2. Which signals contribute useful quality relative to their inference cost, particularly semantic features beyond lexical matching?
3. Can a contextual bandit learn a useful first-result policy from partial feedback in a controlled relevance simulation? Do off-policy estimators recover the simulator's known policy value?

The contribution is a defensible empirical comparison and reusable implementation. It does not depend on inventing a new algorithm or reporting a positive result.

## 2. Decisions carried forward and changed

| Original direction | Final decision and reason |
|---|---|
| Improve relevance after retrieval | Retain as the central problem; candidate generation stays with the host. |
| VoiceCart-specific ML extension | Independent Python ranking package, with VoiceCart as one future adapter. |
| Binary Exact/Substitute versus Complement/Irrelevant | Retain for the pointwise baseline and diagnostics; preserve all four labels for the main ranking objective. |
| TF-IDF and several classical classifiers | Retain TF-IDF and logistic regression; replace the Naive Bayes/SVM checklist with comparisons that test lexical, semantic and ranking contributions. |
| No transformer work initially | Establish lexical baselines first; allow one frozen compact encoder for semantic features. Fine-tuning is conditional, later work. |
| Classification F1 as the main evaluation | Use query-level ranking metrics as primary; classification quality remains diagnostic. |
| Optional Qdrant-specific integration | Use a retrieval-independent candidate contract. Supplied later VoiceCart documents describe PostgreSQL/pgvector and lexical+dense discovery; the older Qdrant assumption is superseded. |
| Approximately two weeks | Historical estimate, revised after the owner's 14 November update of roughly one week remaining. Prioritize a real CPU smoke, frozen ranking comparison and bounded bandit evidence; optional neural expansion is deferred. |

The user's current request authorizes this planning revision. The old binary-only restriction is intentionally superseded; it should not silently reappear during implementation.

## 3. Architecture and responsibility

```text
Host application
  request interpretation + authoritative constraint/eligibility checks
    -> existing candidate generator
    -> eligible, revision-scoped candidate list
    -> product_ranker: text features -> supervised reranking
    -> optional sandbox bandit: choose the first result within a small pool
    -> host presentation and authoritative action handling

Separate offline workflow
  ESCI -> integrity checks -> query-group splits -> features -> training
       -> ranking evaluation -> simulated feedback + policy evaluation
       -> versioned artifacts, predictions, report
```

The ranker returns a permutation of supplied candidate IDs. It does not add products, invent attributes, infer stock, relax constraints or authorize actions. Filtering is deliberately excluded from the first integration: a poorly calibrated threshold can discard useful candidates. The host may pass independent ranking groups to preserve exact-match priorities or other mandatory tiers; the ranker cannot move an item across these groups.

All features come from the query and supplied product content. Host retrieval scores are useful for comparison but excluded from the portable core model until their availability, normalization and training/serving equivalence are established. This avoids training on a feature that a different host cannot supply.

## 4. Dataset and experiment contract

### Primary data

Use the [Amazon Science ESCI repository](https://github.com/amazon-science/esci-data). It exposes query-product judgments and product text. For the ranking study, start with `small_version == 1`, English/US records, and the provided train/test split. Inspect the actual schema and locale values first. The larger version is a separate possible experiment, not extra data to merge indiscriminately across split boundaries.

Join examples to products on **both `product_id` and `product_locale`**, validate product-key uniqueness and prevent a many-to-many join. Expected inputs are the examples and products Parquet files; query-source metadata is optional. Do not assume price, stock, ratings, user IDs, clicks, sessions or timestamps exist. Record source revision, file hashes, schema, filters and observed counts rather than copying counts from older documents.

The [ESCI paper](https://arxiv.org/html/2206.06588v1#S3.SS1) distinguishes Exact, Substitute, Complement and Irrelevant relevance. Preserve those labels. For the ranking objective use its gains:

| Label | Meaning for this project | Rank label | Direct gain |
|---|---|---:|---:|
| E | Satisfies the request | 3 | 1.0 |
| S | Functional alternative | 2 | 0.1 |
| C | Related accessory or companion | 1 | 0.01 |
| I | Irrelevant to the request | 0 | 0.0 |

The binary diagnostic is `E/S -> 1`, `C/I -> 0`. This is a project-specific direct-relevance definition, not a claim that a complement is never useful. Dedicated complementary-item recommendations are outside the current task.

### Integrity and leakage controls

- Report null/empty text, duplicates, conflicting judgments, unjoined rows, label balance and candidate counts per query. Fail on unexplained join multiplication or invalid labels. Record every exclusion and its reason.
- Keep all candidates for a selected query. If resources require sampling, sample query groups with a fixed seed; do not take the first rows or balance the evaluation set by label. Start with a smoke subset, then a documented several-thousand-query experiment; use all eligible US ranking groups if feasible.
- Preserve the official test membership. Make validation from official training groups only; a provisional 80/20 train/validation division is sufficient. Use `(product_locale, query_id)` and audit conservatively normalized query-text duplicates across groups/splits. Preserve meaningful numbers, units and negation in normalization.
- If query-text leakage is found, remove conflicting groups from training/validation rather than moving test rows into training. Record exclusions and any effect on benchmark comparability. Validation duplicates must also stay out of training.
- Fit TF-IDF, scalers, learned feature selection and model parameters using training only. Validation selects hyperparameters and early stopping; test is reserved for the frozen comparison. Pretrained frozen encoders may encode test text without learning from its labels; disclose their external pretraining and unknown contamination limits.
- Never use relevance labels, label-derived features, example IDs, query IDs or product IDs as model inputs. IDs group and trace examples only. Report train/test product overlap and performance on unseen products where sample sizes permit; query separation alone is not a strict new-product test.
- Keep model, feature and split versions compatible. Do not reuse cached vectors after changing encoder revision, pooling, text serialization or truncation.

## 5. Supervised models and feature design

### Required comparisons

| System | Purpose |
|---|---|
| TF-IDF cosine ranking | Lightweight lexical ordering baseline on the same candidate set. |
| Frozen compact encoder cosine ranking | Measures semantic similarity alone. |
| Logistic regression over query-product interaction features | Pointwise binary relevance baseline; order by its positive-class score. Majority prediction is a classification sanity check only. |
| LightGBM LambdaMART ranker | Main learned model; learns ordering within query groups using graded relevance. |

Use logistic regression as the supervised baseline before adding the ranker. A raw bag of concatenated query and product words is insufficient as the sole baseline: it can learn product popularity without modeling their match. Explicit interactions make the baseline meaningful.

### Small, justified feature set

1. **Lexical match:** query-token coverage in title and body, exact phrase presence, and shared-vocabulary TF-IDF cosine by field. Fit the vocabulary/IDF on training text only. Preserve quantities and negation tokens.
2. **Semantic match:** cosine between query and product vectors from one frozen compact English encoder. Start with `sentence-transformers/all-MiniLM-L6-v2` as a candidate, subject to a CPU smoke run and pinned revision. The [model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [library documentation](https://sbert.net/docs/sentence_transformer/usage/semantic_textual_similarity.html) describe its intended similarity use; they do not establish ESCI relevance quality.
3. **Available-text signals:** query/title lengths and missing-body indicators; a brand-match feature only when the supplied brand exists. Missing fields remain explicit, not fabricated.

Serialize title, brand, bullet points and description consistently, with field markers and documented length bounds. Prioritize title and query coverage under truncation. Cache product vectors by content hash and encoder configuration; compute one query vector per request. Do not average vectors from incompatible spaces. Feature computation must work without the host's vector database.

Keep the first dense feature to a single cosine score rather than hundreds of unmotivated embedding dimensions. No category, price, popularity or behavioral features are added unless both training data and serving hosts provide them and an ablation supports them.

### Learning and model selection

For the ranker, sort training rows into contiguous query groups and verify group sizes against row order. Use integer labels `I=0,C=1,S=2,E=3` with `label_gain=[0,0.01,0.1,1]`; [LightGBM documents the gain mapping](https://lightgbm.readthedocs.io/en/stable/Parameters.html#label_gain). Early stopping and a small declared search over leaves, minimum leaf size, learning rate and regularization use validation NDCG@10. Give each model the same split and tuning budget. Treat constant-label query groups explicitly; they provide no ordering signal and should be counted.

Use train-fitted scaling for logistic regression and bandit features. Record whether per-query weights or class weights are used; select them on validation, never by test performance. Raw LambdaMART scores and cosine values are ranking scores, not probabilities or factual guarantees. Do not introduce a confidence threshold without a separately justified calibration study.

### Required ablations and explanations

- Ranker with lexical signals only versus lexical plus semantic signals.
- Same features with logistic regression versus LambdaMART, to isolate objective/model effects from representation effects.
- Title-only versus the bounded richer text representation, to measure whether long descriptions help enough to justify cost.

Inspect feature importance and a fixed selection of query-level wins, failures and disagreements. Evidence such as missing a brand token or ranking an accessory first is useful; generated explanations claiming a jacket is waterproof are not supported unless the source actually establishes that fact. Tree contributions are optional after the main comparisons; an explanation dashboard is unnecessary.

## 6. Evaluation that matches the use case

### Ranking protocol

The primary evaluation reranks each query's **provided judged candidates**. It is not full-catalogue retrieval. Do not label unjudged products irrelevant, infer an original ranking from Parquet row order or claim source-wide recall.

Use **macro query-average NDCG@10** as primary, with NDCG@3 for short/voice lists. Calculate DCG as `sum(gain_i / log2(i+1))` for ranks starting at 1; IDCG sorts the same candidate gains. Apply the listed direct gains once; do not exponentiate them again. Stable ties use original supplied order in serving and a fixed documented ID tie-break in offline experiments. Add hand-computed metric tests.

Report Precision@3 and MRR using binary E/S relevance, plus the fraction of first results labelled C or I. These reveal errors hidden by one aggregate score. Explicitly define zero-positive queries and zero-IDCG handling: report their counts; assign NDCG zero when IDCG is zero and report positive-gain-only results separately if such cases occur after exclusions. For short lists, use the available length for Precision@3 and name this convention in the report.

For the pointwise baseline report positive precision, recall, F1, PR-AUC, class distribution and confusion matrix. Choose its diagnostic threshold on validation. Do not use classification F1 as evidence of better ranking or treat uncalibrated probability scores as reliable user-facing confidence.

### Comparison and uncertainty

- Evaluate all frozen systems on identical held-out queries and candidate lists. Save per-query metrics and predictions. Report absolute score differences and paired query-bootstrap 95% confidence intervals; bootstrap whole queries, not individual products.
- Define slices before opening test results: short versus longer queries, missing versus complete product text, and seen versus unseen products. Manually review negation, attribute mismatch and accessory confusion; do not invent category labels or claim a broad slice conclusion from a handful of examples.
- Keep the official full benchmark result distinct from any subset or integration result. Dataset revision, filters, gains, cutoff and split must match before comparing published numbers. No target score is promised.
- A ranker can only reorder retrieved products. If host relevance is poor because candidates are missing, diagnose retrieval separately rather than increasing ranker complexity.

### Latency and integration checks

Benchmark K=10, 25, 50 and 100 on the actual development host; these are planned workload points, not accepted capacity claims. Record CPU/RAM, threads, artifact size, peak memory and sample count. Separate cold load, warm query encoding, cached product-feature lookup, scoring and total ranking time. Include uncached product processing and failures as separate workloads; do not hide them in a warm-cache result. Report p50/p95 only with enough measured samples and disclose denominators.

For host integration compare the host's actual unchanged candidate order against the reranked order using authorized judgments. An ESCI gain is not evidence of a VoiceCart gain. Without host data and runtime access, report the integration contract and conformance results only.

## 7. Contextual bandit: the bounded RL contribution

### Why this fits

The decision is which eligible product to show first after the user states a need. Feedback normally arrives only for what was exposed. That motivates exploration versus exploitation and counterfactual evaluation. The current data has no validated multi-step state transition or delayed purchase objective, so DQN, PPO and full-session RL would add unjustified machinery.

Use a contextual bandit, a one-decision reinforcement-learning setting. The [LinUCB paper](https://arxiv.org/abs/1003.0146) motivates this approach for changing recommendation candidates; this project's product-relevance simulator is a different evaluation environment. This is a required research module in the full project, but exploration stays disabled in the default serving path.

### Context, action, reward and algorithm

- **Context/action features:** a compact subset of the existing query-product interaction features, plus the frozen supervised ranking score and an intercept. Use a shared linear model across products, not one arm/state per SKU. Fit feature normalization on training only.
- **Action set:** the top `m=min(3,K)` candidates from the frozen supervised ranker within the host's allowed first-result group. Candidate membership uses only available features and host constraints, never evaluation labels. With fewer than two candidates, skip exploration.
- **Action:** select the first result. Keep the remaining supervised order and remove the selected ID from its previous position, preserving a permutation. This does not learn a whole slate policy.
- **Simulator reward:** reveal only the selected product's ESCI gain from section 4 after the action. It is bounded relevance utility, not an observed click, inferred user satisfaction or purchase. Use no invented customer personas or synthetic training examples.
- **Algorithm:** shared-parameter linear UCB: choose the action maximizing `theta^T phi + alpha*sqrt(phi^T A^-1 phi)`, then update `A += phi phi^T`, `b += r phi`, with `theta=A^-1 b` and regularized initialization. Use stable linear solves and bounded features. Choose alpha and regularization on training/validation simulation only.

Compare static supervised first-result choice, epsilon-greedy with the same linear reward features, and LinUCB. An optional uniform policy is a simulator sanity reference. Train the bandit on chosen-action feedback from training queries; supervised pretraining may use training labels, but the bandit update cannot access unchosen labels. The simulator may retain full labels privately for evaluation/oracle calculations.

### Two experiments with different claims

1. **Online learning in simulation:** run each policy against its own simulated feedback on the same ordered context stream and repeat declared seeds. Evaluate on held-out query contexts with hyperparameters frozen; a bandit may update after each selected reward, making this prequential adaptation, not a frozen-model test. Report cumulative relevance reward, average reward, first-result quality and cumulative regret to the best labelled item **inside that same top-m pool**. Report that pool's oracle gap to the full judged list so a narrow action pool cannot hide retrieval/ranking mistakes. Shuffled ESCI queries are not a real time series or evidence of adaptation to real-world drift.
2. **Off-policy evaluation of frozen policies:** freeze target policies, normalizers and a reward predictor trained on training feedback. Generate a separate held-out simulated log using an epsilon-greedy supervised logging policy: `mu(a|x)=(1-epsilon)*1[a=base_top]+epsilon/m`, with positive epsilon selected before evaluation. Log the exact selected-action probability and full eligible action set. Do not reuse adaptive-policy curves as fixed-policy evaluation. Compare IPS, SNIPS and doubly robust estimates with the full-label simulator value.

For a frozen target policy pi, weights are `w=pi(a|x)/mu(a|x)`. IPS is `mean(w*r)`; SNIPS is `sum(w*r)/sum(w)` when the denominator is nonzero. DR is `mean(sum_a pi(a|x)*qhat(x,a) + w*(r-qhat(x,a_logged)))`. Reuse a frozen clipped linear mean reward predictor from training feedback for qhat; the UCB exploration bonus is not a reward prediction. The [doubly robust paper](https://arxiv.org/abs/1103.4601) supplies the estimator rationale, not a guarantee for arbitrary missing-support logs.

Validate propensities, probability sums and action support. Report effective sample size `(sum(w))^2/sum(w^2)`, maximum weight, estimator intervals and disagreement with known simulator values. If clipping is explored, report unclipped results and clipping bias separately. Missing support or a zero SNIPS denominator makes the corresponding estimate unsupported/undefined, not zero. Evaluation events must be disjoint from policy/reward-model fitting. Group uncertainty by query; repeated seeds/contexts are not independent new shoppers.

These experiments establish algorithm and estimator behavior **under label-derived simulation assumptions**. ESCI supplies neither logged human exposures nor real feedback propensities. Genuine online lift, personalization and conversion improvement remain untested. If the bandit underperforms, retain supervised serving and explain why; the negative study still fulfills the research goal.

### Future real feedback contract

Design a small local schema for `decision_id`, scoped catalogue/product IDs, feature/model/policy versions, eligible action IDs, selected ID, selected propensity, presentation acknowledgement, event time, reward source, reward window and feedback status. Do not persist raw speech, credentials or unnecessary raw query text. Use redacted feature snapshots only if needed for replay, with an explicit retention setting.

Deduplicate events; distinguish proposed results from confirmed exposures. Missing or expired feedback is not automatically a negative reward. A click is not a purchase, and a purchase is not a direct relevance label. Any real reward definition needs its own observation window and bias analysis. Use local JSONL/Parquet for the course study; real-traffic logging, exploration and scheduled model updates need separate authorization and a supported host.

## 8. Reusable package and integration contract

Build an in-process Python library first, with a CLI that can read candidate JSON and write ranked JSON. This is enough to demonstrate use by multiple applications without a new service stack.

**Proposed call:** `rank(query, candidates, request_id, catalogue_revision) -> RankResult`.

- Query: a nonempty bounded string. Candidates: at most 100 distinct IDs with bounded title/body/brand fields and optional opaque revision metadata. Keep product identity separate from feature text. Request limits and text truncation must be documented and tested.
- Output: all input IDs exactly once, model/feature version, ranking scores, request/revision identity, elapsed time and explicit status. Scores cannot replace authoritative product fields or be compared across unrelated queries as probabilities.
- Empty candidates return an empty success; malformed IDs, duplicates and invalid types return validation errors. Internal/model-unavailable failures may return the original valid order with an explicit `fallback` status and reason. Never fabricate learned scores for a fallback.
- When the host deadline expires or a request is cancelled, the host discards the late response and retains its own order. Never render a late result from an old revision as the active selection list.
- Load only trusted local artifacts with a manifest of feature schema, encoder generation, training/split/config identifiers and dependency versions. Prefer native LightGBM/JSON/NumPy artifacts where practical; do not unpickle untrusted uploads. Model loading and inference do not trigger network downloads.

### Two concrete consumers

1. **Generic catalogue consumer:** CLI/in-process example using a real held-out ESCI query and candidates, explicitly labelled as benchmark data rather than a live merchant. Demonstrate the same serialized contract with a second caller shape, not a second model implementation.
2. **VoiceCart adapter design:** map a post-eligibility discovery list to candidate text, call the library, validate the returned permutation and reconstruct results from original authoritative DTOs. Preserve exact/structured routes, immutable IDs, hard constraints, ranking tiers, source coverage and the separately scoped lowest-price role. Keep response/list/selection/cart handling in the host. Inspect actual host source later before choosing a hook; no live adapter is claimed from documents alone.

This establishes an integration path, not verified support for Shopify or every catalogue. One real host integration is optional after standalone checks; no sibling checkout is modified under this planning task.

## 9. Dependencies, compute and complexity budget

| Tool | Justification |
|---|---|
| Python, NumPy, pandas, PyArrow | Real data joins, feature arrays and Parquet artifacts. |
| scikit-learn | TF-IDF, scaling, logistic regression and classification diagnostics. |
| LightGBM | One CPU-oriented graded ranking model. |
| sentence-transformers and its runtime | One frozen semantic encoder, introduced after lexical smoke tests. |
| Matplotlib and pytest | Report plots and behavior/experiment-integrity tests. |

Use a project-local environment and lock resolved versions after checking Windows support. Set thread/resource limits. Keep training and feature code in modules, with one thin notebook for explanation. Plain config files and per-run JSON/Parquet artifacts are sufficient; add no experiment server or model registry service. NumPy/scikit-learn are sufficient for the small bandit study; Vowpal Wabbit and dedicated RL frameworks are reference options, not dependencies.

Proposed layout, created only when implementation begins:

```text
AGENTS.md                 implementation rules and stage gates
PROJECT_PLAN.md           canonical design and evaluation contract
README.md                 current status and usage entry point
pyproject.toml            package, dependency groups, commands
configs/                  small smoke/full experiment configurations
src/product_ranker/       data, features, training, metrics, ranking, bandits, CLI
tests/                    integrity, metrics, policy and contract checks
examples/                 one generic consumer and host adapter specification
notebooks/                one presentation notebook
data/                     ignored local source/derived data
artifacts/                ignored trusted models/caches/run outputs
reports/                  selected aggregate results and final report
```

No database, vector service, web application, agent framework, Kafka, Kubernetes, feature store, distributed training or cloud account is needed for this project. No paid training is assumed. A candidate encoder that exceeds the measured resource budget can be deferred with an explicit reduced-scope note; do not pretend the full semantic comparison ran.

## 10. Staged delivery and acceptance

The initial estimates below were for one student before implementation. On 14 November the owner reported roughly one week remaining and preferred local training; possible access to a friend's RTX 4080 is not locally verified hardware. Current priority is dependency/data access, a real small CPU run, frozen comparisons and bandit evidence, then report/interview refresh. Optional GPU fine-tuning is deferred. Stage completion requires executed evidence, not elapsed time or source presence.

| Stage | Approximate effort | Reviewable deliverable and exit check |
|---|---|---|
| 0. Freeze experiment and environment | 1-2 days | Inspect hardware/course constraints and exact source terms; pin data/split/metric design, create isolated environment, check small real-data path. No new features. |
| 1. Data integrity and lexical baseline | 2-3 days | Reproducible joins and grouped split manifest; leakage/exclusion report; TF-IDF ordering and logistic baseline; tested metrics. |
| 2. Semantic features and graded ranker | 3-5 days | One frozen encoder, LambdaMART, validation-only selection and required ablations. Save configs/artifacts and validation predictions. First two-week milestone can end here. |
| 3. Frozen offline study | 2-3 days | One held-out comparison, query-bootstrap intervals, error analysis and measured resource/latency table. Select default on evidence. |
| 4. Bandit and counterfactual study | 4-6 days | Chosen-feedback simulator, static/epsilon-greedy/LinUCB comparison, separate frozen-policy IPS/SNIPS/DR study and uncertainty/support checks. |
| 5. Package and final evidence | 2-4 days | CLI/library conformance, generic real-data example, VoiceCart adapter specification, reproducible report/notebook and demonstrated cold/warm fallback behavior. |

Within the current week, prioritize the real-data smoke and scientific checks, then freeze the bounded ranking/bandit comparison and document limitations. If environment/data access remains blocked, report the implementation as partial rather than completed empirical work. Full completion requires stages 0-5, including the bandit research module; live feedback and live VoiceCart integration are not required.

### Required tests

- Data: composite-key join, duplicate/conflicting labels, whole-query sampling and cross-split query checks; fit-time transformations never consume held-out rows.
- Metrics: hand-calculated graded DCG/NDCG, zero gains, short lists, ties and no-positive binary queries; verify gains are applied once.
- Ranking: contiguous group alignment, finite features/scores, missing text behavior, train/serve feature identity, cached encoder-generation mismatch rejection.
- Bandits: action-set membership, chosen-feedback-only updates, deterministic replay/seeds, nonzero logging support, exact tie-aware propensity calculation and estimator checks against a tiny known oracle. Labelled synthetic unit fixtures are allowed for these mathematical tests, not experimental results.
- Contract: ID permutation, duplicates/limits, immutable original product records, explicit fallback without fake scores and host rejection of stale/cancelled results.

Use a tiny real ESCI subset for an executable end-to-end smoke test. Record exact commands and outcomes. Broader checks follow meaningful behavior changes. The 14 November implementation request authorizes bounded local training when dependencies/data are available, but does not authorize modifying VoiceCart, paid services or real-user exploration.

### Evidence to retain

Each experiment saves source/split/config hashes, seed, environment versions, trained artifacts or their digests, per-query predictions, metrics, timing samples, exclusions and errors. The final report includes a model comparison, ablations, representative failures, simulation assumptions, policy-estimator comparison and model/data cards. Package a clean reproduction workflow rather than screenshots of invented results.

## 11. Promotion rules and optional depth

Use the simplest validated model that meets the measured quality/resource tradeoff. Promote the ranker over the strongest baseline only when paired held-out evidence and the intended top-result metrics support it; report ambiguous intervals as inconclusive. Keep a worse ranker as a documented experiment, not the default. No fixed accuracy/lift/latency target is asserted before measurement.

Optional depth has a gate:

- **One compact cross-encoder experiment:** only if error analysis shows unresolved query-product interactions, the full core pipeline is reproducible and the available compute/deadline can support a fair comparison. Frozen evaluation first; fine-tuning needs a separate training budget and held-out protocol. No ensemble/model zoo.
- **Real host judgments:** only after an authorized catalogue and annotation protocol exist. Use them to measure domain shift and host-order comparisons rather than treating ESCI as proof of production benefit.
- **HTTP wrapper or real feedback:** only when an actual consumer requires it. Keep the Python core unchanged and add authentication, bounded requests and exposure semantics appropriate to that consumer.

Do not add collaborative filtering, GNNs, user embeddings, multi-agent recommenders, full-session RL, multiobjective revenue optimization or complementary-item generation without a new data-supported problem statement. None is needed to answer the current research questions.

## 12. Academic and resume value

The depth comes from comparing pointwise classification with graded ranking, matching evaluation to candidate lists, preventing query leakage, quantifying semantic feature value, handling partial feedback, measuring off-policy estimation error and keeping an integration boundary honest.

After implementation, a defensible project description would be: "Built a reusable product reranking library with lexical/semantic features and LambdaMART; evaluated query-group generalization and relevance-feedback contextual bandits with counterfactual estimators." Add dataset size, measured quality and latency only from actual runs. Describe the RL result as simulated unless real randomized feedback was collected. Never claim customer lift, production adoption or an implemented VoiceCart integration from this plan.

## 13. Source migration and retained integration facts

The supplied `README.md`, `ARCHITECTURE.md`, `API.md`, `MERCHANT_SDK.md` and `VOICECART_FINAL_AUDIT_AND_PLAN.md` described the host application. Their reusable facts have been distilled into this plan: authoritative eligibility before ranking, a qualified-ID permutation, provider-independent candidate inputs, separate price claims and no model-owned actions. Those are documentary facts about the supplied host context; no host runtime/source verification was performed here.

The old `VoiceCart_ML_Project_Plan.md` supplied the original ESCI, TF-IDF, binary-baseline and leakage-aware experiment direction. This document replaces it and records the deliberate scope changes in section 2. The host-only context files are removed from this independent project; its README is rewritten. Application audits, speech stacks, cart repair sprints and merchant deployment plans do not become this project's backlog.

## 14. Primary references

- [ESCI dataset repository and schema](https://github.com/amazon-science/esci-data) - download/layout and split fields; verify the exact acquired revision during implementation.
- [Shopping Queries Dataset paper](https://arxiv.org/html/2206.06588v1) - graded relevance, ranking task and gain values.
- [LightGBM ranking parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html#label_gain) - integer labels and explicit gains.
- [Sentence Transformers similarity documentation](https://sbert.net/docs/sentence_transformer/usage/semantic_textual_similarity.html) and [candidate encoder card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) - frozen similarity features.
- [A Contextual-Bandit Approach to Personalized News Article Recommendation](https://arxiv.org/abs/1003.0146) - LinUCB and partial-feedback recommendation.
- [Doubly Robust Policy Evaluation and Learning](https://arxiv.org/abs/1103.4601) - off-policy estimator foundation.
- [Vowpal Wabbit contextual-bandit tutorial](https://vowpalwabbit.org/docs/vowpal_wabbit/python/latest/tutorials/python_Contextual_bandits_and_Vowpal_Wabbit.html) - context/action/reward/propensity concepts; no dependency on its runtime is required.

References were consulted for this planning revision. They support mechanisms and benchmark definitions, not this project's unmeasured outcomes.
