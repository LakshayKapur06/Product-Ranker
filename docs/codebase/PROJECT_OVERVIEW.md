# Purpose and current capabilities

Adaptive Product Ranking orders products against a query after a host has supplied
qualified candidates. The research target is graded relevance within that list.
The system cannot recover a product absent from retrieval, prove current inventory
or claim long-term personalization.

| Capability | Current evidence |
|---|---|
| Bounded candidate contract, stable ordering, explicit null-score fallback | Executed unit and CLI checks |
| Apply rankings to original host records; reject stale/cancelled responses | Executed contract regressions |
| Composite-key integrity, duplicate handling, query-text split separation | Executed synthetic integrity fixtures |
| Direct-gain NDCG, short-list precision, MRR, paired bootstrap | Executed hand-computed metric checks |
| IPS, SNIPS, DR, support/ESS checks and ratio bootstrap | Executed known-oracle synthetic checks |
| Parquet loading, TF-IDF/logistic/LambdaMART and adaptive simulation | Executed on official ESCI data. See the [validation record](../../reports/VALIDATION.md). |
| Optional frozen encoder and live host integration | Encoder source path and host contract are documented. Both still need runtime verification. |

This is a local library and CLI. There is no browser UI, database, HTTP service,
authentication layer, managed hosting or production telemetry. These absences are
intentional project boundaries, not implemented service features.

The detailed target remains [PROJECT_PLAN.md](../../PROJECT_PLAN.md). Current
results and reproduction instructions are in the [README](../../README.md).
