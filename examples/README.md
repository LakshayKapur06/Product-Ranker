# Two consumer boundaries

## Generic catalogue caller using real benchmark data

To rerun the demo with the trained CPU bundle, choose fresh output filenames:

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m product_ranker example --prepared data/prepared-esci-cpu --output data/benchmark-request.json
.\.venv\Scripts\python.exe -m product_ranker rank --input data/benchmark-request.json --model artifacts/esci-cpu/bundle --output data/ranked-benchmark.json
```

The `example` command exports one held-out ESCI query and its judged candidates.
Its request ID identifies it as benchmark data. Use the response to check that a
consumer can reorder the original records without changing their identities.
The local run saved the request and response as `demo-request.json` and
`demo-response.json` under `artifacts/esci-cpu/`.

## Host-owned records and a future VoiceCart adapter

`integration.apply_result(original_records, result, request_id=..., catalogue_revision=...)`
accepts original dict records with opaque host fields and validates the result's
identity/permutation before reordering those same objects. A host can independently
call the ranker for each mandatory ranking tier. Do not send secrets or unnecessary
customer data in product text.

A VoiceCart adapter would call this after discovery eligibility, then preserve its
separate exact/structured route, source-coverage and lowest-price roles. Price, stock,
offer revalidation, list acknowledgements, cart and receipts remain with VoiceCart.
Its actual checkout was neither inspected nor modified in this task. This is a
documented integration target plus a generic tested helper, not a live adapter.
