# Runtime architecture

```mermaid
flowchart TD
    JSON[Bounded local JSON request] --> CLI[cli.main]
    CLI --> Contract[contracts.rank validation]
    CLI --> Bundle[artifacts.BundleScorer]
    Bundle --> Features[features.Features]
    Features --> Models[models.predict]
    Models --> Contract
    Contract --> Result[Same IDs in ranked or fallback order]
    Result --> Host[integration.apply_result]
    Host --> Records[Original host-owned records]
    Files[Local official ESCI Parquet] --> Prep[data.load_esci / prepare_rows]
    Prep --> Splits[Prepared splits plus hashes]
    Splits --> Runner[experiment.run]
    Runner --> Train[Feature fitting and validation selection]
    Train --> Heldout[Held-out comparison]
    Train --> Study[study.run_bandit_study]
    Study --> OPE[bandits.estimate_policy]
    Heldout --> Artifacts[Native/JSON bundle and experiment files]
    OPE --> Artifacts
```

The source has two distinct lifecycles. Serving validates one request, optionally
loads a trusted local bundle and returns an ID permutation. Research consumes
local dataset files, fits features/models on training data, selects on validation,
then records held-out outputs. Serving does not mutate a policy or collect feedback.

The optional encoder is constructed with local-files-only loading, disabled remote
code and CPU selection. Its files are hashed as an encoder generation. No model or
dataset download command is part of the package. NumPy/ML imports are deferred so
contract validation, metrics, OPE and fallback can run without those dependencies.

State ownership: `Features` owns a train-fitted vocabulary and optional bounded
embedding cache; a `LinearBandit` owns A and b; the research runner owns per-run
output. The host owns eligibility, group priorities, request cancellation and all
commerce records/actions. There is no concurrency service or durable customer state.

The diagram is a verified static map. Scientific paths still require runtime
verification; see [validation](../../reports/VALIDATION.md).
