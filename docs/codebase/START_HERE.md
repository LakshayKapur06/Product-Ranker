# Source map and learning path

Updated for the 27 November CPU follow-up. There is no Git commit for this folder.
The [validation record](../../reports/VALIDATION.md) covers local checks. The
[training-size study](../../reports/ESCI_FOLLOWUP.md) traces preparation, fitting,
selection and held-out evaluation.

Read in this order:

1. [Project overview](PROJECT_OVERVIEW.md): current capability and boundaries.
2. [Architecture](SYSTEM_ARCHITECTURE.md): serving versus research workflows.
3. [Directory guide](DIRECTORY_STRUCTURE.md) and [dependencies](DEPENDENCY_MAP.md).
4. [Data flow](DATA_FLOW.md) and [feature walkthroughs](FEATURE_WALKTHROUGHS.md).
5. [Configuration/runbook](CONFIGURATION_GUIDE.md), then the [security review](../../security/SECURITY_REVIEW.md).

The public entry points are `product_ranker.rank` and `python -m product_ranker`.
Importing the package does not download or load a model. Start reading the source
at [contracts.py](../../src/product_ranker/contracts.py), not the training runner.

If Python is new to you, start with that file's short "Python basics" note.
The comments now use plain words and small examples beside unfamiliar syntax:
`self`/`cls`, `**data`, comprehensions, `zip`, `lambda`, array slicing and matrix
multiplication. Read a function's explanation first, then follow its step comments.
For text-to-number calculations, continue to
[features.py](../../src/product_ranker/features.py), which explains the table shapes
and individual operations as they appear.

For a walkthrough inside the code itself, follow
[__main__.py](../../src/product_ranker/__main__.py) ->
[cli.py](../../src/product_ranker/cli.py) ->
[contracts.py](../../src/product_ranker/contracts.py). Each authored Python file
now explains its role and related files; function/class docstrings cover inputs,
outputs and side effects, and block comments walk through the internal stages.
For the ML path, continue through data.py -> features.py -> models.py ->
experiment.py; for feedback/evaluation, read bandits.py and study.py. Tests have
their own fixture/expectation explanations. The notebook and pyproject.toml are
also annotated; JSON configuration keys are explained in
[configs/README.md](../../configs/README.md) because standard JSON cannot contain comments.

No source changes were made in VoiceCart or another application. Training,
semantic encoding and NumPy-based simulation are source-implemented but have not
been executed in this sandbox. The dependency-free core is tested separately.
