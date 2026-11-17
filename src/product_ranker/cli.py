"""Handle commands typed in a terminal. CLI means command-line interface.

__main__.py calls main() here. The first command word selects the job:
rank orders one product list; prepare checks/saves dataset splits; run trains
and evaluates; example exports a real saved test query; ope checks a fixed
selection rule from saved decisions.

Read the rank branch first, then contracts.py. For training, follow prepare/run
to experiment.py. Arguments such as --input name local files; no command here
downloads a dataset or model. Errors are reported without raw private inputs.
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .artifacts import BundleScorer, read_json, write_json
from .contracts import Candidate, rank
from .data import ESCIPointerError


def main(argv=None) -> int:
    """Read command options, do the chosen job, and return a status number.

    argv can be a list such as ["rank","--input","request.json"] for tests.
    With argv=None, argparse reads the terminal arguments instead. argparse is
    Python's tool for handling options/help and missing required arguments.

    On success return 0, including an explicitly labelled original-order fallback.
    On a handled input/file/dependency error, print an error to stderr and return 2.
    Help/incorrect command usage is handled separately by argparse itself.

    Some commands read/write files or train models, as their names indicate. This
    function does not download data, deploy a model, or change a shopping cart.
    """

    # Step 1: describe allowed commands and options. The parser object checks
    # them before the selected job starts.
    parser = argparse.ArgumentParser(description="Local product ranking; no network requests")
    commands = parser.add_subparsers(dest="command", required=True)
    ranking = commands.add_parser(
        "rank", help="rank a bounded JSON request using a trusted local bundle"
    )
    # This option is mandatory. type=Path turns its text into a file-path object.
    # Other options below can be omitted if required=True is not set.
    ranking.add_argument("--input", type=Path, required=True)
    # No --model is allowed: valid products then keep original order with no
    # scores. --semantic-path optionally supplies a matching local text encoder.
    ranking.add_argument("--model", type=Path)
    ranking.add_argument("--semantic-path")
    ranking.add_argument("--output", type=Path)
    # Both research commands need settings and a NEW output folder. prepare
    # reads source files; run reads already prepared files. action="store_true"
    # means --no-bandits is a flag: present -> True, absent -> False.
    for name in ("prepare", "run"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, default=Path("configs/smoke.json"))
        command.add_argument("--output", type=Path, required=True)
        if name == "prepare":
            command.add_argument("--data-dir", type=Path, required=True)
        else:
            command.add_argument("--prepared", type=Path, required=True)
            command.add_argument(
                "--no-bandits", action="store_true", help="explicit reduced-scope offline run"
            )
    example = commands.add_parser(
        "example", help="export one real prepared test query, not a fake merchant"
    )
    example.add_argument("--prepared", type=Path, required=True)
    example.add_argument("--output", type=Path, required=True)
    timing = commands.add_parser(
        "benchmark", help="measure ranking on prepared held-out product text"
    )
    timing.add_argument("--prepared", type=Path, required=True)
    timing.add_argument("--model", type=Path, required=True)
    timing.add_argument("--semantic-path")
    timing.add_argument("--repeats", type=int, default=30)
    timing.add_argument("--output", type=Path, required=True)
    ope = commands.add_parser("ope", help="evaluate a supplied frozen-policy log")
    ope.add_argument("--input", type=Path, required=True)
    ope.add_argument("--output", type=Path)
    # Step 2: parse once. The result stores options as fields, such as args.input.
    # The try block handles errors doing the job, not argparse help/usage exits.
    args = parser.parse_args(argv)
    try:
        if args.command == "rank":
            # RANK: read at most 1 MiB of JSON, then require exactly the allowed fields.
            # A JSON object becomes a Python dictionary; its candidates array becomes a
            # list.
            request = read_json(args.input, limit=1024 * 1024)
            required = {"query", "candidates", "request_id", "catalogue_revision"}
            if (
                not isinstance(request, dict)
                or set(request) != required
                or not isinstance(request["candidates"], list)
                or len(request["candidates"]) > 100
            ):
                raise ValueError("invalid request schema")
            # This list comprehension means "make a Candidate from each dictionary c".
            # Candidate checks its fields; price/stock are deliberately not accepted
            # here.
            candidates = [Candidate.from_dict(c) for c in request["candidates"]]
            # Check the query, IDs and candidates BEFORE loading files or ML packages.
            # With no scorer, this also creates the correct answer for empty
            # lists/fallback.
            validated = rank(
                request["query"], candidates, request["request_id"], request["catalogue_revision"]
            )
            scorer = None
            # Only try loading when a model path AND some products were supplied.
            # If loading fails, keep scorer=None and use the checked original-order
            # answer.
            if args.model and candidates:
                try:
                    scorer = BundleScorer(args.model, semantic_path=args.semantic_path)
                except (OSError, ValueError, KeyError, TypeError, ImportError):
                    scorer = None
            # This is a long conditional expression: use the scored answer IF a scorer
            # loaded, ELSE use the checked answer above. to_dict turns an answer object
            # into ordinary dictionary data for writing/printing.
            result = (
                rank(
                    request["query"],
                    candidates,
                    request["request_id"],
                    request["catalogue_revision"],
                    scorer,
                ).to_dict()
                if scorer
                else validated.to_dict()
            )
        # PREPARE/RUN: import only what this job needs, check the settings, and
        # call the matching function in experiment.py. bandits=not args.no_bandits
        # reverses the skip flag: requesting --no-bandits sets bandits=False.
        elif args.command in {"prepare", "run"}:
            from .experiment import load_config, prepare, run

            config = load_config(args.config)
            result = (
                prepare(args.data_dir, args.output, config)
                if args.command == "prepare"
                else run(args.prepared, args.output, config, bandits=not args.no_bandits)
            )
        # EXAMPLE: take one real query group from saved test rows, including its
        # products. Label it as benchmark data, not as current stock from a real shop.
        elif args.command == "example":
            from .experiment import read_prepared_split
            from .features import row_pair

            manifest = read_json(args.prepared / "manifest.json")
            rows = read_prepared_split(args.prepared, manifest, "test")
            group = rows[0]["group"]
            selected = [r for r in rows if r["group"] == group]
            if len(selected) > 100:
                raise ValueError("example exceeds serving candidate limit")
            result = {
                "query": selected[0]["query"],
                "request_id": "esci-benchmark-example",
                "catalogue_revision": manifest["prepared_hashes"]["test"],
                "candidates": [asdict(row_pair(r)[1]) for r in selected],
            }
        elif args.command == "benchmark":
            from .benchmark import benchmark

            result = benchmark(
                args.prepared, args.model, semantic_path=args.semantic_path, repeats=args.repeats
            )
        else:
            from .bandits import LoggedDecision, estimate_policy

            # OPE: this is the remaining allowed command. **event expands each saved
            # dictionary into named LoggedDecision fields. estimate_policy then checks
            # probabilities and calculates the fixed-rule estimates.
            raw = read_json(args.input, limit=1024 * 1024)
            if not isinstance(raw, list) or len(raw) > 10000:
                raise ValueError("invalid decision log")
            result = estimate_policy([LoggedDecision(**event) for event in raw])
        # Step 3: write one new JSON file when requested; otherwise print the result.
        # getattr gets a field, using None if absent. prepare/run already wrote their
        # own folders, so here we only print their summaries.
        if getattr(args, "output", None) is not None and args.command not in {"prepare", "run"}:
            write_json(args.output, result)
        else:
            print(json.dumps(result, allow_nan=False))
        return 0
    # Step 4: a missing Python package gets a specific helpful error.
    # stderr is the error-output stream; normal JSON results use stdout.
    except ESCIPointerError:
        print(
            json.dumps(
                {
                    "error": "esci_lfs_pointer",
                    "hint": "Download the Parquet data with scripts/fetch-esci.ps1, then use --data-dir data/raw.",
                }
            ),
            file=sys.stderr,
        )
    except ModuleNotFoundError:
        print(
            json.dumps(
                {
                    "error": "dependency_missing",
                    "hint": "Install project dependencies in the project environment; see README.",
                }
            ),
            file=sys.stderr,
        )
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, RecursionError):
        print(
            json.dumps(
                {
                    "error": "operation_failed",
                    "hint": "Check bounded input schema, new output path, local data and trusted artifact compatibility.",
                }
            ),
            file=sys.stderr,
        )
    # After a handled error, return nonzero so the terminal can detect failure.
    # The error is not returned as a fake successful model result.
    return 2
