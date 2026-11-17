"""Run known local checks and record what they actually reported.

This is a developer tool, not model training. It runs tests, code-style checks,
a source-security scanner, package checks/building, and command help. It keeps
their output and exit numbers in local files; a failed check stays visible.

check_documents also checks local Markdown links and notebook code syntax.
main runs everything. __name__ at the bottom ensures importing this file does
not automatically start those jobs. Real-data model results need a separate run.
"""

import ast
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

# __file__ is this script path. resolve makes it absolute. parents[0] is
# scripts/, parents[1] is the project folder. This keeps checks in this project
# even if the terminal started in another folder.
ROOT = Path(__file__).resolve().parents[1]


def check_documents():
    """Check documentation links and notebook Python syntax without running cells.

    Look only in the named project folders. Check local links exist; skip external
    web links instead of visiting them. Also check balanced code fences and
    unreadable
    replacement characters. Notebook code is parsed (checked as Python), not
    executed.

    Return counts/status; raise an error if something fails. This check expects the
    notebook still to have no claimed execution results. It does not verify ML
    quality.
    """

    # Step 1: build file paths under ROOT. / on a Path joins path parts; it is
    # not numeric division here. Avoid scanning installed packages or caches.
    files = [ROOT / name for name in ("README.md", "PROJECT_PLAN.md")]
    if (ROOT / "AGENTS.md").is_file():
        files.append(ROOT / "AGENTS.md")
    for directory in ("docs", "reports", "security", "examples", "interview-preparation"):
        files.extend((ROOT / directory).rglob("*.md"))
    links = 0
    for path in files:
        content = path.read_text(encoding="utf-8-sig")
        if len(re.findall(r"(?m)^```", content)) % 2 or "\ufffd" in content:
            raise ValueError(f"invalid Markdown/text: {path.name}")
        # Step 2: find ordinary Markdown links such as [name](path). For local
        # links, resolve the path relative to the document folder. A # suffix names a
        # section; this check verifies the file, not that section heading.
        for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)", content):
            if target.startswith(("https://", "http://", "#", "mailto:")):
                continue
            if not (path.parent / target.split("#", 1)[0]).exists():
                raise ValueError(f"broken local link: {path.name}: {target}")
            links += 1
    cells = 0
    for notebook in (ROOT / "notebooks").glob("*.ipynb"):
        for cell in json.loads(notebook.read_text(encoding="utf-8"))["cells"]:
            if cell["cell_type"] == "code":
                # Step 3: notebook source is a list of strings. Join them into code and
                # parse it WITHOUT running it. This checks Python syntax, not numerical
                # results.
                ast.parse("".join(cell["source"]))
                if cell["outputs"] or cell["execution_count"] is not None:
                    raise ValueError("unverified notebook execution output")
                cells += 1
    return {"status": "passed", "local_links": links, "notebook_code_cells_parsed": cells}


def main():
    """Run the fixed checks, save their evidence, and return the check status.

    Use the same Python interpreter for every child process. Save real output/exit
    numbers even for failed jobs. Each child can run at most 120 seconds.
    The command lists below are fixed; they are not arbitrary commands from users.

    Write/refresh .local/verification outputs and reports/verification.json. The
    wheel
    build makes a Python package file, not a trained model. Tests/build success does
    not mean real scientific experiments have run. Scanner warnings need source
    review;
    their actual exit is recorded even though main excludes it from its final
    status.
    """

    local = ROOT / ".local" / "verification"
    reports = ROOT / "reports"
    local.mkdir(parents=True, exist_ok=True)
    reports.mkdir(exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    # Step 1: each value is a LIST of command arguments. subprocess runs it
    # directly rather than handing a text command to a shell. The package build
    # disables downloads and uses local build tools.
    commands = {
        "tests": ["-m", "pytest", "tests", "-q", "--junitxml=.local/verification/pytest.xml"],
        "lint": ["-m", "ruff", "check", "src", "tests", "scripts"],
        "format": ["-m", "ruff", "format", "--check", "src", "tests", "scripts"],
        "security_scan": [
            "-m",
            "bandit",
            "-r",
            "src",
            "-f",
            "json",
            "-o",
            ".local/verification/bandit.json",
        ],
        "dependency_consistency": ["-m", "pip", "check"],
        "wheel_build": [
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--no-index",
            "--cache-dir",
            ".local/pip-cache",
            ".",
            "--wheel-dir",
            ".local/dist",
        ],
        "cli_help": ["-m", "product_ranker", "--help"],
    }
    result = {
        "date": datetime.now(UTC).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "checks": {},
    }
    # Step 2: sys.executable is the Python running THIS script. capture_output
    # saves printed text; check=False lets later checks run even after an error.
    # A subprocess is simply another program started by this one.
    for name, args in commands.items():
        completed = subprocess.run(
            [sys.executable, *args],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=120,
            check=False,
        )
        (local / f"{name}.txt").write_text(completed.stdout + completed.stderr, encoding="utf-8")
        result["checks"][name] = {
            "command": [sys.executable, *args],
            "exit_code": completed.returncode,
            "output": f".local/verification/{name}.txt",
        }
    # Step 3: installed package names can differ from import names, for example
    # scikit-learn imports as sklearn. Check availability without constructing models.
    required = {
        "numpy": "numpy",
        "pandas": "pandas",
        "pyarrow": "pyarrow",
        "sklearn": "scikit-learn",
        "lightgbm": "lightgbm",
        "sentence_transformers": "sentence-transformers",
    }
    result["scientific_dependencies"] = {
        distribution: importlib.metadata.version(distribution)
        if importlib.util.find_spec(module)
        else None
        for module, distribution in required.items()
    }
    result["tool_versions"] = {
        n: importlib.metadata.version(n) for n in ("pytest", "ruff", "bandit", "pip", "setuptools")
    }
    # Step 4: * expands each found-file list into this combined list. Compute
    # file fingerprints so the report identifies the exact source checked, even
    # when the folder has no Git commit.
    authored = [
        *ROOT.glob("src/**/*.py"),
        *ROOT.glob("tests/**/*.py"),
        *ROOT.glob("scripts/**/*.py"),
        *ROOT.glob("configs/*.json"),
        *ROOT.glob("notebooks/*.ipynb"),
        ROOT / "pyproject.toml",
    ]
    result["source_sha256"] = {
        str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(authored)
    }
    result["real_experiments"] = "not run by this verifier; inspect experiment manifests separately"
    result["default_data_files_present"] = {
        name: (ROOT / "data" / "raw" / name).is_file()
        for name in (
            "shopping_queries_dataset_examples.parquet",
            "shopping_queries_dataset_products.parquet",
        )
    }
    # Step 5: add document checks, while keeping real-experiment acceptance
    # separate. A wheel or a test pass does not establish recommendation quality.
    result["documentation"] = check_documents()
    result["empirical_acceptance"] = (
        "incomplete: real experiments and scientific runtime checks must run separately"
    )
    (reports / "verification.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "checks": {n: v["exit_code"] for n, v in result["checks"].items()},
                "scientific_dependencies": result["scientific_dependencies"],
            },
            indent=2,
        )
    )
    # Step 6: any(...) is True if any included check failed; int changes
    # True/False to 1/0 for a terminal exit status. The scanner exit is separately
    # recorded for review, not presented as a clean scan.
    return int(
        any(v["exit_code"] != 0 for n, v in result["checks"].items() if n != "security_scan")
    )


# Python sets __name__ to "__main__" when running this file directly.
# When imported, its name is different, so the verification jobs do not start.
if __name__ == "__main__":
    raise SystemExit(main())
