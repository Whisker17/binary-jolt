"""Run one fast proof suite and record the outcome of each manifest selection."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import TextIO

from epoch_stale import (
    REPO_ROOT, STALE_LIST, ProofSelection, TestIdentity, discover, filter_selection,
    normalize_features, proof_selections, validated_rows,
)
from proof_test_results import report_results


def cargo_args(selection: ProofSelection) -> list[str]:
    args = ["--locked", "-p", selection.package, "--features", selection.features, *selection.targets]
    if selection.package == "binary-jolt-prover":
        args += ["--config", "profile.test.package.binary-jolt-prover.opt-level=1"]
    return args


def build_all() -> int:
    """Build the test binaries of every suite, so that one saved cache holds all their dependencies.

    Cargo resolves features per package graph, so each suite's packages compile some
    dependencies with feature sets that no other suite builds.
    """
    for args in dict.fromkeys(tuple(cargo_args(selection)) for selection in proof_selections()):
        subprocess.run(["cargo", "nextest", "list", *args, "--list-type", "binaries-only"],
                       stdout=subprocess.DEVNULL, check=True)
    return 0


def run_selection(selection: ProofSelection, rows: dict[TestIdentity, dict] | None,
                  directory: Path, index: int, receipts: TextIO, summary: TextIO) -> bool:
    args = cargo_args(selection)
    original = selection.filter
    expression = original
    expected = None
    matches = {}
    valid = True
    listing = directory.parent / f"{selection.suite}-listing.json"
    try:
        with listing.open("w", encoding="utf-8") as output:
            subprocess.run(["cargo", "nextest", "list", *args, "--profile", "proof-ci",
                            "-E", original, "--message-format", "json"], stdout=output, check=True)
        _, selected = discover(listing, normalize_features(selection.features))
        expected = {(binary_id, identity.test) for identity, binary_id in selected}
    except (subprocess.CalledProcessError, AttributeError, KeyError, OSError, TypeError, ValueError) as error:
        print(f"Discovery failed for `{original}`. Running the original selection. {error}\n", file=summary)
        valid = False
    else:
        if rows is not None:
            try:
                expression, matches = filter_selection(original, selected, rows)
                expected -= {(binary_id, identity.test) for identity, binary_id in matches.items()}
            except (OSError, ValueError) as error:
                print(f"Filtering failed for `{original}`. Running the original selection. {error}\n", file=summary)
                valid = False

    raw_junit = REPO_ROOT / "target/nextest/proof-ci/junit.xml"
    report = directory / f"selection-{index}.xml"
    no_tests = "pass" if expression == "none()" else "fail"
    print(f"Original: {original}\nRunning:  {expression}", flush=True)
    exit_code = None
    evidence = False
    try:
        report.unlink(missing_ok=True)
        raw_junit.unlink(missing_ok=True)
        exit_code = subprocess.run(["cargo", "nextest", "run", *args, "--profile", "proof-ci",
                                    f"--no-tests={no_tests}", "-E", expression]).returncode
        outcome = "passed" if exit_code == 0 else f"failed (exit {exit_code})"
        print(f"Nextest `{expression}` {outcome}.\n", file=summary)
        if raw_junit.exists():
            shutil.move(raw_junit, report)
        evidence = report_results(report, expected, summary)
    except OSError as error:
        print(f"Could not execute or collect results for `{expression}`: {error}\n", file=summary)
    receipt = {"selection": selection._asdict(), "nextest_exit": exit_code, "executed_filter": expression,
               "junit": report.name if report.exists() else None,
               "excluded": [[*identity, binary_id] for identity, binary_id in matches.items()]}
    print(json.dumps(receipt), file=receipts, flush=True)
    return valid and exit_code == 0 and evidence


def main(suite: str) -> int:
    selections = [selection for selection in proof_selections() if selection.suite == suite]
    if not selections:
        sys.exit(f"No proof selections for suite {suite!r}")
    directory = Path(os.environ["RUNNER_TEMP"]) / "proof-results" / suite
    directory.mkdir(parents=True, exist_ok=True)
    passed = True
    with (
        (directory / "receipts.jsonl").open("w", encoding="utf-8") as receipts,
        Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8", buffering=1) as summary,
    ):
        try:
            if "BASE_REF" in os.environ or os.environ.get("CI"):
                base_ref = os.environ["BASE_REF"]
            else:
                base_ref = subprocess.check_output(
                    ["gh", "pr", "view", "--json", "baseRefName", "--jq", ".baseRefName"],
                    cwd=REPO_ROOT, text=True,
                ).strip()
                if not base_ref:
                    raise ValueError("set BASE_REF to the target branch for this local run")
            rows = validated_rows(STALE_LIST, base_ref, os.environ.get("GITHUB_HEAD_REF", ""))
        except (AttributeError, KeyError, OSError, subprocess.CalledProcessError, TypeError, ValueError) as error:
            print(f"epoch-stale: {error}", file=sys.stderr)
            print(f"Stale-list validation failed. This suite runs the original selections. {error}\n", file=summary)
            rows = None
            passed = False
        for index, selection in enumerate(selections, 1):
            if not run_selection(selection, rows, directory, index, receipts, summary):
                passed = False
    return int(not passed)


if __name__ == "__main__":
    sys.exit(build_all() if sys.argv[1] == "--build-all" else main(sys.argv[1]))
