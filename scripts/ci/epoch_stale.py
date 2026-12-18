#!/usr/bin/env python3
"""Validate and apply Binary Jolt's temporary GPU fixture exceptions."""

from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import NamedTuple


REPO_ROOT = Path(__file__).resolve().parents[2]
STALE_LIST = REPO_ROOT / "ci" / "epoch-stale.json"
ELIGIBLE_LIST = STALE_LIST.with_name("epoch-stale-eligible.json")
SCHEMA = STALE_LIST.with_suffix(".schema.json")
FEATURE_BRANCH = "feat/binary-jolt"
FEATURE_TRACKING_REF = f"refs/remotes/origin/{FEATURE_BRANCH}"
JSON_TYPES = {"integer": int, "string": str, "boolean": bool}
NEXTEST_ESCAPES = str.maketrans({"\\": r"\\", "/": r"\/", ")": r"\)", ",": r"\,"})


class TestIdentity(NamedTuple):
    package: str
    binary: str
    test: str
    features: str

    def label(self) -> str:
        return f"{self.package} / {self.binary} / {self.test} (features {self.features or 'none'})"


def unique_object(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)


class ProofSelection(NamedTuple):
    suite: str
    package: str
    targets: tuple[str, ...]
    features: str
    filter: str

    @classmethod
    def from_row(cls, row: dict) -> ProofSelection:
        if not isinstance(row, dict) or row.keys() != set(cls._fields):
            raise ValueError(f"invalid proof selection: {row!r}")
        if not isinstance(row["targets"], list) or not all(
            isinstance(arg, str) and arg for arg in row["targets"]
        ) or not all(isinstance(row[key], str) and row[key] for key in ("suite", "package", "filter")):
            raise ValueError(f"invalid arguments in proof selection: {row!r}")
        if not isinstance(row["features"], str):
            raise ValueError(f"invalid features in proof selection: {row!r}")
        return cls(**{**row, "targets": tuple(row["targets"])})


def proof_selections() -> list[ProofSelection]:
    manifest = REPO_ROOT / "ci/proof-selections.json"
    rows = read_json(manifest)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{manifest}: expected a nonempty array of proof selections")
    selections = [ProofSelection.from_row(row) for row in rows]
    if len(set(selections)) != len(selections):
        raise ValueError(f"{manifest}: duplicate proof selection")
    return selections


def normalize_features(features: str) -> str:
    return ",".join(sorted(set(features.split(","))))


def test_identity(row: dict) -> TestIdentity:
    return TestIdentity(
        row["package"], row["binary"], row["test"], normalize_features(row["features"])
    )


def load_rows(path: Path) -> dict[TestIdentity, dict]:
    schema = read_json(SCHEMA)["items"]
    properties = schema["properties"]
    required = set(schema["required"])
    data = read_json(path)
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected an array of stale rows")

    rows = {}
    for index, row in enumerate(data, 1):
        label = f"{path}: row {index}"
        if not isinstance(row, dict):
            raise ValueError(f"{label} must be an object")
        if unknown := row.keys() - properties.keys():
            raise ValueError(f"{label} has unknown keys: {', '.join(sorted(unknown))}")
        if missing := required - row.keys():
            raise ValueError(f"{label} is missing keys: {', '.join(sorted(missing))}")
        for name, value in row.items():
            field = properties[name]
            types = field["type"]
            if isinstance(types, str):
                types = [types]
            if type(value) not in [JSON_TYPES[kind] for kind in types]:
                raise ValueError(f"{label} has invalid {name}: expected {' or '.join(types)}")
            if isinstance(value, str) and not re.fullmatch(field["pattern"], value):
                if name == "test":
                    raise ValueError(f"{label} needs an exact test name without patterns: {value!r}")
                raise ValueError(f"{label} has invalid {name}: {value!r}")
            if type(value) is int and value < field["minimum"]:
                raise ValueError(f"{label} has invalid {name}: {value!r}")
        identity = test_identity(row)
        if identity in rows:
            raise ValueError(f"{label} duplicates stale test {identity.label()}")
        rows[identity] = row
    return rows


def load_eligible(base_ref: str) -> dict[TestIdentity, dict]:
    data = ELIGIBLE_LIST.read_bytes()
    if base_ref.removeprefix("refs/heads/").startswith("epoch/"):
        try:
            merge_base = subprocess.run(
                ["git", "merge-base", "HEAD", FEATURE_TRACKING_REF],
                cwd=REPO_ROOT, capture_output=True, check=True,
            ).stdout.decode("ascii").strip()
            relative_path = ELIGIBLE_LIST.relative_to(REPO_ROOT).as_posix()
            reviewed = subprocess.run(
                ["git", "show", f"{merge_base}:{relative_path}"],
                cwd=REPO_ROOT, capture_output=True, check=True,
            ).stdout
        except subprocess.CalledProcessError as error:
            detail = error.stderr.decode(errors="replace").strip()
            raise ValueError(
                f"cannot read the eligibility inventory at the merge base with {FEATURE_TRACKING_REF}"
                + (f": {detail}" if detail else "")
            ) from error
        if data != reviewed:
            raise ValueError(
                f"{relative_path} differs from the merge base with {FEATURE_BRANCH}. "
                "Change eligibility in a feat PR."
            )

    entries = json.loads(data, object_pairs_hook=unique_object)
    if not isinstance(entries, list):
        raise ValueError(f"{ELIGIBLE_LIST}: expected an array of eligible tests")
    eligible = {}
    fields = {*TestIdentity._fields, "owner"}
    for index, row in enumerate(entries, 1):
        label = f"{ELIGIBLE_LIST}: row {index}"
        if not isinstance(row, dict) or row.keys() != fields | {"artifacts"}:
            raise ValueError(f"{label} needs a test identity, owner and artifacts")
        if any(not isinstance(row[field], str) for field in fields) or not row["owner"]:
            raise ValueError(f"{label} has an invalid test identity or owner")
        artifacts = row["artifacts"]
        if not isinstance(artifacts, dict) or not artifacts or any(
            not artifact or not isinstance(source, str) or not re.fullmatch(r".+:[1-9][0-9]*", source)
            for artifact, source in artifacts.items()
        ):
            raise ValueError(f"{label} needs artifact IDs mapped to loading file:line locations")
        identity = test_identity(row)
        if identity in eligible:
            raise ValueError(f"{label} duplicates eligible test {identity.label()}")
        eligible[identity] = row
    return eligible


def check_eligibility(rows: dict[TestIdentity, dict], base_ref: str) -> None:
    eligible = load_eligible(base_ref)
    for identity, row in rows.items():
        entry = eligible.get(identity)
        if entry is None or row["artifact"] not in entry["artifacts"] or row["owner"] != entry["owner"]:
            raise ValueError(
                f"{identity.label()} is not eligible for artifact {row['artifact']!r} "
                f"with owner {row['owner']!r}"
            )


def check_ref(rows: dict[TestIdentity, dict], base_ref: str, head_ref: str = "") -> None:
    if not rows:
        return
    branch = base_ref.removeprefix("refs/heads/")
    epoch = re.fullmatch(r"epoch/([1-9][0-9]*)", branch)
    if epoch is None:
        if branch == FEATURE_BRANCH and head_ref.removeprefix("refs/heads/").startswith("epoch/"):
            raise ValueError(f"epoch-to-feat PR into {branch} requires an empty stale list")
        raise ValueError(f"{branch} requires an empty stale list")
    for identity, row in rows.items():
        if row["epoch"] != int(epoch[1]):
            raise ValueError(f"{identity.label()} has epoch {row['epoch']}, expected {epoch[1]} for {branch}")


def validated_rows(path: Path, base_ref: str | None, head_ref: str = "") -> dict[TestIdentity, dict]:
    rows = load_rows(path)
    if base_ref is not None:
        check_ref(rows, base_ref, head_ref)
    check_eligibility(rows, base_ref or "")
    return rows


def discover(path: Path, features: str) -> tuple[set[TestIdentity], list[tuple[TestIdentity, str]]]:
    suites = read_json(path)["rust-suites"]
    discovered = set()
    selected = []
    for binary_id, suite in suites.items():
        status = suite["status"]
        if status in ("skipped", "skipped-default-filter"):
            continue
        if status != "listed" or suite["binary-id"] != binary_id:
            raise ValueError(f"{path}: invalid nextest suite {binary_id}")
        for name, case in suite["testcases"].items():
            identity = TestIdentity(suite["package-name"], suite["binary-name"], name, features)
            match = case["filter-match"]["status"]
            if match not in ("matches", "mismatch") or type(case["ignored"]) is not bool:
                raise ValueError(f"{path}: invalid nextest test {binary_id} / {name}")
            discovered.add(identity)
            if match == "matches" and not case["ignored"]:
                selected.append((identity, binary_id))
    return discovered, selected


def report_matches(
    selection: str,
    selected_count: int,
    rows: dict[TestIdentity, dict],
    matches: dict[TestIdentity, str],
) -> None:
    summary = [
        f"### Epoch fixtures for <code>{html.escape(selection)}</code>",
        f"\nNextest discovered {selected_count} matching tests. CI deferred {len(matches)}.\n",
    ]
    for identity, binary_id in matches.items():
        row = rows[identity]
        message = (f"{binary_id} / {identity.test} (features {identity.features or 'none'}). "
                   f"Artifact {row['artifact']}. Owner {row['owner']}. "
                   f"Invalidated by {row['invalidated_by']}. {row['reason']}")
        escaped = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        print(f"::notice title=Epoch fixture deferred::{escaped}", file=sys.stderr)
        summary.append(f"- {html.escape(message)}")

    if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary_path).open("a", encoding="utf-8") as stream:
            print("\n".join(summary), "", sep="\n", file=stream)


def reject_unknown(unknown: set[TestIdentity]) -> None:
    if unknown:
        names = "; ".join(identity.label() for identity in sorted(unknown))
        raise ValueError(f"unknown stale tests with no discovered match: {names}")


def execution_filter(selection: str, matches: dict[TestIdentity, str],
                     rows: dict[TestIdentity, dict], fully_deferred: bool) -> str:
    if fully_deferred:
        if not matches or not all(rows[identity].get("allow_empty_selection", False) for identity in matches):
            raise ValueError(f"exclusion would empty the selection without allow_empty_selection: {selection}")
        return "none()"
    if not matches:
        return selection
    predicates = []
    for identity, binary_id in matches.items():
        binary = binary_id.translate(NEXTEST_ESCAPES)
        test = identity.test.translate(NEXTEST_ESCAPES)
        predicates.append(f"binary_id(={binary}) & test(={test})")
    return f"({selection}) & !({' | '.join(predicates)})"


def filter_selection(selection: str, selected: list[tuple[TestIdentity, str]],
                     rows: dict[TestIdentity, dict]) -> tuple[str, dict[TestIdentity, str]]:
    if not selected:
        raise ValueError(f"original selection has no runnable tests: {selection}")

    matches = {}
    for identity, binary_id in selected:
        if identity not in rows:
            continue
        if identity in matches:
            raise ValueError(f"ambiguous stale test across nextest binaries: {identity.label()}")
        matches[identity] = binary_id

    expression = execution_filter(selection, matches, rows, len(matches) == len(selected))
    report_matches(selection, len(selected), rows, matches)
    return expression, matches


def proof_builds(selections: set[ProofSelection]) -> set[tuple[str, str]]:
    return {(selection.package, normalize_features(selection.features)) for selection in selections}


def reconcile(rows: dict[TestIdentity, dict], paths: list[Path], skipped_suites: list[str]) -> None:
    selections = set(proof_selections())
    skipped = {selection for selection in selections if selection.suite in skipped_suites}
    if unknown := set(skipped_suites) - {selection.suite for selection in skipped}:
        raise ValueError(f"unknown skipped suites: {', '.join(sorted(unknown))}")
    required = selections - skipped
    seen = set()
    matched = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            receipt = json.loads(line, object_pairs_hook=unique_object)
            selection = ProofSelection.from_row(receipt["selection"])
            if selection not in required:
                raise ValueError(f"{path}: unknown proof selection {selection}")
            if selection in seen:
                raise ValueError(f"{path}: duplicate proof selection {selection}")
            seen.add(selection)
            if type(receipt["nextest_exit"]) is not int or receipt["nextest_exit"] != 0:
                raise ValueError(f"{path}: nextest did not pass for {selection}")
            if not isinstance(receipt["excluded"], list):
                raise ValueError(f"{path}: invalid excluded test list")
            exclusions = {}
            for package, binary, test, features, binary_id in receipt["excluded"]:
                identity = TestIdentity(package, binary, test, features)
                if identity not in rows:
                    raise ValueError(f"{path}: matched an unlisted stale test: {identity.label()}")
                if matched.setdefault(identity, binary_id) != binary_id:
                    raise ValueError(f"ambiguous stale test across nextest binaries: {identity.label()}")
                if package != selection.package or features != normalize_features(selection.features):
                    raise ValueError(f"{path}: stale test belongs to another selection: {identity.label()}")
                exclusions[identity] = binary_id
            executed = receipt["executed_filter"]
            if executed != execution_filter(selection.filter, exclusions, rows, executed == "none()"):
                raise ValueError(f"{path}: executed filter differs from the required filter for {selection}")
    if missing := required - seen:
        raise ValueError("missing proof selections: " + ", ".join(str(item) for item in sorted(missing)))
    # A skipped suite cannot discover stale tests that only its package and features build.
    undiscoverable = proof_builds(skipped) - proof_builds(required)
    reject_unknown({identity for identity in rows.keys() - matched.keys()
                    if (identity.package, identity.features) not in undiscoverable})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    check = subcommands.add_parser("check", help="validate the stale list against the event target branch")
    check.add_argument("--base-ref", required=True)
    check.add_argument("--head-ref", default="")
    check.add_argument("--match-file", action="extend", nargs="+", type=Path,
                       help="reconcile completed selection receipts with the proof manifest and stale list")
    check.add_argument("--skipped-suite", action="append", default=[],
                       help="a proof suite that this run's path gates skipped")
    filter_parser = subcommands.add_parser("filter", help="exclude exact stale tests from one nextest selection")
    filter_parser.add_argument("--selection", required=True)
    filter_parser.add_argument("--list-json", type=Path, required=True)
    filter_parser.add_argument("--features", default="", help="Cargo features used to build the nextest listing")
    filter_parser.add_argument("--base-ref", help="enforce the event target branch's stale-list rules")
    for subcommand in (check, filter_parser):
        subcommand.add_argument("--stale-list", type=Path, default=STALE_LIST)
    args = parser.parse_args()

    try:
        rows = validated_rows(args.stale_list, args.base_ref, getattr(args, "head_ref", ""))
        if args.command == "check":
            if args.match_file:
                reconcile(rows, args.match_file, args.skipped_suite)
        else:
            discovered, selected = discover(args.list_json, normalize_features(args.features))
            reject_unknown(rows.keys() - discovered)
            expression, _ = filter_selection(args.selection, selected, rows)
            print(expression)
    except (AttributeError, KeyError, TypeError, ValueError, OSError) as error:
        sys.exit(f"epoch-stale: {error}")


if __name__ == "__main__":
    main()
