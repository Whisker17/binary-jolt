#!/usr/bin/env python3
"""Verify the CUDA opening test inventory from the full nextest listing of the CUDA archive."""

import argparse
import json
from pathlib import Path
import sys


CUDA_MOCK = (
    "folded_commit_releases_codeword_and_opens_like_cpu",
    "retained_trace_codeword_opens_like_cpu",
    "foreign_rows_and_a_second_commit_are_refused_before_launch",
    "claimed_rows_carry_their_claim_into_the_oracle",
)
CUDA_NATIVE = (
    "device_folded_commit_opens_like_cpu",
    "device_retained_trace_codeword_opens_like_cpu",
)
PACKAGE = "binary-jolt-cuda"


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def expected_inventory():
    tests = {f"device::whir::tests::{name}": False for name in CUDA_MOCK}
    tests.update({f"device::whir::tests::{name}": True for name in CUDA_NATIVE})
    return "binary_jolt_cuda", tests


def discover(path):
    listing = json.loads(path.read_text(), object_pairs_hook=unique_object)
    suites = listing.get("rust-suites")
    if not isinstance(suites, dict):
        raise ValueError(f"{path}: missing rust-suites mapping")
    binary, expected = expected_inventory()
    found = {}
    for suite_id, suite in suites.items():
        cases = suite.get("testcases", {})
        if not isinstance(cases, dict):
            raise ValueError(f"{path}: invalid testcases for {suite_id}")
        for name, case in cases.items():
            if name not in expected:
                if name.startswith("opening::"):
                    raise ValueError(f"{path}: unregistered CUDA opening test: {name}")
                continue
            if name in found:
                raise ValueError(f"{path}: duplicate test identity: {name}")
            if (suite.get("package-name"), suite.get("binary-name")) != (PACKAGE, binary):
                raise ValueError(f"{path}: {name} discovered in unexpected suite {suite_id}")
            if suite.get("binary-id") != suite_id:
                raise ValueError(f"{path}: inconsistent binary-id for {suite_id}")
            if suite.get("status") != "listed":
                raise ValueError(f"{path}: {suite_id} was not listed")
            if type(case.get("ignored")) is not bool or case["ignored"] != expected[name]:
                raise ValueError(f"{path}: {name} has wrong or missing ignored status")
            filter_match = case.get("filter-match")
            if not isinstance(filter_match, dict) or filter_match.get("status") != "matches":
                raise ValueError(f"{path}: {name} is absent from the effective test selection")
            execution = "mock"
            if expected[name]:
                execution = "all-four-sanitizers"
            found[name] = dict(
                package=PACKAGE,
                binary=binary,
                binary_id=suite_id,
                test=name,
                ignored=case["ignored"],
                execution=execution,
            )
    missing = expected.keys() - found.keys()
    if missing:
        raise ValueError(f"{path}: missing CUDA opening tests: {', '.join(sorted(missing))}")
    return dict(listing=path.name, tests=[found[name] for name in sorted(found)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        inventory = dict(
            schema=1,
            inventory="cuda-opening",
            archives={
                "cuda.tar.zst": discover(args.cuda),
            },
        )
        args.output.write_text(json.dumps(inventory, indent=2) + "\n")
    except (OSError, ValueError, TypeError, KeyError) as error:
        sys.exit(f"opening inventory refused: {error}")
    print(f"Verified CUDA opening discovery: {args.output}")


if __name__ == "__main__":
    main()
