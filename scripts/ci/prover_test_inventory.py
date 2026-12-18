#!/usr/bin/env python3
"""Partition archived prover tests by measured module cost, keeping future tests."""

import argparse
import re

LANES = ("prover-bitz", "prover-continuations", "prover-rest")
BITZ = "binary(=rest) & test(/^bitz::staged::/)"
CONTINUATIONS = "binary(=rest) & test(/^continuations::/)"
HASH_CHAIN = "binary(=rest) & test(/^standard_programs::observed_hash_chain_matches_reference_proof_/)"


def test_filter(lane: str, archive: str) -> str:
    if lane not in LANES:
        raise ValueError("unknown prover lane")
    match = re.fullmatch(r"binary-jolt-prover-tests-([012])\.tar\.zst", archive)
    if match is None:
        raise ValueError("unknown prover archive")
    index = int(match[1])
    if index:
        return "all()" if lane == LANES[index] else ""
    if lane == "prover-bitz":
        return BITZ
    if lane == "prover-continuations":
        return CONTINUATIONS
    return f"not (({BITZ}) | ({CONTINUATIONS}) | ({HASH_CHAIN}))"


def check(workflow: str) -> None:
    if __package__:
        from .arch_test_inventory import field, job_block, matrix_block, require, step_block
    else:
        from arch_test_inventory import field, job_block, matrix_block, require, step_block

    job = job_block(workflow, "test-binary-jolt-prover")
    matrix = matrix_block(job)
    lane_block = re.search(r"^        lane:[ \t]*(?:#[^\n]*)?\n(.*?)(?=^ {0,8}[^\s#]|\Z)", matrix, re.M | re.S)
    lanes = re.findall(r"^          - ([\w-]+)(?:[ \t]+#.*)?[ \t]*$", lane_block[1], re.M) if lane_block else []
    require(lanes == [*LANES, "hash-chain"] and "exclude" not in matrix,
            "prover matrix must retain every measured partition")
    require(field(job, "fail-fast", 6).partition("#")[0].strip() == "false",
            "test-binary-jolt-prover must set fail-fast to false")
    require("continue-on-error" not in job,
            "test-binary-jolt-prover job and its steps must not set continue-on-error")
    step = step_block(job, "Test the regular prover from the archive")
    require("--partition" not in step, "prover archive step must not use --partition")
    require(re.search(r"^        if[ \t]*:", step, re.M) is None,
            "prover archive step must not set a step-level if")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", choices=LANES, required=True)
    parser.add_argument("--archive", required=True)
    args = parser.parse_args()
    print(test_filter(args.lane, args.archive))
