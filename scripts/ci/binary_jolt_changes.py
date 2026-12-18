"""Select heavy Binary Jolt jobs and validate their results."""

import argparse
from collections.abc import Iterator
from fnmatch import fnmatchcase
import json
import os
import subprocess
import sys

# Only the Lean workflows read the vendored Sail model and these Lake project files.
LEAN_ONLY = (
    "third-party/sail-riscv-lean/*",
    "BinaryJoltQed/fixtures/*",
    "BinaryJoltQed/lake-manifest.json",
    "BinaryJoltQed/lakefile.toml",
    "BinaryJoltQed/lean-toolchain",
    "BinaryJoltQed/owed-proofs.txt",
)

# These checks run independently of the Rust and CUDA suites. Keep unknown paths on the code gate.
CHECKS_ONLY = {
    ".github/dependabot.yml",
    ".github/workflows/binary-jolt-qed.yml",
    ".github/workflows/binary-jolt-qed-sail.yml",
    ".github/workflows/line-caps.yml",
    ".github/workflows/pr-title.yml",
    ".github/workflows/spell-check.yml",
    "BinaryJoltQed/scripts/citations/cases.list",
    "BinaryJoltQed/scripts/citations/check_citations.py",
    "BinaryJoltQed/scripts/citations/convert.py",
    "BinaryJoltQed/scripts/citations/ratchet.py",
    "BinaryJoltQed/scripts/citations/whole_files.list",
    "scripts/ci/check_docs_book.py",
    "scripts/tests/test_check_docs_book.py",
    "scripts/tests/test_citation_ratchet.py",
}

# Generated documents covered by the Rust and CUDA suites.
MARKDOWN_INPUTS = (
    "BinaryJoltQed/CATALOGUE.md",
    "BinaryJoltQed/README.md",
)

# lean-gen compares generated files and checks the paths cited in its coverage ledger.
LEAN_INPUTS = (
    "BinaryJoltQed.lean",
    "ExportRoutes.lean",
    "scripts/*.lean",
    "BinaryJoltQed/Bytecode/Table.lean",
    "BinaryJoltQed/Bytecode/Table/*.lean",
    "BinaryJoltQed/Lane/Table.lean",
    "BinaryJoltQed/Lane/Relation.lean",
    "BinaryJoltQed/Protocol/Bytecode.lean",
    "BinaryJoltQed/Protocol/Constraints.lean",
    "BinaryJoltQed/Protocol/Catalogue/Flow.lean",
    "BinaryJoltQed/Protocol/Catalogue/Ids.lean",
    "BinaryJoltQed/Protocol/Catalogue/RegisteredOpenings.lean",
    "BinaryJoltQed/Protocol/Catalogue/Scope.lean",
    "BinaryJoltQed/Protocol/Catalogue/Semantics.lean",
    "BinaryJoltQed/Tests/Decode.lean",
    "BinaryJoltQed/Tests/Decode/*.lean",
    "BinaryJoltQed/Tests/Field.lean",
    "BinaryJoltQed/Tests/Lane.lean",
    "BinaryJoltQed/Tests/Protocol/*.lean",
    "BinaryJoltQed/Tests/Row.lean",
    "BinaryJoltQed/Tests/Verifier/LayoutWidths.lean",
    "BinaryJoltQed/Tests/Words.lean",
    "BinaryJoltQed/Verifier/Commitment/Whir/Defs/Tables.lean",
    "BinaryJoltQed/Verifier/Defs/RegistrationData.lean",
    "BinaryJoltQed/Verifier/Stages/Router/Data/*.lean",
)

# Pull requests that change none of these skip the nvcc build and the mock-cuda proof suite.
CUDA_INPUTS = (
    "crates/binary-jolt-cuda/*",
    "scripts/binary-jolt-cuda*",
    "scripts/binary_jolt_cuda*",
    "scripts/cuda_inventory/*",
    "scripts/ci/binary_jolt_changes.py",
    "scripts/ci/run_binary_proof_tests.py",
    "scripts/ci/proof_test_results.py",
    ".config/nextest.toml",
    "ci/epoch-stale*.json",
    "scripts/ci/epoch_stale.py",
    "ci/proof-selections.json",
    ".github/workflows/binary-jolt-cuda*.yml",
    ".github/workflows/rust-binary-jolt-pr.yml",
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    # The CUDA build script and its round_codegen.rs include, read or watch these files.
    # `m_cuda_source` in encoding.rs returns the text of device_trace_m_generated.cuh.
    "crates/binary-jolt-arith/src/integer/encoding.rs",
    "crates/binary-jolt-integer/src/field/recipe.rs",
    "crates/binary-jolt-kernels/src/product_tree/layout.rs",
    "crates/binary-jolt-kernels/src/round/recipe.rs",
    "crates/binary-jolt-prover/src/bitz/bridge/certificate/numerics.rs",
    "crates/binary-jolt-verifier/src/bitz/bridge/weight_recipe.rs",
    "crates/binary-jolt-verifier/src/bitz/piop/claim_recipe.rs",
    "crates/binary-jolt-verifier/src/bitz/prime/meter.rs",
    "crates/binary-jolt-verifier/src/bitz/sparse.rs",
    "crates/binary-jolt-verifier/src/bitz/sparse/decoder.rs",
)


def matches(path: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatchcase(path, pattern) for pattern in patterns)


def is_code(path: str) -> bool:
    if path in CHECKS_ONLY or path.startswith(".claude/") or matches(path, LEAN_ONLY):
        return False
    if path.endswith(".md") and not path.startswith("crates/"):
        return matches(path, MARKDOWN_INPUTS)
    if path.startswith("BinaryJoltQed/") and path.endswith(".lean"):
        return matches(path.removeprefix("BinaryJoltQed/"), LEAN_INPUTS)
    return True


def is_cuda(path: str) -> bool:
    return matches(path, CUDA_INPUTS) and is_code(path)


def code_paths(raw: bytes) -> Iterator[bytes]:
    return (path for path in raw.split(b"\0") if path and is_code(os.fsdecode(path)))


def selected_gates() -> dict[str, bool]:
    if os.environ["GITHUB_EVENT_NAME"] != "pull_request":
        return {"code": True, "cuda": True}
    base, head = os.environ["BASE_SHA"], os.environ["HEAD_SHA"]
    if not base or not head:
        raise ValueError("missing pull request base or head")
    raw = subprocess.check_output(["git", "diff", "--name-only", "--no-renames", "-z", f"{base}...{head}"])
    paths = [os.fsdecode(path) for path in raw.split(b"\0") if path]
    return {"code": any(map(is_code, paths)), "cuda": any(map(is_cuda, paths))}


def check_jobs(results: dict, *unconditional: str, cuda: tuple[str, ...] = ()) -> None:
    """Require every job to succeed if its gate is on and to be skipped otherwise.

    Jobs outside `unconditional` and `cuda` run on the code gate.
    """
    for job in ("changes", *unconditional):
        if results[job]["result"] != "success":
            raise ValueError(f"{job} did not succeed")
    if unknown := set(cuda) - results.keys():
        raise ValueError(f"missing CUDA jobs: {', '.join(sorted(unknown))}")
    outputs = results["changes"].get("outputs", {})
    expected = {}
    for gate in ("code", "cuda") if cuda else ("code",):
        if outputs.get(gate) not in ("true", "false"):
            raise ValueError(f"missing or invalid {gate} output from changes")
        expected[gate] = "success" if outputs[gate] == "true" else "skipped"
    for job, value in results.items():
        if job == "changes" or job in unconditional:
            continue
        gate = "cuda" if job in cuda else "code"
        if value["result"] != expected[gate]:
            raise ValueError(f"{job} was {value['result']}, expected {expected[gate]} for {gate}={outputs[gate]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("paths", help="print the job gates for this event")
    commands.add_parser("filter", help="keep the code paths of a NUL-separated list")
    check = commands.add_parser("check", help="validate the job results in RESULTS")
    check.add_argument("unconditional", nargs="*", help="jobs that must always succeed")
    check.add_argument("--cuda", nargs="+", default=[], help="jobs that run on the cuda gate")
    args = parser.parse_args()
    if args.command == "check":
        check_jobs(json.loads(os.environ["RESULTS"]), *args.unconditional, cuda=tuple(args.cuda))
    elif args.command == "paths":
        for gate, enabled in selected_gates().items():
            print(f"{gate}={str(enabled).lower()}")
    else:
        for path in code_paths(sys.stdin.buffer.read()):
            sys.stdout.buffer.write(path + b"\0")


if __name__ == "__main__":
    main()
