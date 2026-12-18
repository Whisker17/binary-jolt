"""Fail-closed hosted CUDA workflow selection and case-shard accounting."""

from fnmatch import fnmatchcase
from functools import lru_cache
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

try:
    from scripts.ci.arch_test_inventory import check as check_rust_inventory, field, step_block
    from scripts.ci.binary_jolt_changes import check_jobs
except ModuleNotFoundError:
    from ci.arch_test_inventory import check as check_rust_inventory, field, step_block
    from ci.binary_jolt_changes import check_jobs

ROOT = Path(__file__).resolve().parents[1]
CUDA_JOBS = {
    "changes", "toolkit-lint-build", "toolkit", "toolkit-linked", "prover-build", "prover-contract-build", "prover",
    "prover-contracts", "host-contracts",
}
CODE_GATE = "needs.changes.outputs.code == 'true'"
RUST_HOST_LANES = {
    "pipeline-pcs": ("binary-jolt-pcs", "others-pcs"),
    "pipeline-kernels": ("binary-jolt-kernels", "kernels"),
    "pipeline-trace": ("binary-jolt-trace", "others-rest"),
}


def aggregate_contract(workflow):
    """Require a stable, unconditional gate over every other CUDA job."""
    jobs = dict(re.findall(r"^  ([\w-]+):\n(.*?)(?=^  [\w-]+:|\Z)",
                           workflow.split("\njobs:\n", 1)[1], re.M | re.S))
    gate = jobs.pop("cuda-tests", "")
    for key, expected in (("name", "Test CUDA"), ("if", "always()")):
        if re.findall(rf"^    {key}: (.+)$", gate, re.M) != [expected]:
            raise ValueError(f"CUDA aggregate must retain {key}: {expected}")
    if re.search(r"^        if:|^      - if:", gate, re.M):
        raise ValueError("CUDA aggregate steps must run unconditionally")
    declared = re.findall(r"^    needs: \[([^\n]+)\]$", gate, re.M)
    needed = [name.strip() for name in declared[0].split(",")] if len(declared) == 1 else []
    if not CUDA_JOBS <= set(jobs):
        raise ValueError(f"CUDA jobs missing: {sorted(CUDA_JOBS - set(jobs))}")
    if len(needed) != len(jobs) or set(needed) != set(jobs):
        raise ValueError("CUDA aggregate must need every other workflow job exactly once")
    for name in CUDA_JOBS - {"changes", "prover", "prover-contracts"}:
        if (field(jobs[name], "needs", 4) != "changes"
                or field(jobs[name], "if", 4) != CODE_GATE
                or "continue-on-error:" in jobs[name]):
            raise ValueError(f"CUDA job {name} must depend only on the code gate and reject failures")
    portable = step_block(jobs["toolkit"], "Test without the cuda feature")
    if ("        if:" in portable
            or field(portable, "run", 8) != "cargo nextest run -p binary-jolt-cuda --features test-utils --no-tests=fail"
            or field(portable, "RUST_TEST_THREADS", 10) != "1"):
        raise ValueError("CUDA toolkit must run the portable CUDA tests")
    linked = step_block(jobs["toolkit-linked"], "Test linked WHIR and preloads")
    if (field(linked, "if", 8) != "github.event_name == 'pull_request' || github.event_name == 'push'"
            or field(linked, "run", 8) != "cargo nextest run -p binary-jolt-cuda --features cuda,test-utils --lib --test preload --no-tests=fail -E 'test(/^device::whir::/) | binary(=preload)'"):
        raise ValueError("CUDA linked WHIR and preload coverage changed")
    nightly = step_block(jobs["toolkit-linked"], "Test full suite with the cuda feature")
    if (field(nightly, "if", 8) != "github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'"
            or field(nightly, "run", 8) != "cargo nextest run -p binary-jolt-cuda --features cuda,test-utils --no-tests=fail"
            or not re.search(r"^  schedule:\n    - cron: ", workflow, re.M)):
        raise ValueError("CUDA full linked suite must retain scheduled coverage")
    if re.findall(r"^\s+CUDA_RESULTS: (.+)$", gate, re.M) != ["${{ toJSON(needs) }}"]:
        raise ValueError("CUDA aggregate must check the actual dependency results")
    script = re.findall(r"^        run: \|\n((?:          .*\n|\n)*)", gate, re.M)
    if len(script) != 1:
        raise ValueError("CUDA aggregate must have one result-check script")
    return set(jobs), "\n".join(line[10:] for line in script[0].rstrip().splitlines())


def check_results(workflow, results):
    """Only the path classifier may skip CUDA jobs."""
    required, _ = aggregate_contract(workflow)
    if set(results) != required:
        raise ValueError("CUDA aggregate dependency results do not match the workflow jobs")
    check_jobs(results)


def selector_matcher(kind, selector):
    if selector.startswith("/"):
        pattern = selector[1:-1]
        # Support the ASCII regex forms used by the inventory. Decline
        # extensions whose interpretation can differ across regex engines.
        if (not selector.endswith("/") or not re.fullmatch(r"[-A-Za-z0-9_:.^$()|?*]+", pattern)
                or "(?" in pattern or re.search(r"[?*]{2}", pattern)):
            raise ValueError(f"unsupported hosted nextest regex: {selector}")
        try:
            return re.compile(pattern).search
        except re.error as error:
            raise ValueError(f"invalid hosted nextest regex: {selector}") from error

    mode = {"test": "~", "binary": "#", "kind": "="}[kind]
    if selector.startswith(("~", "#", "=")):
        mode, selector = selector[0], selector[1:]
    if mode == "#":
        if not re.fullmatch(r"[-A-Za-z0-9_:.?*]+", selector) or "**" in selector:
            raise ValueError(f"unsupported hosted nextest glob: {selector}")
        return lambda value: fnmatchcase(value, selector)
    if not re.fullmatch(r"[-A-Za-z0-9_:.]+", selector):
        raise ValueError(f"unsupported hosted nextest literal: {selector}")
    if mode == "=":
        return lambda value: value == selector
    return lambda value: selector in value


@lru_cache(maxsize=128)
def compile_filter(expression):
    tokens = []
    remaining = expression.strip()
    while remaining:
        match = re.match(r"(?:(test|binary|kind)\((/[^/]*/|[^()]*)\)|(not(?=\s)|[()!&|]))", remaining)
        if not match:
            raise ValueError(f"unsupported hosted nextest filter: {expression}")
        kind, selector, operator = match.groups()
        tokens.append((kind, selector_matcher(kind, selector)) if kind else operator)
        remaining = remaining[match.end():].lstrip()
    position = 0

    def unary():
        nonlocal position
        if position == len(tokens):
            raise ValueError("incomplete hosted nextest filter")
        token = tokens[position]
        position += 1
        if token in ("!", "not"):
            operand = unary()
            return lambda values: not operand(values)
        if token == "(":
            predicate = disjunction()
            if position == len(tokens) or tokens[position] != ")":
                raise ValueError("unbalanced hosted nextest filter")
            position += 1
            return predicate
        if not isinstance(token, tuple):
            raise ValueError("invalid hosted nextest filter operand")
        kind, matcher = token
        return lambda values: bool(matcher(values[kind]))

    def conjunction():
        nonlocal position
        operands = [unary()]
        while position < len(tokens) and tokens[position] == "&":
            position += 1
            operands.append(unary())
        return lambda values: all(operand(values) for operand in operands)

    def disjunction():
        nonlocal position
        operands = [conjunction()]
        while position < len(tokens) and tokens[position] == "|":
            position += 1
            operands.append(conjunction())
        return lambda values: any(operand(values) for operand in operands)

    predicate = disjunction()
    if position != len(tokens):
        raise ValueError("unexpected hosted nextest filter tokens")
    return predicate


def filter_matches(expression, binary, name):
    """Evaluate the supported nextest filter syntax for a library or integration test."""
    package, separator, target = binary.partition("::")
    return compile_filter(expression)({
        "test": name,
        "binary": target if separator else package.replace("-", "_"),
        "kind": "test" if separator else "lib",
    })


def nextest_options(args):
    args = iter(args)
    options = {}
    for option in args:
        if option in ("-p", "--features", "-E", "--archive-file", "--workspace-remap", "--partition"):
            value = next(args, None)
            if value is None or option in options:
                raise ValueError(f"missing or duplicate hosted nextest option: {option}")
            if option == "-E":
                compile_filter(value)
            options[option] = value
        elif option not in ("--no-tests=pass", "--no-tests=fail", "--cargo-quiet"):
            raise ValueError(f"unsupported hosted nextest option: {option}")
    return options


def rust_host_coverage(hosted_required, required_features):
    rust_workflow = (ROOT / ".github/workflows/rust.yml").read_text()
    package_script = (ROOT / "scripts/ci/test_binary_jolt.sh").read_bytes()
    check_rust_inventory(rust_workflow)

    # Use the same metadata as the Rust lanes. The stub replays it and
    # records test commands without compiling or running them.
    root = ROOT.resolve()
    metadata = subprocess.check_output(
        ["cargo", "metadata", "--format-version=1", "--no-deps", "--offline", "--locked"],
        cwd=root, timeout=30,
    )

    coverage = {}
    with tempfile.TemporaryDirectory() as directory:
        metadata_path = Path(directory) / "metadata.json"
        metadata_path.write_bytes(metadata)
        cargo = Path(directory) / "cargo"
        cargo.write_text(r"""#!/bin/sh
case "$*" in
  'metadata --format-version=1 --no-deps --locked') cat "$WORKSPACE_METADATA" ;;
  *) printf '%s\0' "$@" '' >> "$CARGO_COMMANDS" ;;
esac
""")
        cargo.chmod(0o755)
        command_log = Path(directory) / "commands"
        env = {
            **os.environ, "PATH": directory + os.pathsep + os.environ["PATH"],
            "WORKSPACE_METADATA": str(metadata_path),
            "CARGO_COMMANDS": str(command_log),
        }
        for mode, (package, lane) in RUST_HOST_LANES.items():
            identities = hosted_required[mode]
            for census in ("false", "true"):
                command_log.write_bytes(b"")
                result = subprocess.run(
                    ["bash", "-c", package_script], cwd=root, capture_output=True, timeout=10,
                    env={**env, "LANE": lane, "CENSUS_CHANGED": census},
                )
                if result.returncode:
                    raise ValueError(f"could not inspect Rust lane {lane}: {result.stderr.decode()}")
                commands = [command.decode().split("\0")
                            for command in command_log.read_bytes().split(b"\0\0") if command]
                selections = [nextest_options(command[2:]) for command in commands
                              if command[:2] == ["nextest", "run"]]
                for binary, name in identities:
                    selected = binary.split("::", 1)[0] == package and any(
                        opts.get("-p") == package
                        and required_features[package] <= set(opts.get("--features", "").split(","))
                        and not opts.keys() & {"--archive-file", "--workspace-remap", "--partition"}
                        and ("-E" not in opts or filter_matches(opts["-E"], binary, name))
                        for opts in selections
                    )
                    if not selected:
                        raise ValueError(f"Rust lane {lane} does not select {binary}::{name} with required features")
            coverage.update(dict.fromkeys(identities, f"rust.yml test-binary-jolt ({lane})"))
    return coverage


def ci_coverage(workflow, hosted_required, required_features, case_required):
    """Fail closed when the workflow no longer selects a hosted-only identity.

    Only literal, unconditional single-line nextest commands and the workflow's
    shard/partition/filter matrix are supported. A run from a nextest archive
    takes its package, features and test binaries from the single-line
    `cargo nextest archive` that produced it, in a job the run's job needs.
    Partitioned lanes count only when every nextest partition and internal case
    shard of their filter is present exactly once.
    New YAML or CLI forms require review.
    """
    parsed = []
    workflow_text = Path(workflow).read_text()
    aggregate_contract(workflow_text)
    contents = workflow_text.split("\njobs:\n", 1)[1]
    for match in re.finditer(r"^  ([\w-]+):\n(.*?)(?=^  [\w-]+:|\Z)", contents, re.M | re.S):
        job, body = match.groups()
        if re.search(r"^\s+if:", body.removeprefix(f"    needs: changes\n    if: {CODE_GATE}\n"), re.M):
            continue
        matrix = re.search(r"^      matrix:\n((?: {8}.*\n|\n)+)", body, re.M)
        if matrix:
            matrix_body = "\n".join(line for line in matrix[1].splitlines()
                                    if line.strip() and not line.lstrip().startswith("#"))
            if not re.fullmatch(r"        include:(?:\n          - shard: [\w-]+"
                                r"(?:\n            partition: count:\d+/\d+)?"
                                r"(?:\n            case-shard: [^\n]+)?"
                                r"\n            filter: [^\n]+)+", matrix_body):
                raise ValueError(f"unsupported hosted job matrix: {job}")
        shards = re.findall(r"^          - shard: ([\w-]+)\n(?:            partition: (count:\d+/\d+)\n)?"
                            r"(?:            case-shard: ([^\n]+)\n)?"
                            r"            filter: (.+)$", body, re.M)
        if len({shard[0] for shard in shards}) != len(shards):
            raise ValueError(f"duplicate hosted shard name: {job}")
        case_environment = re.findall(r"^\s+BINARY_JOLT_CASE_SHARD: (.+)$", body, re.M)
        if case_environment or any(shard[2] for shard in shards):
            if (case_environment != ["${{ matrix.case-shard }}"]
                    or not re.search(r"^      BINARY_JOLT_CASE_SHARD: \$\{\{ matrix.case-shard \}\}$", body, re.M)
                    or not shards or any(not shard[2] for shard in shards)):
                raise ValueError(f"unsupported hosted case-shard environment: {job}")
        needs = re.search(r"^    needs: \[?([\w, -]+?)\]?$", body, re.M)
        needs = {name.strip() for name in needs[1].split(",")} if needs else set()
        parsed.append((job, body, shards, needs))

    archives = {}
    for job, body, _, _ in parsed:
        for command in re.findall(r"^        run: (cargo nextest archive .+)$", body, re.M):
            if "${{" in command:
                raise ValueError(f"unsupported hosted nextest archive: {command}")
            args = shlex.split(command)[3:]
            options = {}
            binaries = set()
            while args:
                option = args.pop(0)
                if option in ("-p", "--features", "--archive-file") and args:
                    if option in options:
                        raise ValueError(f"duplicate hosted nextest archive option: {option}")
                    options[option] = args.pop(0)
                elif option == "--lib":
                    binaries.add(None)
                elif option == "--test" and args:
                    binaries.add(args.pop(0))
                else:
                    raise ValueError(f"unsupported hosted nextest archive option: {option}")
            if "-p" not in options or "--archive-file" not in options:
                raise ValueError(f"hosted nextest archive needs -p and --archive-file: {command}")
            if options["--archive-file"] in archives:
                raise ValueError(f"duplicate hosted nextest archive: {options['--archive-file']}")
            archives[options["--archive-file"]] = (job, options["-p"], options.get("--features", ""),
                                                   binaries or "all")

    jobs = []
    partitions = {}
    for job, body, shards, needs in parsed:
        for command in re.findall(r"^        run: (cargo nextest run .+)$", body, re.M):
            variants = shards or [(None, None, "", "")]
            for shard, partition, case_shard, shard_filter in variants:
                line = command.replace("${{ matrix.filter }}", shard_filter)
                if "${{ matrix.partition }}" in line:
                    if not partition:
                        raise ValueError(f"hosted shard names no partition: {job} ({shard})")
                    line = line.replace("${{ matrix.partition }}", partition)
                if "${{" in line:
                    raise ValueError(f"unsupported hosted nextest expression: {command}")
                options = nextest_options(shlex.split(line)[3:])
                if "--archive-file" in options:
                    if "-p" in options or "--features" in options:
                        raise ValueError("hosted archive runs take their package and features from the archive")
                    if options.get("--workspace-remap") != ".":
                        raise ValueError("hosted archive runs must remap the checked-out workspace")
                    if options["--archive-file"] not in archives:
                        raise ValueError(f"unknown hosted nextest archive: {options['--archive-file']}")
                    producer, package, features, binaries = archives[options["--archive-file"]]
                    if producer not in needs:
                        raise ValueError(f"hosted job {job} does not need archive producer {producer}")
                elif "--workspace-remap" in options:
                    raise ValueError("--workspace-remap needs --archive-file")
                else:
                    package, features, binaries = options.get("-p"), options.get("--features", ""), "all"
                features = set(features.split(","))
                expected_features = required_features.get(package)
                if job == "toolkit" and package == "binary-jolt-cuda":
                    expected_features = {"test-utils"}
                if expected_features is None or not expected_features <= features:
                    continue
                split = options.get("--partition", "count:1/1")
                parts = re.fullmatch(r"count:(\d+)/(\d+)", split)
                if not parts or not 1 <= int(parts[1]) <= int(parts[2]):
                    raise ValueError(f"unsupported hosted nextest partition: {split}")
                cases = re.fullmatch(r"([1-9]\d*)/([1-9]\d*)", case_shard or "1/1")
                if not cases or int(cases[1]) > int(cases[2]):
                    raise ValueError(f"unsupported hosted case shard: {case_shard}")
                group = (job, package, options.get("-E"), frozenset() if binaries == "all" else frozenset(binaries))
                position = (int(parts[1]), int(parts[2]), int(cases[1]), int(cases[2]))
                present = partitions.setdefault(group, set())
                if position in present:
                    raise ValueError(f"duplicate hosted partition or case shard: {job} {position}")
                present.add(position)
                jobs.append((job + (f" ({shard})" if shard else ""), package,
                             options.get("-E"), binaries, position))
    for group, present in partitions.items():
        counts = {count for _, count, _, _ in present}
        case_counts = {count for _, _, _, count in present}
        if len(counts) != 1 or len(case_counts) != 1:
            raise ValueError(f"hosted partitions are incomplete: {group[0]} {sorted(present)}")
        count, case_count = counts.pop(), case_counts.pop()
        expected = {(index, count, case, case_count)
                    for index in range(1, count + 1) for case in range(1, case_count + 1)}
        if present != expected:
            raise ValueError(f"hosted partitions are incomplete: {group[0]} {sorted(present)}")

    def archived(binaries, binary):
        return binaries == "all" or (binary.split("::", 1)[1] if "::" in binary else None) in binaries

    rust_lanes = rust_host_coverage(hosted_required, required_features)

    coverage = []
    hosted_identities = set().union(*hosted_required.values())
    for binary, name in sorted(hosted_identities | case_required.keys()):
        selected = [(job, position) for job, package, expression, binaries, position in jobs
                    if binary.split("::")[0] == package and archived(binaries, binary)
                    and (expression is None or filter_matches(expression, binary, name))]
        if (binary, name) in rust_lanes:
            selected.append((rust_lanes[binary, name], (1, 1, 1, 1)))
        if not selected:
            raise ValueError(f"removed native test has no hosted CI job: {binary}::{name}")
        entry = dict(binary=binary, test=name, jobs=[job for job, _ in selected])
        if (binary, name) in case_required:
            count = case_required[binary, name]
            present = [position for _, position in selected]
            if len(present) != count or set(present) != {(1, 1, index, count) for index in range(1, count + 1)}:
                raise ValueError(f"hosted case-sharded test is incomplete or duplicated: {binary}::{name}")
            entry["case_shards"] = [f"{position[2]}/{position[3]}" for _, position in selected]
            entry["case_shard_count"] = count
        elif any(position[3] != 1 for _, position in selected):
            raise ValueError(f"hosted test has no declared internal case-shard contract: {binary}::{name}")
        coverage.append(entry)
    return dict(removed=len(hosted_identities), logical_identities=len(coverage),
                case_sharded_tests=len(case_required), case_shards=sum(case_required.values()), coverage=coverage)
