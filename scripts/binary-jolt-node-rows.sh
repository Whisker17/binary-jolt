#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    echo 'Usage: binary-jolt-node-rows.sh <pinned-corpus-directory> <output-directory>' >&2
    exit 2
fi

corpus="$(cd -- "$1" && pwd)"
mkdir -p -- "$2"
output="$(cd -- "$2" && pwd)"

(
    cd -- "$corpus"
    shasum -a 256 -c <<'PINS'
b27dde2374f3b0c8024766277893417688a3f0852365753424cd86adaa87ce06  APPROVED.json
1710ae8b8dca1a8cf53c4c415b75f186dd1af30a7ac11fd92f51a9e27b7374e8  26437503/out/pins.json
4401dc1818d9df90cf5732edc5042c495e157770df5210cc69506e779f18be11  25698189/out/pins.json
64c5b914cc80664818f3e1ed7025c2b7e978cf54f191e137d93c8769e6243e63  26557575/out/pins.json
PINS
)

cd -- "$(dirname -- "$0")/.."
mkdir "$output/rows" "$output/small-pair"
target="${CARGO_TARGET_DIR:-$output/target}"
mkdir -p -- "$target"
CARGO_TARGET_DIR="$(cd -- "$target" && pwd)"
export CARGO_TARGET_DIR
llvm="$(rustc +1.99.1 --print target-libdir)/../bin/llvm-objdump"
python3 - "$output/inputs.json" "$CARGO_TARGET_DIR" "${LLVM_OBJDUMP:-$llvm}" <<'PY'
import json
import sys
from pathlib import Path

path, target, objdump = sys.argv[1:]
Path(path).write_text(json.dumps({
    "node_target": target,
    "node_build_runner": "/usr/bin/env",
    "llvm_objdump": objdump,
}))
PY

cargo +1.99.1 build --locked --profile ci -p binary-jolt-recursion --features node-row-profile --bin binary-jolt-eth
host="$CARGO_TARGET_DIR/ci/binary-jolt-eth"
small_pair() {
    local fixture="$output/small-pair"
    local elf="$CARGO_TARGET_DIR/rv64im-census/release/node-rv-verifier-guest"
    local prover="$CARGO_TARGET_DIR/ci/examples/keccak_native_verifier_census"
    mkdir "$output/rows/pair" "$output/rows/small" || return
    cargo +1.99.1 build --locked --profile ci -p binary-jolt-prover --features test-utils,trace-timing \
        --example keccak_native_verifier_census || return
    bash crates/binary-jolt-keccak/rv-census/build-guest.sh --no-default-features --features node,node-experimental \
        --bin node-rv-verifier-guest || return
    python3 -B crates/binary-jolt-trace/tests/gf128/inventory-runtime.py "$elf" \
        --objdump "${LLVM_OBJDUMP:-$llvm}" --write-manifest "$fixture/traps.json" || return
    "$prover" export-node-key "$elf" "$fixture/traps.json" "$fixture/node.key" || return
    "$prover" generate-two-mul-continuation "$fixture/base" || return
    "$prover" assemble-node "$fixture/node.key" "$fixture/pair.input" "$fixture/pair.advice" \
        "base:$fixture/base/chunk-0/accepted.bin" "base:$fixture/base/chunk-1/accepted.bin" || return
    "$prover" assemble-node "$fixture/node.key" "$fixture/sibling.input" "$fixture/sibling.advice" \
        "base:$fixture/base/chunk-2/accepted.bin" || return
    local child
    for child in pair sibling; do
        "$prover" prove-node "$elf" "$fixture/traps.json" "$fixture/$child.input" \
            "$fixture/$child.advice" "$fixture/$child.frame" || return
    done
    "$prover" assemble-node "$fixture/node.key" "$fixture/parent.input" "$fixture/parent.advice" \
        "recursive:$fixture/pair.frame" "recursive:$fixture/sibling.frame" || return
    # The profiling build replaces the ELF, so prove both children first.
    "$host" experimental profile-node "$output/inputs.json" "$fixture/pair.input" \
        "$fixture/pair.advice" "$output/rows/small/0-2.json" || return
    "$host" experimental profile-node "$output/inputs.json" "$fixture/parent.input" \
        "$fixture/parent.advice" "$output/rows/pair/0-2.json"
}

failed=0
small_pair || failed=1

python3 - "$output" "$corpus" "$host" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

output, corpus, host = map(Path, sys.argv[1:])
root = output / "rows"
phases = ("decode", "shape", "terminal", "merkle", "whir", "sumcheck_gkr",
          "bitz_prime", "runtime")
limits = {"base": 31_457_280, "recursive": 20_971_520}
counts = {"26437503": 8, "25698189": 6, "26557575": 2}


def profile(block, case, *options):
    bundle = corpus / block / "out"
    return subprocess.run([
        host, "experimental", "profile-leaves", corpus / "APPROVED.json",
        bundle / "pins.json", bundle / "bundle", output / "inputs.json", root / case,
        *options,
    ]).returncode == 0


def read_rows(case, start, end, kind, count):
    label = f"{case} [{start}, {end})"
    report = json.loads((root / case / f"{start}-{end}.json").read_text())
    rows = report.get("child_rows") or []
    if (report.get("guest_status") != 0 or "error" in report
            or [child["child"] for child in rows] != list(range(count))):
        raise ValueError(f"{label}: {report.get('error', 'incomplete census')}")
    limit = limits[kind]
    for child in rows:
        index = child["child"] + (start if kind == "base" else 0)
        values = [child["phases"][phase] for phase in phases]
        total = child["total"]
        print(label, index, kind, *values, total, limit, limit - total, sep="\t")
        if total != sum(values) or total <= 0:
            raise ValueError(f"{label}: inconsistent rows for child {index}")
    print(f"{label}: {report['executed_rows']} executed rows, {report['advice_bytes']} advice bytes")
    return [child["total"] for child in rows]


def check(case, start, end, kind, count):
    try:
        rows = read_rows(case, start, end, kind, count)
    except (OSError, KeyError, ValueError, TypeError) as error:
        print(error, file=sys.stderr)
        return False
    if case in counts:
        totals[case, start], = rows
    if max(rows) > limits[kind]:
        print(f"{case} [{start}, {end}): {kind} child exceeds {limits[kind]} rows", file=sys.stderr)
        return False
    return True


failed = False
totals = {}
print("case", "child", "kind", *phases, "total", "limit", "margin", sep="\t")
for block, count in counts.items():
    failed |= not profile(block, block)
    for i in range(count):
        failed |= not check(block, i, i + 1, "base", 1)
if len(totals) == sum(counts.values()):
    _, block, start = max(
        (totals[block, i] + totals[block, i + 1], block, i)
        for block, count in counts.items() for i in range(count - 1)
    )
    print(f"Heaviest adjacent pair: block {block}, chunks {start} and {start + 1}", flush=True)
    failed |= not profile(block, "adjacent", "--pair", str(start))
    failed |= not check("adjacent", start, start + 2, "base", 2)

# Keep the recursive subtree and its sibling separate from the direct pair.
failed |= not profile("26437503", "window", "--window", "3", "7")
failed |= not check("window", 3, 7, "recursive", 2)
failed |= not check("small", 0, 2, "base", 2)
failed |= not check("pair", 0, 2, "recursive", 2)
sys.exit(int(failed))
PY
exit "$failed"
