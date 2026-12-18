#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
  echo 'Usage: run-corpus.sh <artifact-directory>' >&2
  exit 2
fi
directory="$(cd -- "$(dirname -- "$0")" && pwd)"
repo="$(cd -- "$directory/../../.." && pwd)"
mkdir -p -- "$1"
artifacts="$(cd -- "$1" && pwd)"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$artifacts/target}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
export RAYON_NUM_THREADS=4
CARGO_TARGET_DIR="$(mkdir -p -- "$CARGO_TARGET_DIR" && cd -- "$CARGO_TARGET_DIR" && pwd)"
observe() {
  if [[ -n "${BENCHLOCK:-}" ]]; then
    "$BENCHLOCK" --wait-quiet -- "$@"
  else
    "$@"
  fi
}
cd -- "$repo"

cargo +1.99.1 build --locked --release -p binary-jolt-prover --features test-utils,trace-timing \
  --example keccak_native_verifier_census
host="$CARGO_TARGET_DIR/release/examples/keccak_native_verifier_census"
"$host" generate-recursion "$artifacts/corpus"
context="$artifacts/corpus/context.bin"
request="$artifacts/corpus/accepted.bin"
bash "$directory/check-guest.sh" "$context" "$artifacts/audit"
elf="$CARGO_TARGET_DIR/rv64im-census/release/keccak-rv-verifier-guest"
cp -- "$elf" "$artifacts/guest.elf"

export BINARY_JOLT_CENSUS_TRUSTED_CONTEXT="$context"
BINARY_JOLT_RECURSION_TEST_OOM=1 bash "$directory/build-guest.sh" --no-default-features --features maintained
cp -- "$elf" "$artifacts/oom.elf"
llvm="$(rustc +1.99.1 --print target-libdir)/../bin"
python3 -B "$repo/crates/binary-jolt-trace/tests/gf128/inventory-runtime.py" \
  "$artifacts/oom.elf" --objdump "${LLVM_OBJDUMP:-$llvm/llvm-objdump}" \
  --check-baseline "$directory/guest/maintained-traps.json" \
  --write-manifest "$artifacts/audit/traps-oom.json"

observe "$host" check-recursion "$artifacts/guest.elf" \
  "$artifacts/audit/traps.json" "$artifacts/corpus" | tee "$artifacts/cycles.jsonl"
observe "$host" check-recursion-oom "$artifacts/oom.elf" \
  "$artifacts/audit/traps-oom.json" "$artifacts/corpus" \
  | tee "$artifacts/oom.log" | awk '/^\{/' | tee -a "$artifacts/cycles.jsonl"

# Run both the native and integer verifier paths through one image.
mixed="$artifacts/mixed"
"$host" generate-rv64im-smoke "$mixed"
export BINARY_JOLT_CENSUS_TRUSTED_CONTEXT="$mixed/context.bin:$context"
bash "$directory/build-guest.sh" --no-default-features --features test-utils
cp -- "$elf" "$mixed/guest.elf"
python3 -B "$repo/crates/binary-jolt-trace/tests/gf128/inventory-runtime.py" \
  "$mixed/guest.elf" --objdump "${LLVM_OBJDUMP:-$llvm/llvm-objdump}" \
  --write-manifest "$mixed/traps.json"
observe "$host" ledger-recursion "$mixed/guest.elf" "$mixed/traps.json" \
  "$context" "$request" | tee "$mixed/non-integer.json"
observe "$host" ledger-recursion "$mixed/guest.elf" "$mixed/traps.json" \
  "$mixed/context.bin" "$mixed/accepted.bin" | tee "$mixed/integer.json"

# Check every contiguous base range in the two- and three-chunk fixtures.
continuation="$artifacts/continuation"
mkdir -p -- "$continuation"
unset BINARY_JOLT_CENSUS_TRUSTED_CONTEXT
bash "$directory/build-guest.sh" \
  --no-default-features --features node,node-experimental --bin node-rv-verifier-guest
node_elf="$CARGO_TARGET_DIR/rv64im-census/release/node-rv-verifier-guest"
traps="$continuation/traps.json"
key="$continuation/node.key"
python3 -B "$repo/crates/binary-jolt-trace/tests/gf128/inventory-runtime.py" \
  "$node_elf" --objdump "${LLVM_OBJDUMP:-$llvm/llvm-objdump}" --write-manifest "$traps"
"$host" export-node-key "$node_elf" "$traps" "$key"
work=$(mktemp -d "$continuation/windows.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
workers=2
if [[ -n "${BENCHLOCK:-}" ]]; then workers=1; fi
run_window() {
  local prefix=$1
  shift
  export RAYON_NUM_THREADS=$((4 / workers))
  observe "$host" assemble-node "$key" "$prefix.input" "$prefix.advice" "$@"
  observe "$host" check-node "$node_elf" "$traps" "$prefix.input" "$prefix.advice"
}

# Publish in range order, even when the shorter windows finish first.
flush_windows() {
  local pid status rc=0
  for pid in "${pids[@]}"; do
    wait "$pid" || {
      status=$?
      if (( rc == 0 )); then rc=$status; fi
    }
  done
  cat "${logs[@]}"
  pids=()
  logs=()
  return "$rc"
}

for count in 2 3; do
  fixture="$continuation/$count"
  "$host" generate-continuation-chunks "$fixture" "$count"
  (
    pids=()
    logs=()
    for ((first = 0; first < count; ++first)); do
      children=()
      for ((end = first; end < count; ++end)); do
        children+=("base:$fixture/chunk-$end/accepted.bin")
        prefix="$work/$count-$first-$end"
        run_window "$prefix" "${children[@]}" > "$prefix.log" &
        pids+=("$!")
        logs+=("$prefix.log")
        if (( ${#pids[@]} == workers )); then flush_windows; fi
      done
    done
    if (( ${#pids[@]} )); then flush_windows; fi
    mv "$prefix.input" "$fixture/node.input"
    mv "$prefix.advice" "$fixture/node.advice"
  ) | tee "$fixture/cycles.jsonl"
done
