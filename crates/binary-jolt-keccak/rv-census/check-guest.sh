#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 || ! -s "$1" ]]; then
  echo 'Usage: check-guest.sh <trusted-context.bin> <audit-directory>' >&2
  exit 2
fi
directory="$(cd -- "$(dirname -- "$0")" && pwd)"
repo="$(cd -- "$directory/../../.." && pwd)"
mkdir -p -- "$2"
audit="$(cd -- "$2" && pwd)"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$audit/guest-target}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
CARGO_TARGET_DIR="$(mkdir -p -- "$CARGO_TARGET_DIR" && cd -- "$CARGO_TARGET_DIR" && pwd)"
elf="$CARGO_TARGET_DIR/rv64im-census/release/keccak-rv-verifier-guest"
llvm="$(rustc +1.99.1 --print target-libdir)/../bin"
nm="${LLVM_NM:-$llvm/llvm-nm}"
objdump="${LLVM_OBJDUMP:-$llvm/llvm-objdump}"
inventory="$repo/crates/binary-jolt-trace/tests/gf128/inventory-runtime.py"

unset BINARY_JOLT_CENSUS_TRUSTED_CONTEXT BINARY_JOLT_RECURSION_TEST_OOM
bash "$directory/build-guest.sh"
python3 -B "$inventory" \
  "$elf" --objdump "$objdump" --check-baseline "$directory/guest/profiling-traps.json" \
  --write-manifest "$audit/profiling-traps.json"

# run-corpus.sh copies the ELF at this path after the audit.
export BINARY_JOLT_CENSUS_TRUSTED_CONTEXT="$(cd -- "$(dirname -- "$1")" && pwd)/$(basename -- "$1")"
features=(--no-default-features --features maintained)
bash "$directory/build-guest.sh" "${features[@]}"
bash "$directory/build-guest.sh" --tree "${features[@]}" > "$audit/dependencies.txt"
python3 -B "$directory/check-closure.py" --tree "$audit/dependencies.txt" --elf "$elf" \
  --nm "$nm" --output "$audit/closure.json"
python3 -B "$inventory" \
  "$elf" --objdump "$objdump" --check-baseline "$directory/guest/maintained-traps.json" \
  --write-manifest "$audit/traps.json"
