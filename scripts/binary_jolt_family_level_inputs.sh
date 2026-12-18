#!/usr/bin/env bash
set -euo pipefail

mode=${1:?expected --bootstrap, --write or --check}
certificate=crates/binary-jolt-verifier/src/admission/descriptor/soundness_generated.rs
output=${2:-crates/binary-jolt-planner/data/family-level-inputs.json}
case "$mode" in
    --bootstrap)
        exec cargo run --quiet --locked --profile ci -p binary-jolt-planner --features test-utils \
            --bin grinding_policy -- --family-level-bootstrap "${2:-$certificate}"
        ;;
    --write|--check) ;;
    *) printf 'expected --bootstrap, --write or --check\n' >&2; exit 2 ;;
esac

replays=${BINARY_JOLT_FAMILY_REPLAY_DIR:-}
if [[ -z $replays ]]; then
    replays=$(mktemp -d)
    trap 'find "$replays" -maxdepth 1 -type f -name "*.json" -delete; rmdir "$replays"' EXIT
    BINARY_JOLT_FAMILY_REPLAY_DIR="$replays" cargo nextest run --locked --cargo-profile ci --cargo-quiet --no-fail-fast \
        -p binary-jolt-prover --test e2e --no-tests=fail --features binary-jolt-prover/test-utils \
        -E 'test(grind_audit::)'
fi
python3 -B -c 'import subprocess, sys
subprocess.run(sys.argv[1:], check=True, timeout=1800)' \
    cargo run --quiet --locked --profile ci -p binary-jolt-planner --features test-utils --bin grinding_policy -- \
    "--family-level-${mode#--}" "$replays" "$output" "${3:-$certificate}"
