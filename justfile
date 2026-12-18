# Recipes read their arguments as "$@" or "$1": interpolating {{ args }} instead would re-split a quoted
# filter such as -E 'test(/a b/)' into separate words.
set positional-arguments

[private]
default:
    @{{ just_executable() }} --list

# Format the workspace's Rust sources
fmt:
    cargo fmt -q

# Check formatting, as the rust.yml fmt job does
fmt-check:
    cargo fmt --all --check

# Check TOML formatting, as the rust.yml taplo job does
taplo:
    taplo fmt --check

# Spell-check the repository, as the spell-check.yml typos job does
typos:
    typos .

# Style invariants against the default branch, as the quick-lints job checks them
style:
    python3 scripts/check_style_invariants.py --base origin/feat/binary-jolt

# Find unused dependencies, as the rust.yml machete job does
machete:
    cargo-machete
    cargo machete --with-metadata

# Workspace Clippy across the Binary Jolt feature sets that CI checks
clippy:
    cargo clippy --locked --workspace --all-targets --features binary-jolt-verifier/test-utils,binary-jolt-prover/test-utils -q --message-format=short -- -D warnings
    cargo clippy --locked --all-targets -p binary-jolt-prover -p binary-jolt-verifier -p binary-jolt-kernels --features binary-jolt-prover/allocative,binary-jolt-prover/test-utils -q --message-format=short -- -D warnings
    cargo clippy --locked --all-targets --no-default-features -p binary-jolt-prover -p binary-jolt-pcs -p binary-jolt-transcript --features binary-jolt-transcript/test-codecs -q --message-format=short -- -D warnings
    cargo clippy --locked -p binary-jolt-verifier --lib -q --message-format=short -- -D warnings

# Clippy on one selection with warnings denied, e.g. -p binary-jolt-prover --all-targets --features test-utils
clippy-with *args:
    RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-D warnings" cargo clippy "$@" -q --message-format=short

# cargo nextest on a selection, e.g. -p binary-jolt-verifier -E 'test(/round/)'
test *args:
    cargo nextest run --cargo-quiet "$@"

# Check both the downstream Binary Jolt and locked upstream Fiat-Shamir source inventories
fs-obligations:
    #!/usr/bin/env bash
    set -euo pipefail
    cargo nextest run --locked -p binary-jolt-transcript --test fs_obligations --features fs-audit --cargo-quiet
    checkout=$(mktemp -d)
    trap 'rm -rf "$checkout"' EXIT
    scripts/ci/checkout-jolt.sh "$checkout"
    (cd "$checkout" && cargo nextest run --locked -p jolt-verifier --test fs_obligations --features fs-audit --cargo-quiet)

# Build the locked upstream Jolt prover and platform crates for wasm32
build-wasm:
    #!/usr/bin/env bash
    set -euo pipefail
    repo_root=$(pwd -P)
    if [[ -n "${CARGO_TARGET_DIR:-}" ]]; then
        case "$CARGO_TARGET_DIR" in
            /*) target_dir="$CARGO_TARGET_DIR" ;;
            *) target_dir="$repo_root/$CARGO_TARGET_DIR" ;;
        esac
    else
        target_dir="$repo_root/target"
    fi
    checkout=$(mktemp -d)
    trap 'rm -rf "$checkout"' EXIT
    scripts/ci/checkout-jolt.sh "$checkout"
    cd "$checkout"
    RUSTFLAGS='--cfg getrandom_backend="wasm_js"' CARGO_TARGET_DIR="$target_dir" cargo build --locked --target-dir "$target_dir" -p jolt-prover -p jolt-platform --features jolt-platform/random --release --target wasm32-unknown-unknown
