#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
mode="${1:-accelerated}"
case "$mode" in
  accelerated) set -- ;;
  software) set -- --no-default-features --features prover ;;
  runtime) set -- --features runtime-contract ;;
  *) echo 'usage: build-guest.sh [accelerated|software|runtime]' >&2; exit 2 ;;
esac
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS CARGO_BUILD_RUSTFLAGS
export RUSTUP_TOOLCHAIN=1.99.1 RUSTC_BOOTSTRAP=1 CARGO_INCREMENTAL=0
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
export RUSTFLAGS='--cfg getrandom_backend="custom" -C target-feature=-a,-c,-zca,-zaamo,-zalrsc'
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$here/target}"
target="$here/guest/rv64im-gf128.json"
cargo -Zjson-target-spec -Zbuild-std=std,panic_abort -Ztrim-paths build --release \
  --config 'profile.release.trim-paths="all"' \
  --locked --manifest-path "$here/guest/Cargo.toml" --target "$target" "$@"

cp "$CARGO_TARGET_DIR/rv64im-gf128/release/gf128-contract-guest" "$CARGO_TARGET_DIR/gf128-contract-$mode.elf"
