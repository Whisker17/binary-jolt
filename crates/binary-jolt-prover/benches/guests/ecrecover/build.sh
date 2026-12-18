#!/usr/bin/env bash
set -euo pipefail

# Build the recovery and verification guests, RV64IM and Xbigint, from source.
# Artifacts stay outside the source tree.
guest_sources=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
guest_outputs=${1:?"usage: build.sh ARTIFACT_DIRECTORY"}
if [[ -z ${CARGO_TARGET_DIR:-} ]]; then
    echo 'CARGO_TARGET_DIR must name the Cargo target directory' >&2
    exit 2
fi
guest_outputs=$(mkdir -p -- "${guest_outputs}" && cd -- "${guest_outputs}" && pwd)
case "${guest_outputs}/" in
    "${guest_sources}/"*) echo 'ELF outputs must be outside the guest source directory' >&2; exit 2 ;;
esac
mkdir -p -- "${CARGO_TARGET_DIR}/ecrecover-guest"
start_object="${CARGO_TARGET_DIR}/ecrecover-guest/start.o"
"${CLANG:-clang}" --target=riscv64-unknown-none-elf -march=rv64im -mabi=lp64 \
    -c "${guest_sources}/start.S" -o "${start_object}"
guest_flags="-C panic=abort -C target-feature=+m,-a,-c,-zca,-zaamo,-zalrsc,-f,-d,-zicsr -C relocation-model=static -C code-model=medium -C link-arg=-T${guest_sources}/../link.ld -C link-arg=--no-relax -C link-arg=--nmagic -C link-arg=${start_object}"
build_guest() {
    local features=$1 name=$2 bin
    RUSTC_BOOTSTRAP=1 RUSTFLAGS="${guest_flags}" \
        CARGO_UNSTABLE_TRIM_PATHS=true CARGO_PROFILE_GUEST_TRIM_PATHS=all \
        cargo build --manifest-path "${guest_sources}/Cargo.toml" \
        --target riscv64imac-unknown-none-elf \
        -Zbuild-std=core -Zbuild-std-features=compiler-builtins-mem \
        --profile guest --features "${features}" --bin ecrecover --bin ecverify
    for bin in ecrecover ecverify; do
        cp -- "${CARGO_TARGET_DIR}/riscv64imac-unknown-none-elf/guest/${bin}" \
            "${guest_outputs}/${bin}-${name}.elf"
    done
}

build_guest guest rv64im
build_guest precompile xbigint
