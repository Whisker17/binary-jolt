#!/usr/bin/env bash
set -euo pipefail

# Cargo artifacts stay in the caller's CARGO_TARGET_DIR; ELF copies go to ARTIFACT_DIRECTORY.
guest_sources=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
guest_outputs=${1:?"usage: build.sh ARTIFACT_DIRECTORY [BINARY_NAME]"}
if [[ -z ${CARGO_TARGET_DIR:-} ]]; then
    echo 'CARGO_TARGET_DIR must name the Cargo target directory' >&2
    exit 2
fi
guest_outputs=$(mkdir -p -- "${guest_outputs}" && cd -- "${guest_outputs}" && pwd)
case "${guest_outputs}/" in
    "${guest_sources}/"*) echo 'ELF outputs must be outside the guest source directory' >&2; exit 2 ;;
esac
guest_flags="-C panic=abort -C target-feature=+m,-a,-c,-zca,-zaamo,-zalrsc,-f,-d,-zicsr -C relocation-model=static -C code-model=medium -C link-arg=-T${guest_sources}/../link.ld -C link-arg=--no-relax -C link-arg=--nmagic --cfg sha2_backend=\"soft\""
guest_bins=(software-sha2-chain software-secp256k1-ecdsa-verify btreemap software-merkle-tree portable-large-alloc fibonacci straddle-mix)
if [[ $# == 2 ]]; then guest_bins=("$2"); fi
for guest_bin in "${guest_bins[@]}"; do
    RUSTC_BOOTSTRAP=1 RUSTFLAGS="${guest_flags}" cargo build \
        --manifest-path "${guest_sources}/Cargo.toml" \
        --target riscv64imac-unknown-none-elf -Zbuild-std=core,alloc \
        --profile guest --features guest --bin "${guest_bin}"
    cp -- "${CARGO_TARGET_DIR}/riscv64imac-unknown-none-elf/guest/${guest_bin}" \
        "${guest_outputs}/${guest_bin}.elf"
done
