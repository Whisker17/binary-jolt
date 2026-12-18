#!/usr/bin/env bash
set -euo pipefail

# Usage: bash crates/binary-jolt-prover/benches/guests/build.sh [output-directory]
# The imac target supplies core; LLVM also exposes split extensions implied by A/C.
# Disable those explicitly so code generation cannot retain compressed or atomic instructions.
guest_sources=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
guest_outputs=${1:-"${guest_sources}"}
mkdir -p -- "${guest_outputs}"
guest_rustc=${RUSTC:-rustc}
for guest in sha256-chain keccak-chain merge-sort; do
    guest_cfg=${guest//-/_}
    mkdir -p -- "${guest_outputs}/${guest}"
    "${guest_rustc}" "${guest_sources}/runtime.rs" \
        --crate-name "device_trace_${guest_cfg}" --crate-type bin --edition 2021 \
        --target riscv64imac-unknown-none-elf --cfg "${guest_cfg}" \
        -C opt-level=3 -C panic=abort -C codegen-units=1 -C lto=fat \
        -C embed-bitcode=yes -C target-feature=-m,-a,-c,-zca,-zaamo,-zalrsc \
        -C relocation-model=static -C code-model=medium \
        -C link-arg="-T${guest_sources}/link.ld" \
        -C link-arg=--no-relax -C link-arg=--nmagic \
        -o "${guest_outputs}/${guest}/guest.elf"
done
