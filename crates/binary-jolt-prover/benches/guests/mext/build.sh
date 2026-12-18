#!/usr/bin/env bash
set -euo pipefail

# The optional argument selects an artifact directory (default: this source directory).
guest_sources=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
guest_outputs=${1:-"${guest_sources}"}
guest_rustc=${RUSTC:-rustc}
for guest in modmul256 matrix-mul hash-probe base-convert sha256-chain; do
    guest_cfg=${guest//-/_}
    mkdir -p -- "${guest_outputs}/${guest}"
    for arm in m i; do
        # LLVM keeps the implied Zmmul extension unless it is explicitly disabled.
        arm_cfg=software_m
        features=-m,-zmmul,-a,-c,-zca,-zaamo,-zalrsc
        if [[ ${arm} == m ]]; then
            arm_cfg=hardware_m
            features=+m,-a,-c,-zca,-zaamo,-zalrsc
        fi
        "${guest_rustc}" "${guest_sources}/runtime.rs" \
            --crate-name "mext_${guest_cfg}_${arm}" --crate-type bin --edition 2021 \
            --target riscv64imac-unknown-none-elf --cfg "${guest_cfg}" --cfg "${arm_cfg}" \
            -C opt-level=3 -C panic=abort -C codegen-units=1 -C lto=fat \
            -C embed-bitcode=yes -C target-feature="${features}" \
            -C relocation-model=static -C code-model=medium \
            -C link-arg="-T${guest_sources}/../link.ld" \
            -C link-arg=--no-relax -C link-arg=--nmagic \
            -o "${guest_outputs}/${guest}/guest-${arm}.elf"
    done
done

python3 "${guest_sources}/verify_elf.py" "${guest_outputs}"
