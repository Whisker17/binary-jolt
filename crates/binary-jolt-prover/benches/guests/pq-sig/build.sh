#!/usr/bin/env bash
set -euo pipefail

# Build the signature-aggregation guest ELFs (RV64IM, Keccak through the KeccakF call) and the input generator.
# usage: CARGO_TARGET_DIR=DIR build.sh ARTIFACT_DIRECTORY
guest_sources=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
guest_outputs=${1:?"usage: build.sh ARTIFACT_DIRECTORY"}
if [[ -z ${CARGO_TARGET_DIR:-} ]]; then
    echo 'CARGO_TARGET_DIR must name the Cargo target directory' >&2
    exit 2
fi
# Resolved before the cd below, so a relative directory means the caller's.
CARGO_TARGET_DIR=$(mkdir -p -- "${CARGO_TARGET_DIR}" && cd -- "${CARGO_TARGET_DIR}" && pwd)
export CARGO_TARGET_DIR
guest_outputs=$(mkdir -p -- "${guest_outputs}" && cd -- "${guest_outputs}" && pwd)
case "${guest_outputs}/" in
    "${guest_sources}/"*) echo 'ELF outputs must be outside the guest source directory' >&2; exit 2 ;;
esac
rm -f -- "${guest_outputs}/manifest"
leanvm_rev=$(sed -n 's|^source = "git+https://github.com/leanEthereum/leanVM?rev=\([0-9a-f]*\)#.*|\1|p' \
    "${guest_sources}/Cargo.lock" | sort -u)
if [[ ! ${leanvm_rev} =~ ^[0-9a-f]{40}$ ]]; then
    echo 'Cargo.lock must pin exactly one leanVM revision' >&2
    exit 1
fi
sha256() {
    if command -v sha256sum >/dev/null; then sha256sum -- "$1"; else shasum -a 256 -- "$1"; fi | cut -d' ' -f1
}
guest_flags=(
    -Cpanic=abort
    -Ctarget-feature=+m,-a,-c,-zca,-zaamo,-zalrsc,-f,-d,-zicsr
    -Crelocation-model=static
    -Ccode-model=medium
    "-Clink-arg=-T${guest_sources}/../link.ld"
    -Clink-arg=--no-relax
    -Clink-arg=--nmagic
)
# CARGO_ENCODED_RUSTFLAGS separates flags with 0x1f, so a path with spaces stays one flag.
encoded_flags=$(IFS=$'\x1f'; printf '%s' "${guest_flags[*]}")
bins=(lean-agg lean-agg-large slh-dsa-shake-128s slh-dsa-sha2-128s)
# The repository's rust-toolchain.toml picks the toolchain, whatever the caller's directory.
cd -- "${guest_sources}"
RUSTC_BOOTSTRAP=1 CARGO_ENCODED_RUSTFLAGS="${encoded_flags}" \
    CARGO_UNSTABLE_TRIM_PATHS=true CARGO_PROFILE_GUEST_TRIM_PATHS=all \
    cargo build --locked --manifest-path "${guest_sources}/Cargo.toml" -p pq-sig-guest \
    --target riscv64imac-unknown-none-elf \
    -Zbuild-std=core -Zbuild-std-features=compiler-builtins-mem \
    --profile guest "${bins[@]/#/--bin=}"
for bin in "${bins[@]}"; do
    cp -- "${CARGO_TARGET_DIR}/riscv64imac-unknown-none-elf/guest/${bin}" "${guest_outputs}/${bin}.elf"
done
cargo build --locked --manifest-path "${guest_sources}/Cargo.toml" -p pq-sig-inputs --release
cp -- "${CARGO_TARGET_DIR}/release/pq-sig-inputs" "${guest_outputs}/pq-sig-inputs"
# The manifest names the leanVM revision and the SHA-256 of each artifact, so that a cached build is reused only for
# these parameters. Another branch's build into the same directory changes the artifacts but not the manifest.
{
    printf 'leanvm-rev %s\n' "${leanvm_rev}"
    for artifact in "${bins[@]/%/.elf}" pq-sig-inputs; do
        digest=$(sha256 "${guest_outputs}/${artifact}")
        printf '%s %s\n' "${artifact}" "${digest}"
    done
} >"${guest_outputs}/manifest"
