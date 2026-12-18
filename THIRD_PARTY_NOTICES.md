# Third-party notices

Binary Jolt is licensed under the MIT License or the Apache License, Version 2.0, at your option
([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)). Some files adapt code from the
projects below. Each adapted file names its source repository, path and revision in its header and
keeps the upstream copyright and credit lines. Crates that the workspace only depends on, through
`Cargo.toml` or `Cargo.lock`, are not listed here.

## leanVM Keccak GKR reduction

The `binary-jolt-keccak-gkr` crate adapts the Keccak GKR prover and verifier of
[leanVM](https://github.com/leanEthereum/leanVM) at `5bd58de304ed6b4525a59ebdcee6a79f19d83dff`,
with selected kernel changes through `dd51f0f5e29461b1ea43f79d8e4bb079265b5ddc`. Binary Jolt
replaces the field, the transcript interface and the boundary-table openings with its own.
The bit-transpose kernels in `src/primitives/bits.rs` credit
[flock](https://github.com/succinctlabs/flock) (MIT OR Apache-2.0).
[Original reduction](https://github.com/leanEthereum/leanVM/tree/5bd58de304ed6b4525a59ebdcee6a79f19d83dff/crates/keccak_gkr) ·
[Verifier](https://github.com/leanEthereum/leanVM/blob/5bd58de304ed6b4525a59ebdcee6a79f19d83dff/crates/verifier/src/keccak.rs) ·
[Kernel revision](https://github.com/leanEthereum/leanVM/tree/dd51f0f5e29461b1ea43f79d8e4bb079265b5ddc)

The crate keeps both upstream licence texts. The MIT notice reads
"Copyright (c) 2026 leanEthereum". The Apache License, Version 2.0, carries
"Copyright 2026 Succinct Labs, Benedikt Bunz, and William Wang".
[LICENSE-MIT](crates/binary-jolt-keccak-gkr/LICENSE-MIT) ·
[LICENSE-APACHE](crates/binary-jolt-keccak-gkr/LICENSE-APACHE)

## leanVM, flock and bolt-rs WHIR commitment

The WHIR commitment in `binary-jolt-pcs` and the WHIR verifier in `binary-jolt-verifier` adapt
files from leanVM at `48a904208d682848dac0e18ef8b01ebfc40df9ad`. Those leanVM files credit
[flock](https://github.com/succinctlabs/flock) (`flock-core`, MIT OR Apache-2.0, "Copyright (c)
2026 Bain Capital Crypto, LP and Ron Rothblum", "Modifications copyright 2026 Succinct Labs,
Benedikt Bunz, William Wang"). The WHIR parameter code also credits
[bolt-rs](https://github.com/bcc-research/bolt-rs) (MIT). Binary Jolt takes the MIT option
wherever a file offers a choice.

| Local file | Source files |
| --- | --- |
| `crates/binary-jolt-pcs/src/ntt.rs` | leanVM `crates/pcs/src/ntt/additive_ntt_f64.rs`, `crates/pcs/src/whir_ntt_ext.rs`, `crates/pcs/src/whir_induce.rs` |
| `crates/binary-jolt-pcs/src/merkle.rs` | leanVM `crates/pcs/src/merkle.rs`, `crates/fiat_shamir/src/merkle.rs` |
| `crates/binary-jolt-verifier/src/whir/merkle.rs` | leanVM `crates/fiat_shamir/src/merkle.rs` |
| `crates/binary-jolt-verifier/src/whir/params.rs` | leanVM `crates/pcs/src/whir_config.rs`; bolt-rs `whir_recursive.rs` |

[Port manifest, upstream credit lines and the leanVM MIT notice](crates/binary-jolt-pcs/THIRD_PARTY_NOTICES.md)

## Plonky3 Keccak-f kernels

The `binary-jolt-keccak-f` crate adapts the lane-transposed Keccak-f[1600] kernels of
[Plonky3](https://github.com/Plonky3/Plonky3) at `3152b14a89067c83775a8076cc262ffc48a1fd7c`.
Plonky3 offers MIT OR Apache-2.0. Binary Jolt takes the MIT option and keeps the full notice,
including "Copyright (c) 2022 The Plonky3 Authors".
[Adapted files and full MIT notice](crates/binary-jolt-keccak-f/THIRD_PARTY_NOTICES.md) ·
[Plonky3 MIT licence](https://github.com/Plonky3/Plonky3/blob/3152b14a89067c83775a8076cc262ffc48a1fd7c/LICENSE-MIT) ·
[Plonky3 Apache licence](https://github.com/Plonky3/Plonky3/blob/3152b14a89067c83775a8076cc262ffc48a1fd7c/LICENSE-APACHE)

## spongefish duplex sponge (test reference)

`crates/binary-jolt-transcript/src/lane/reference_duplex.rs` copies `src/duplex_sponge.rs` from
[spongefish](https://crates.io/crates/spongefish) 0.8.0 (MIT OR Apache-2.0, "Copyright (c)
spongefish contributors"). It compiles only with the `test-utils` feature, as a reference for
the transcript sponge. Its header records the original file's SHA-256 and the local changes.

## RISC-V architecture tests (test fixtures)

`crates/binary-jolt-prover/tests/fixtures/real/act4/` holds ELFs built from the
[riscv-arch-test](https://github.com/riscv-non-isa/riscv-arch-test) instruction tests at
`a7c99303516f4e668f7488f172043392e23b9dfd`. The generated instruction sources are copyright
Harvey Mudd College, Oklahoma State University, UET Lahore and Habib University, under
Apache-2.0. The environment macros contain BSD-3-Clause code by Jordan Carlin and Sadhvi
Narayanan. Both licence texts accompany the binaries.
[Fixture provenance](crates/binary-jolt-prover/tests/fixtures/real/act4/README.md) ·
[Apache licence](crates/binary-jolt-prover/tests/fixtures/real/act4/COPYING.APACHE) ·
[BSD licence](crates/binary-jolt-prover/tests/fixtures/real/act4/COPYING.BSD)

## Sail RISC-V model

`third-party/sail-riscv-lean/` holds the Lean translation of the Sail RISC-V model that the
BinaryJoltQed theorems are stated against. The Sail compiler `rems-project/sail` at
`2ae2199f8890180a8f9653f6ea08e54cd9790220` extracted it from `riscv/sail-riscv` at
`266473f8b2872ac25f5cfaf5a4293d6421a40b5d`. Both projects use the BSD two-clause licence. The
tree and its generation inputs come from
[LayerZero-Labs/jolt-qed](https://github.com/LayerZero-Labs/jolt-qed) at
`063f99a9bee40b451403b118f18bb22da2f4f72b`, whose changes are under the Apache License,
Version 2.0. The compiler's notice covers the patch to the Sail compiler and the two support
files that the compiler copies into the tree (`FakeReal.lean` and `SpecializationV1.lean`). A
comparison with the compiler's source shows that these two files differ from it only in
replacing `THE_MODULE_NAME` with `LeanRV64D`. The model's notice covers the rest of the tree.
The package README lists the licence of every path, and
[`PATCHES.md`](third-party/sail-riscv-lean/sail-import/PATCHES.md) lists the departures from
upstream.
[Model BSD-2-Clause notice](third-party/sail-riscv-lean/LeanRV64D/LICENSE) ·
[Compiler BSD-2-Clause notice](third-party/sail-riscv-lean/LICENSE-sail-compiler) ·
[Provenance](third-party/sail-riscv-lean/sail-import/PROVENANCE.toml) ·
[Licences by path](third-party/sail-riscv-lean/README.md#licences)

## jolt-qed

`BinaryJoltQed/BinaryJoltQed/Hart/` adapts Lean proofs about the Sail RISC-V model from
[LayerZero-Labs/jolt-qed](https://github.com/LayerZero-Labs/jolt-qed) at
`063f99a9bee40b451403b118f18bb22da2f4f72b`, under the Apache License, Version 2.0. That folder
is under Apache-2.0 only. Each file names its jolt-qed sources, keeps their copyright lines and
lists its changes. `BinaryJoltQed/BinaryJoltQed/Refinement/M.lean` adapts jolt-qed's
division and value lemmas for the M extension and is also under Apache-2.0 only.
[Folder licence](BinaryJoltQed/BinaryJoltQed/Hart/README.md) ·
[Apache licence](LICENSE-APACHE)
