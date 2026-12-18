# The RISC-V hart

A hart is one hardware thread. These files describe the decoder, platform,
registers and memory of the hart that runs the guest program. Start with
[decoder agreement](Agreement.lean) and the [memory regions](Platform.lean).
The [refinement proofs](../Refinement.lean) use these facts to relate machine
steps to steps of the [generated Sail model](../../docs/sail/design.md).

## Checking the sources

The [import configuration](../../../third-party/sail-riscv-lean/sail-import/rv64d_jolt.json#L18)
records the upstream Rust tracer revision for the citations here. Compare the
decoder and memory rules with that revision. The [citation checker](../../scripts/citations/check_citations.py)
skips this directory because it checks the Rust sources selected by
[Cargo.lock](../../../Cargo.lock).

The [jolt-qed notice](../../../THIRD_PARTY_NOTICES.md#jolt-qed) identifies the
source of the adapted Lean files. Each file header lists its sources and changes.
This directory uses the [Apache License, Version 2.0](../../../LICENSE-APACHE) only.
