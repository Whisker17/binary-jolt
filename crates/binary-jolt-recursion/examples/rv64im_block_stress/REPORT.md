# CUDA stress runner for Ethereum block 25698189

The stress runner scouts an admitted continuation of the block, sizes one
CUDA arena for the stream, and uses the same session for genesis advice,
boundary snapshots, trace proofs and snapshot certificates. The verifier
checks each chunk receipt and then verifies the joined execution against the
block statement. Build with `--features test-utils,cuda-plan` to plan from
macOS. Build with `--features test-utils,cuda` on Linux for device execution.

## Routes and guest layout

The runner has two modes, and each mode fixes its configuration and memory
layout (`rv64im_block_stress.rs::guest_profile`).

- **Admitted route** (default, `--plan-only`, `--cuda` and `--prove`). The
  runner needs the advised chunk route, and only that route requires Zicclsm:
  `route.rs::DescriptorFields::classify_route` assigns `AdvisedChunks` only to
  a Zicclsm configuration. Pure RV64IM continuations still exist on the
  unadvised `Single` route, which `RegistrationDescriptor::permits_chunk_roles`
  allows for any configuration with M (test
  `configured/continuations.rs::absent_m_families_round_trip_with_program_context`).
  The runner therefore admits the RV64IM + Zicclsm + Xkeccak benchmark row
  (`continuation_advice_benchmark` of `RV64IM_ZICCLSM_XKECCAK`) under
  `DescriptorPolicy::experimental()`. The
  guest uses the shared Ethereum block layout
  `crates/binary-jolt-recursion/src/ethblock_memory.rs::ETHEREUM_BLOCK_MEMORY`:
  a 32 MiB untrusted advice region and at most 80 output bytes. The former
  128 MiB advice region exceeds admission's cap, so the ELF must be linked for
  the shared layout.
- **Source-only mode** (`--source-only`). The runner traces the block with the
  source tracer under RV64IM and requests no admission. It keeps the
  standalone RV64IM guest's 128 MiB advice region, because that guest fixes
  its advice and output addresses at `0x70000000` and `0x78000000`.

Both modes accept either output length the guest writes: the 72-byte result
(state root, block hash and little-endian gas used) alone, or followed by an
8-byte zero phase word, 80 bytes in all. Any other suffix, a short output or a
changed byte is a mismatch (`rv64im_block_stress.rs::matches_output`). The
test `stress_runner_accepts_both_output_lengths` derives the output address
from each mode's layout and runs both lengths in admitted, source-only and,
with `cuda-plan`, host-only CUDA planning modes.

## Device budget

The scout derives the committed trace rows and integer record domain from
each cut's admitted family placement. It derives the outgoing snapshot
exponent from the nonzero RAM extent. The planner reserves one arena for
the cuts' native memory, router, cycle reduction, and BitZ batches. The
cuts reuse working tables while the trace and BitZ auxiliary commitments,
genesis advice, and three snapshot slots have their own reservations.
The planner rejects an arena over 31 GiB before device allocation.

The scout bounds the expansion tape by one word per admitted cycle and at
most one more for the transition into padding. The RV64IM replay can need a
`NextPC` patch where a nonterminal cut retains its real successor before
the first padding row. The planner sizes the shared tape and patch tables
for the largest bounds and checks that the inputs fit the pinned upload
slot.

The arena packer tries placement orders by lifetime start, table size, and
lifetime length. It keeps the smallest result and preserves each declared
lifetime. BitZ reuses a forest's dense node buffer for the second packed
bind bank. A packed layer reads from the subset table and a dense layer
rebuilds its nodes before binding in place.

The measurements below come from the runner's former pure-RV64IM route on
the 128 MiB layout. They have not been repeated on the admitted RV64IM +
Zicclsm + Xkeccak route.

The budget scout matched the expected block output and traced 2,264,932,138
cycles in 34 chunks. Every cut used bytecode exponent 19 and RAM exponent 26.
Each of the 33 outgoing snapshots used exponent 26. Per-chunk M counts ranged
from 2,134 to 11,030,973, with record-domain exponents from 12 to 24. When a
chunk used a BitZ auxiliary oracle, its row exponent ranged from 9 to 22.
A plan computed on the macOS development host reserved 29,618.50 MiB, leaving
2,125.50 MiB under the device cap. A second scout run planned 29,234.50 MiB, leaving 2,509.50 MiB
under the same cap. All 34 cuts fit within the shared capacity of 67,108,864
tape words and 16,384 patches. The tape bounds ranged from 50,339,627 to
67,108,864 words, and the patch bound was zero for every cut. The second run
reported `strict_fit: true` and an empty `planned_host_stages` array in
`target/stream-verify/block25698189-plan-r2.jsonl`.

The `chunk_plan` records show each cut's geometry, tape and patch bounds,
the corresponding capacities, and the bytes of the shared arena. The
`block_plan` record gives the planned peak and whether the strict plan fits. The
`chunk_proof` records report seal, wire and receipt times, plus CUDA work and
cumulative memory fallback counters. The `block_proof` record reports the
elapsed stream time through final join verification.

With `--verify-parity`, the runner first proves and verifies the same block
on the CPU. It compares each CUDA chunk's canonical proof and incoming seam
certificate with that baseline. The JSON records include
`proof_bytes_equal` and `certificate_bytes_equal`. Genesis reports
`certificate_bytes_equal: null` because both certificates are absent. The
last record includes the certificate count after successful join
verification. For Block 25698189 on the former route, a complete run
compared 34 proofs and 33 certificates.

The `planned_host_stages` array reports inner stages that lack a CUDA
layout or enough expansion capacity for any cut. The `--strict-gpu` flag
checks this array before opening the device and checks the stage counters
as each proof completes. The CUDA prover returns an error if a snapshot
column evaluation has a missing or consumed lease. Committed WHIR openings
still compute the static bridge on the host in
`crates/binary-jolt-pcs/src/open/static_open.rs::static_first_round`.

## Plan and prove the block

Set `BLOCK` to the directory containing the raw block files and `ELF` to a
guest built for the shared 32 MiB layout. Run the scout on macOS to check the
output and plan the CUDA arena.

The shared layout is necessary but not sufficient for CUDA. The CUDA planner
also needs every cut to contain only native and M records. The runner calls
`continuation_plan.rs::ExpansionCounts::native_rv64im_bound` and
`continuation_plan.rs::AdvisedStreamPlan::new`, and both reject a cut with
straddle or Keccak records, even though the admitted configuration allows
them.

```sh
BLOCK=/path/to/blocks/25698189
ELF=/path/to/shared-layout-guest.elf
cargo run --release --locked -p binary-jolt-recursion --features cuda-plan,test-utils \
  --example rv64im_block_stress -- --plan-only \
  --elf "$ELF" \
  --input "$BLOCK/input.bin" --expected-output "$BLOCK/expected.bin"
```

On an x86-64 Linux host with the CUDA toolkit, use the command below.
Add `--prove` to prove and verify the block on an RTX 5090. Add
`--prove --verify-parity` to compare the CUDA proofs with the CPU proofs.

```sh
BLOCK=/path/to/blocks/25698189
ELF=/path/to/shared-layout-guest.elf
RUSTFLAGS="-C target-feature=+avx2,+pclmulqdq" \
  cargo run --release --locked -p binary-jolt-recursion --features cuda,test-utils \
    --example rv64im_block_stress -- --cuda \
    --elf "$ELF" \
    --input "$BLOCK/input.bin" --expected-output "$BLOCK/expected.bin"
```

To check only the block output with the standalone RV64IM guest, run the
source tracer instead. This mode needs no CUDA feature.

```sh
cargo run --release --locked -p binary-jolt-recursion --features test-utils \
  --example rv64im_block_stress -- --source-only \
  --elf /tmp/jeth-rv64im-guest.elf \
  --input "$BLOCK/input.bin" --expected-output "$BLOCK/expected.bin"
```

## Verification

The host continuation tests cover mixed M-record and record-free cuts and
check that Boolean advice challenges preserve the planned reduction bank
geometry. The CUDA parity fixture compares proof and certificate bytes
on a four-cut stream and checks work counters for each native stage.
