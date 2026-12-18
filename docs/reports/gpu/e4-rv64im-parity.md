# Epoch 4 RV64IM GPU parity

The strict RV64IM plan now includes BitZ, the sparse members of
`spartan.outer`, auxiliary WHIR and record checks. The macpro checks cover
planning, CPU proofs and host execution of the kernel arithmetic. Native
CUDA compilation, proof-byte parity and zero unexpected CPU spans still
need verification on an NVIDIA device.

## Execution and transcript

- `crates/binary-jolt-cuda/src/device/budget/rv64i.rs::Shape::rv64im`
  binds the program and family descriptor and sizes the two router batches,
  memory batches and cycle reduction from the admitted record counts.
  `crates/binary-jolt-cuda/src/capability.rs::proof_capability` rejects
  Zicclsm, Xgf128, Xbigint, Zbc, shared ticks and occupied Keccak partitions.
  Strict single-proof plans reject extensions beyond their selected
  configuration, continuations and advice. A strict stream plan accepts
  matching committed RV64I and RV64IM cuts and selects each cut's layouts
  from its family descriptor. Partial sessions still support otherwise
  admissible chunks and can use host advice.
- For cuts with M records, the strict session expands the committed rows
  once before BitZ. Cuts without M records expand at the outer batch. For each
  aligned tile, the host passes the placement coordinates as kernel arguments.
  The kernel decodes the cycle pointer and advice from the committed rows,
  gathers the operands and flags, and writes all five record words on the GPU.
  This removes the 40-byte host upload per live M record. Split projections
  and sparse members reuse the records through the outer batch. Only partial
  sessions without an expanded trace upload records from the host.
- `crates/binary-jolt-cuda/src/backend/outer/hosted.rs::Layout::prove`
  runs the lane, comparisons, REM decoders and auxiliary reduction in the
  same epoch 4 batch. Device kernels compute member rounds. The host reads
  back short round messages, interpolates polynomials and drives the shared
  recorder and transcript. The auxiliary reduction and opening share the
  committed device rows. No standalone late batch was added.
- `crates/binary-jolt-cuda/src/backend/memory/bytecode.rs::prove_bytecode`
  hosts every M record check in Bytecode. A singleton contributes an idle
  polynomial during the native rounds and emits its outputs without a round
  of its own. For committed programs the prover draws the static column point
  after the batch, in the verifier's order.
- A strict session refuses missing device stages. Partial sessions retain
  the CPU paths used by component tests. The native audit compares serialized
  proofs, checks each required stage count, counts sparse completions against
  the CPU proof's endpoints and rejects unexpected CPU spans.

## T26 arena budget

The host audit after the MX1 merge confirmed that both committed RV64IM
plans fit below the 31 GiB limit of 33,285,996,544 bytes.

| Mixed guest at log T 26 | Live M records | Planned bytes | Bytes below limit |
| --- | ---: | ---: | ---: |
| Stage audit | 81,920 | 18,556,009,472 | 14,729,987,072 |
| BitZ budget | 1,048,576 | 22,212,246,784 | 11,073,749,760 |

`crates/binary-jolt-cuda/examples/gpu_stage_audit/shape/tests.rs::mixed_rv64im_t26_full_arena_fits`
traces each loop, checks the opcode counts and uses the trace length before
T26 padding to size the outer patches. It builds the checked T26 header and
calls `Shape::rv64im` with the committed program and its admitted family
descriptor. The totals cover the full arena, including the derived bridge
capacities. This check plans allocations without proving at T26 or measuring
device memory use.

## S0.2 follow-ups

Rule 38b defers both host map preparations from P1 #2 to S0.2. Step 2 leaves
both paths unchanged.

- `crates/binary-jolt-prover/src/bitz/bridge/committed.rs::G2Run::prefix_members`
  builds the router prefix gather tables from host columns and pointers.
- `crates/binary-jolt-cuda/src/device/schedule/router_cycles/hosted/image.rs::Builder::pushed`
  prepares cycle spans and packs the corresponding weights on the host.
  `Builder::pushed_cycles` checks and shares the cycle maps.

## Host verification

After merging `461b884433`, I ran the CUDA crate on macpro with
`test-utils` enabled. Nextest passed 1,168 tests across all targets and
skipped 12. Both strict plans refused advice at planning and ingress, and
refused host advice commitment, reduction and opening. The partial sessions
produced proofs that verified with advice required.

The CPU stage audit verified matching cold and warm proof bytes at T18
for `counting_loop`, `mixed_rv64im`, `real_sha2`, `real_btreemap`,
`real_dense_m` and `eth_geometry`.

Before the merge, all 210 selected BitZ prover tests passed.
The host kernel model checked packing and splits for all 13 M opcodes,
including mixed 32-bit and 64-bit advice in interleaved and separate cells.
The native multilevel tests require the witness gather to launch with zero
host-to-device copy bytes in `bitz.witness.payload`. That assertion still
requires an NVIDIA device.

## Earlier CPU stage audit

Before the sync, the CPU audit verified cold and warm proofs for the five
workloads below, the singleton at log T 18 and the auxiliary case at log T 16.

| Workload | Live M records at log T 18 | Live M records at log T 20 |
| --- | ---: | ---: |
| `mixed_rv64im` | 16,384 | 16,384 |
| `real_sha2` | 0 | 0 |
| `real_btreemap` | 0 | 0 |
| `real_dense_m` | 10,235 | 40,955 |
| `eth_geometry` | 12,285 | 49,149 |

The native public and committed tests require one expansion, one resident
outer batch, one BitZ run, the applicable memory and router batches, cycle
reduction, zero memory fallbacks and exact CPU proof bytes. The host driver
cannot establish those native results. The T26 budget checks do not run
T26 proofs.
