# Epoch 4 RV64I and RV64IM continuations

The CUDA backend now accepts admitted, committed RV64I and RV64IM
continuation chunks under one strict stream plan. The host tests verified
CPU proof and certificate bytes, stream composition and arena planning.
Native CUDA compilation and device parity still need a Linux GPU run.

## Execution across cuts

- `crates/binary-jolt-cuda/src/device/budget/continuation.rs::Shape::continuation`
  reserves the maximum trace and auxiliary WHIR requirements across cuts.
  Each distinct family descriptor selects its own memory, router, reduction
  and BitZ layouts. Snapshot slots and advice rows stay separate from the
  working tables. Ingress checks the static geometry, hash suite, family
  descriptor and whether the execution has a continuation boundary.
- A cut with M records expands its trace before BitZ and reuses it in the
  outer batch. Bytecode hosts every M record check, including singletons.
  A record-free cut expands at the outer batch. A strict session refuses
  a missing device stage. The device tests compare serialized proofs and
  snapshot certificates with CPU results and check per-cut stage counts,
  memory fallbacks and lease release.
- Step 2 eliminated the 40-byte upload per live M record on the strict
  resident path. For each aligned tile,
  `crates/binary-jolt-cuda/src/bitz/compact/records/folded/witness.rs::NativeLayout::pack`
  passes the record placement to the kernel. The kernel decodes pointers
  and advice from committed rows and gathers operands on the device.
  The native tests require zero host-to-device bytes in `bitz.witness.payload`.
  Partial sessions without an expanded trace still upload records.
- The session caches selected expansion, outer, memory and router inputs
  across cuts. After the initial checkpoints, the host sends changed
  register values, RAM carries and tape offsets. Each warp applies its
  segment's changes before replay. The next cut uses its own packed witness
  and the resident boundary snapshot. It does not download and re-upload
  the preceding trace.
- The native tests require one CUDA launch per level-zero scalar challenge
  for advice at word exponents 5–9 and unsampled snapshots at exponents
  5–13. The advice cases include both 101 and 104 bytes at exponent 5.
  A separate CUDA test requires a graph launch inside the level-zero
  affine fold for advice at exponents 10–13. All these tests reject any
  `cuda.whir.open.host_fold` span.
- The host model matched CPU advice openings and snapshot certificates at
  every word exponent from 5 through 13. It recorded the expected scalar
  or affine fold kernel and no downloads of packed rows. Native verification
  is pending.

## Advice and exclusions

**Advised Block 25698189 is deferred to S0.4 for Zicclsm.** The admitted
advice fixture uses mask 19 (RV64IM + Zicclsm, with Xkeccak enabled).
The tests verified that its CPU proofs compose and that GPU planning
returns `CapabilityMiss::ZicclsmControl`. Both continuation planners check
Zicclsm before occupied Keccak partitions, even when mask 19 has a live
Keccak port. The block itself was not replayed.
The unlisted pure RV64IM advice admission still fails, as required by
`crates/binary-jolt-recursion/src/block_stream/tests.rs::block_stream_rejects_unlisted_rv64im_admission`.

The advice commit, reduction and opening hooks remain available. Host tests
cover the advice region in a mixed stream plan and compare scheduled
reduction rounds with scalar sumcheck. Both native advice tests compare all
three hooks against the CPU. Xgf128, Xbigint, Zbc, shared Keccak ticks and
occupied Keccak partitions retain typed capability refusals.

## S0.2 follow-ups under Rule 38b

Finding #2 remains open for S0.2. The following transfer costs still need
a native measurement and a comparison across cuts.

- **Static bytecode reupload.** The review estimated 48 MiB per cut for
  the program it examined. The cache covers encoded rows, but
  `crates/binary-jolt-cuda/src/device/schedule/bytecode/host_public.rs::CompactPublic::build`
  packs two more fields per row alongside challenge-dependent tables.
  `crates/binary-jolt-cuda/src/device/schedule/bytecode/job.rs::BytecodeLayout::upload_tables`
  uploads that buffer on each cut.
  `crates/binary-jolt-cuda/src/device/schedule/router_cycles/image.rs::RouterCyclesImage::compile_resident`
  also rebuilds endpoint fields. S0.2 should separate reusable program data
  from weights and lifts that change with the transcript.
- **Sparse RAM upload.** Each cut stages initial address and word pairs
  through `crates/binary-jolt-cuda/src/device/schedule/ram/input.rs::RamInitial::stage`.
  Measure this traffic separately and evaluate reusing the resident
  boundary state for unchanged words.

## Host checks on macpro

| Check | Result |
| --- | --- |
| CUDA, prover, PCS and recursion, all targets | Locked Clippy passed with warnings denied, including a separate CUDA run with test utilities. |
| Earlier CUDA crate run, all targets with test utilities | 1,168 passed, 12 skipped. |
| Continuation advice and snapshot filter | Both advice tests and the snapshot lease test passed. |
| Recursion | All three tests selected by the continuation, advice and mask filter passed. |
| Earlier continuation CPU audit at log T 10 | Two RV64IM proofs and one boundary certificate composed successfully. |
| CUDA library and stage audit after the MX1 merge | Nextest passed 797 library tests and 24 audit tests. It skipped 12 ignored tests. |
| Prover library after the MX1 merge | Nextest passed 381 tests and skipped one ignored test. |
| Continuation budget at log T 26 after the MX1 merge | The full and filtered audits both reserved 19,122,807,808 bytes (17.81 GiB), leaving 14,163,188,736 bytes under the 31 GiB limit. |

The budget uses M-record domain exponents 18 and 16, auxiliary row exponents
14 and 11, and three snapshot slots for up to 2^20 words each. This is a
planning estimate. The audit did not execute a T26 proof.

An earlier supplemental host Clippy run enabled the CUDA Rust configuration for all
CUDA crate targets with test utilities and probes. It temporarily excluded
the Linux-only huge-page hint and restored the source afterward. Cargo
reported the existing duplicate bench and test target for `real_programs`.
The host check did not compile or link CUDA kernels. Native proof bytes,
transfer volumes, fallback counters and sanitizer results remain unverified.
