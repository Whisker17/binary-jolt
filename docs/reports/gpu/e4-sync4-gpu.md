# Epoch 4 GPU sync

## Refresh through #1111 and #1110

Three merges brought the branch up to date with both base heads.

| Merge | Second parent |
| --- | --- |
| `b76aa86265b01d093dc1c2a9a0d46661b2122569` | `private/epoch/4` at `f16e86f122e80d7e7b7d170d0a8c04a2b788e605` |
| `fdb5ac5c63681ae2fcd95cf284121ce7bcaf1693` | `private/feat/binary-jolt` at `23cbea7d489c633c5c2ca3c49c084d9b8f8cc857` |
| `87bef207fd39153795b7350072f9d11d312dd3e9` | `private/epoch/4` at `835b1df7c23b3d3916a3e92bc8d52903206f91c4` (#1111) |

Git confirmed both tips and `5b8ea228617fb81a110d42855c67c016fd9f04eb`
as ancestors. The epoch 4 plan matches the first merge's second parent.

- Scheme T uses five components. Both weight calculations in `first.cuh`,
  the host lookup contract and the emulated decoder use θ⁴ for comparison
  flags. The host lookup compiled as C++17. Hosted members still require a
  CPU outer batch. The full-device audit rejects that fallback.
- The audit records the results of `reduce_cycles_work()` and `bitz_runs()`
  and rejects missing required completions. It checks integer arithmetic
  when `requires_device_bitz()` holds and auxiliary launches when the proof
  has an auxiliary opening.
- The compact binary read test now passes the same value-cycle point to both
  calls to `tensor_claims`, including the call with zero coefficients.

### Refresh checks

Three field accesses from #1064 caused E0615. Both sides of the layout comparison in
`crates/binary-jolt-verifier/src/proof/advice_admission_tests.rs::scoped_shape_plan_binds_live_counts_after_lookup`
now call `CheckedInputs::bigint_arithmetic()`. The cache comparison in
`crates/binary-jolt-verifier/src/statement/tests/registration.rs::catalogue_shape_cache_matches_uncached_admission`
calls the same method and retains the fallback to prepared integer arithmetic.

The generator `gen_verifier_data --stage catalogue --write` refreshed the
single source SHA-256 for
`crates/binary-jolt-verifier/src/admission/descriptor/rows.rs::catalogue_for_suite` at `deeeb4c22288f8c1f5669e4d28d97fa56da687fa`
(`deff7bda` -> `5de62272`, `pub(super)` -> `pub(crate)` for `#1064`
registration tests under `test-utils`), and
`specs/binary-jolt-epoch-artifacts.json` updated the matching manifest pin
(`4e07f65e` -> `01b0dbd9`). All 12 listed assets, all 112 identity digests,
all other 28 verifier sources, and all other 133 epoch artifacts remain
unchanged.

Three verifier fixes aligned `#1064` scoped bigint placement and registration
tests with Epoch 4 `FamilyDescriptor` arithmetic ownership and `K1` bounds:

- `crates/binary-jolt-verifier/src/statement/bigint.rs::prepare_bigint_shape`
  syncs `arithmetic.plan.committed_bits` from the bound `integer_placement`
  after `bind_bigint_counts` for scoped unpinned shapes.
- `crates/binary-jolt-verifier/src/statement/bigint/shapes.rs::bind_shape_counts`
  rebuilds `arithmetic.sparse` via `SparseGeometry::new` after binding live
  counts, and gates `of_bigint_single` under `#[cfg(all(test, feature = "test-utils"))]`.
- `crates/binary-jolt-verifier/src/statement/tests/registration.rs` uses
  `FamilyEntry::exponent_entries` and `FamilyEntry::exponent_slots` across
  the two Keccak exponent slots and updates
  `joint_integer_hit_skips_placement_and_miss_keeps_error_order` to trigger
  the Epoch 4 `K1` pre-placement guard (`FamilyExponent { exponent: 33, .. }`)
  plus a `WorkScope` search-count check on `admit(17, u64::MAX)`.

### Refresh verification (`macpro`)

- `binary-jolt-verifier --lib`: 693 passed, 0 failed, 1 skipped.
- `binary-jolt-verifier --features test-utils --lib`: 828 passed, 0 failed, 2 skipped.
- `cargo clippy --locked -p binary-jolt-verifier --all-targets -- -D warnings`: passed.
- `cargo clippy --locked -p binary-jolt-cuda --all-targets -- -D warnings`: passed.
- `cargo run --locked -p binary-jolt-planner --features test-utils --bin gen_verifier_data -- --stage catalogue --check`: 122 passed, 0 failed, 109 deferred (`manifest.freshness` passed).

## Original sync

Merge `096cec61fb74c4d6c1dcb7cbb25e0db4cb71368b` joins the repaired epoch 4 head `5b8ea22861` and `feat/binary-jolt` at
`90a572583e`. The common ancestor was `a3e3f2c8d`. The 40 conflicted paths
matched the supplied list.

### Resolution

- **Verifier (10)**. We kept epoch 4 statements, IntegerM and bigint envelopes,
  admission limits, partitioned Keccak claims and native-first member order.
  The incoming shape cache counts both Keccak wire slots. The registration
  check uses the epoch 4 production block predicate.
- **Recursion (5)**. We kept the advised stream, public input, chunk cap and
  scoped node shape. We integrated the backend, timing and wire hooks and the
  optional CUDA stress example. The advice-only wrapper converts the input
  allocation to advice when needed. The epoch 4 catalogue admits masks 19 and
  51 for the advised benchmark. The cross-cut M workloads use mask 19 and a
  separate check exercises refusal of the unlisted pure M row.
- **Keccak and manifests (4)**. We kept the epoch 4 trap inventories and both
  manifests. All 134 artifact hashes matched. Of 29 verifier source hashes,
  28 matched. Git merged a visibility change in
  `crates/binary-jolt-verifier/src/admission/descriptor/rows.rs::catalogue_for_suite` at `deeeb4c22288f8c1f5669e4d28d97fa56da687fa`.
  We left that auto-merged source and the epoch 4 baseline unchanged.
- **Prover (8)**. The host retains the B1, W2, W3, B2, E3 and KR challenge
  sequence. The device hooks supply arithmetic, advice, snapshots and record
  checks. Hosted members use their individual round degrees and tail offsets.
  The router passes the vector prover with the transcript.
- **CUDA (12 plus automatic merges)**. We kept the split audit example and
  removed the old entry file, standalone late kernels, Rust modules and preload
  calls. The native arithmetic path returns split-bound leaves to the host.
  The host reduces auxiliary rows in the outer batch and the device retains
  the WHIR oracle for opening. Capability checks reject unsupported proof
  shapes, including Zicclsm control. Hosted outer work uses the epoch 4 CPU
  implementation and records the decline. Router fixtures use the epoch 4
  continuation column and packed layouts. Follow-up `f56886dc3e` uses the
  checked memory batches directly. The Zbc fixture checks for a typed refusal
  with zero session work and compares the explicit host proof with the CPU
  proof. The audit checks auxiliary commit and opening launches. It reports a
  hosted outer as CPU work and fails a full-device benchmark on that route.
  The audit rejects the T26 Ethereum proof geometry when the canonical row
  lacks the required RAM and image masks. The arena estimate remains available.
- **Lockfile (1)**. Cargo updated the epoch 4 lockfile during the workspace
  check. It added the optional CUDA dependency of the recursion crate.

### Original verification

All Cargo commands ran on macpro under
`../../jolt-binary-research/refactor/tools/rfslot` with the dedicated target
directory `CARGO_TARGET_DIR=../.target-rf-e4-sync4-gpu`. Both paths are relative to the worktree.
The checks used the macOS host and emulated driver. We did not run native
CUDA kernels.

| Check | Result |
| --- | --- |
| `cargo check --workspace` | Failed. The final run stopped at 30 errors in `software-sha2-chain-guest`. An earlier run with `--message-format short` also found 30 errors in `software-sha3-chain-guest`. The `jolt::provable` expansion references unavailable Jolt host symbols. |
| `cargo check -p binary-jolt-cuda --all-targets` | Passed after adapting the memory batches, router layouts and audit descriptor. |
| `cargo test -p binary-jolt-cuda --lib` | 793 passed, 0 failed, 12 ignored by the suite. The first runnable suite had one Zbc failure. |
| GPU stage audit example | 18 passed, 0 failed. |
| Verifier unit selection | Compilation failed before any tests ran. The zero-coefficient call in `crates/binary-jolt-verifier/src/stages/link/binary/descriptor/tests.rs::large_compact_binary_reads_preserve_both_table_halves_and_cross_block_targets` omits the epoch 4 value-cycle argument. |
| Verifier integration tests | 15 passed, 0 failed. |
| Prover unit selection | 26 passed, 0 failed, 354 outside the selection. |
| Recursion block stream | 16 passed, 0 failed, 23 outside the selection. |
| Quick lints | All 24 checks passed after the formatting and fixture fixes. The script verified 2,410 symbol citations. Its 201 Python tests and 11 Lean generator tests passed. |

The guest fixtures and the verifier test are outside the assigned files.
The index has no unmerged paths. Git confirmed that `f43c64967c` and
`90a572583e` are ancestors of the current head. The root `report.md` matches
the second parent byte for byte. No branch was pushed and no PR was opened.

### Test selections and lint command

The slot wrapper covered the whole lint script, including its Cargo calls.
The temporary directory stays inside the worktree. The Git boundary prevents
the checker from treating its untracked temporary fixtures as this checkout.

```bash
cargo nextest run --cargo-quiet -p binary-jolt-cuda --features test-utils --example gpu_stage_audit --no-fail-fast
cargo nextest run --cargo-quiet -p binary-jolt-verifier --lib -E 'test(stages::hosted::) | test(bitz::prepared::) | test(admission::descriptor::joint::) | test(stages::link::keccak::) | test(proof::integer_envelope::)'
cargo nextest run --cargo-quiet -p binary-jolt-verifier --features test-utils --test round_transcript --test continuation_gate --test port_calls
cargo nextest run --cargo-quiet -p binary-jolt-prover --lib -E 'test(bitz_backend_) | test(stages::hosted::) | test(bitz::sparse::tests::) | test(bitz::auxiliary::) | test(native_device_endpoint)'
cargo nextest run --cargo-quiet -p binary-jolt-recursion --features test-utils --lib -E 'test(block_stream::tests::)'
TMPDIR="$PWD/target/sync4-tmp" GIT_CEILING_DIRECTORIES="$PWD/target/sync4-tmp" QUICK_LINTS_BASE=f43c64967c QUICK_LINTS_HEAD=HEAD bash scripts/ci/quick-lints.sh
```

### Round 2 review fixes

- Restored `docs/design/epoch-4/admission.md` to `private/epoch/4` (`835b1df7c2`).
- Updated `crates/binary-jolt-cuda/src/backend/outer/tests.rs::resident_outer_matches_cpu_bytes`
  and `crates/binary-jolt-cuda/src/backend/continuation/tests.rs::device_resident_snapshot_stream_advised_matches_cpu`
  so supported RV64I/RV64IM routes verify CPU-byte parity while unsupported
  mask-63 and Zicclsm configurations assert typed `CapabilityMiss` refusals
  with zero device ingress work.
- Updated `crates/binary-jolt-verifier/src/proof/advice_admission_tests.rs`
  (`scoped_shape_plan_binds_live_counts_after_lookup` and
  `scoped_typed_hit_skips_placement_and_keeps_error_order`) to use
  `[0, 0, 16, 0, 0, 0, 16, 17]` matching `K1` generated leaf keys.

### Round 4 merge through #1120

Merged `private/epoch/4` at `38fc806cb6` (#1116 and #1120) into `65e154b77b`.
CUDA keeps the native read and value batches. Bytecode now hosts singleton
and multi-row M checks and draws the static column point immediately for
committed programs. The verifier passes grouped claims to sync4's existing
terminal plan. The outer and continuation refusal tests match `65e154b77b`.

On macpro, 1,236 CUDA crate tests passed and 12 were skipped. The bytecode
schedule matched the CPU transcript for a zero-round record. We did not
run native CUDA kernels.

Merged `private/epoch/4` at `016a1bfa79` and removed the CUDA v1 runtime and tests from the GPU branch (#1121).
CUDA v2 retains the folded outer and resident kernels and the session refusal tests.
