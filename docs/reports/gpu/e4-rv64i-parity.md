# Epoch 4 RV64I GPU parity

The strict RV64I plan for the committed T26 counting loop reserves
**18,532,452,352 bytes**. That leaves 14,753,544,192 bytes under the
31 GiB limit (33,285,996,544 bytes). The macpro tests check admission and
proof bytes with an emulated driver. In the earlier RTX 5090 audit, all
12 counting-loop runs through T26 matched CPU proof bytes and reported
zero CPU fallback spans. Those runs predate the S0.2 changes below.

## Native CUDA test selection

In PR #1126's first RTX 5090 run, all 290 native CUDA tests passed. The
12 failures were host tests that use `fake_device`. They carry an `E3e`
ignore reason because the device kernels still reject configurations
with one-cycle `Xgf128` records. During archive discovery and execution,
`native-cuda` excludes only those 12 exact test names from
`--run-ignored only`. All 290 native tests and any new ignored device
tests run automatically.

## T26 arena budget

`crates/binary-jolt-cuda/src/backend/outer/tests.rs::rv64i_t26_arena_budget`
checks the counting-loop statement at 2^26 cycles. It reuses the halted
program's final PC and RAM geometry, then derives the T26 placement and
WHIR opening from the checked statement. It calls `Shape::rv64i` with the
program's padded bytecode, the default expansion capacity and 16,384 outer
patches. The test checks that the arena admits the WHIR commitment and
includes the image batch. The byte count comes from `fits` on that exact
shape. Planning requires neither a full T26 witness nor a GPU allocation.

## Session and proof plan

- `crates/binary-jolt-cuda/src/device/budget/rv64i.rs::Shape::rv64i` checks
  the program, trace placement, expansion capacity, opening context and
  hash suite before planning the arena. It declares WHIR, expansion,
  resident outer, both routers, memory read and value, bytecode and
  cycle reduction. A committed program also needs the image batch.
  The budget module, device module and crate root expose the planner
  and its typed errors.
- `crates/binary-jolt-cuda/src/capability.rs::proof_capability` preserves
  the errors for Xgf128, Zicclsm, shared ticks, occupied Keccak partitions
  and unsupported memory members. It rejects Xbigint and Zbc even with
  empty tables. Partial sessions still accept empty Xkeccak tables.
  The strict RV64I plan rejects all extensions.
- `crates/binary-jolt-cuda/src/device/budget/rv64i.rs::Shape::check_binding`
  checks each stream chunk against the planned geometry, hash suite,
  family descriptor and snapshot slots. A strict single-proof plan refuses
  continuation headers before device work. The regression tests also check
  that a partial session produces the same verified bytes as the CPU for
  each chunk.
- Strict single-proof planning and ingress reject advice descriptors even for a
  single chunk. The session also checks its host policy before dispatching
  advice commitment, reduction or opening to the CPU.
  `crates/binary-jolt-cuda/src/backend/outer/tests.rs::strict_rv64i_refuses_single_advice`
  checks each refusal and verifies the partial session's proof with advice
  required.
- `crates/binary-jolt-cuda/src/backend/memory/composite.rs::SourceLayout::prepare`
  returns a `memory.source` capability error when a strict session lacks
  resident expansion. The guard precedes the host cycle reader, word lift
  and bulk uploads of operands, increments and the RAM trace. Read and
  Value share this guard. Bytecode hosts M records, including singletons.
- `crates/binary-jolt-cuda/src/backend.rs::CudaSession` checks the program
  digest, layout and cycle exponent at ingress. The existing epoch 4 prover
  still orders the transcript draws. The outer, router slots and cycles,
  memory read, image, value and bytecode, and reduce modules now check
  whether the session permits a CPU batch before entering one. The strict
  plan also refuses host splitting of the outer lanes. Partial plans made
  with `Shape::new` retain the mixed execution used by stage tests.
  The image model in the memory tests explicitly permits its host route.
- `crates/binary-jolt-cuda/src/backend/outer/tests.rs::rv64i_session_matches_cpu_bytes`
  verifies and serializes the CPU and session proofs. It covers counting
  loops in public and committed modes and a committed byte copy. The CUDA
  build requires one run per applicable batch, resident outer inputs and
  zero memory fallbacks. The emulated driver cannot read kernel results.
  The host test checks strict admission and wrong-size rejection, then uses
  a partial shape for ingress, expansion and modeled cycle reduction. It
  checks the exact host and device counts for that shape.
- The GPU stage audit example uses the same planner in its shape and runner
  modules. The stage report and fallback modules compare planned and executed
  counts, check transfers and launches, and reject unexpected CPU spans even
  at T18. The example documentation and its shape and stage report tests
  cover the counting loop, missing and duplicate batches and a CPU span.

## S0.2 stage attribution under Rule 38b

The audit counts CPU fallbacks separately from planned host work. A proof
with zero fallbacks can still include CPU computation.

- **Irregular outer patches.**
  `crates/binary-jolt-cuda/src/backend/outer.rs::ResidentOuter::prepare`
  launches the GPU kernels that build the patches. The host reads back a
  16-byte status. The patch rows and flags stay on the GPU.
- **BitZ witness.** Only cases with integer records run these stages.
  `crates/binary-jolt-cuda/src/bitz/compact/records/folded.rs::FoldedRecordLayout::stage`
  packs the resident payload on the GPU without host transfers. The audit
  classifies `bitz.witness.payload` as device compute and
  `bitz.witness.metadata` as a host-to-device transfer. The metadata upload
  counts toward transfer bytes and requires no kernel launch.
- **Static WHIR round 0.**
  `crates/binary-jolt-pcs/src/open/static_open.rs::static_source` uses the
  host codeword, Merkle tree and rows.
  `crates/binary-jolt-pcs/src/open/static_open.rs::static_first_round`
  still computes the first bridge round on the CPU.

## Earlier verification on macpro

I merged `private/epoch/4-gpu` at `c04df2148e` and used `rfslot` with
`CARGO_TARGET_DIR=../.target-rf-gpu-e4-rv64i-parity`. The build used
`test-utils` without the `cuda` feature for the CUDA crate tests.

| Check | Result |
| --- | --- |
| Workspace formatting | Passed. |
| Clippy with warnings denied | Passed for all targets of the CUDA, prover and PCS crates, and separately for CUDA with `test-utils`. |
| Focused regressions and budget | All five passed, including continuation admission, missing expansion, empty extensions, RV64I proof bytes and T26 planning. |
| All CUDA crate targets with `test-utils` | 1,161 passed across 33 binaries, 12 skipped. |
| PR style and documentation citations | Passed. The checker verified 2,449 citations in 65 files. |
| CUDA inventory | 79 tests, 6 skipped, no failures. |

To reproduce the exact budget on macpro with the slot wrapper on `PATH`, run

```bash
export CARGO_TARGET_DIR="$PWD/../.target-rf-gpu-e4-rv64i-parity"
rfslot cargo nextest run --locked -p binary-jolt-cuda --features test-utils --lib --no-capture -E 'test(rv64i_t26_arena_budget)'
```
