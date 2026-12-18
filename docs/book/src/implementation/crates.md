# Crate map and data flow

Binary Jolt is a Cargo workspace of `binary-jolt-*` crates built on the modular crates of upstream
Jolt. This chapter says what each crate is for, states the rules that shape the dependency graph,
and follows a guest program through the crates to a verified proof.
[Architecture](../protocol/architecture.md) describes the same pipeline at the protocol level.

## The crates

The table lists the crates with foundations first and applications last. The workspace
also holds guest crates that serve as test fixtures and benchmarks.

| Crate | Role |
| --- | --- |
| `binary-jolt-xbigint` | The Xbigint instruction catalogue. It has no dependencies and builds without `std`, so guest code and the decoder share one definition. |
| `binary-jolt-keccak-f` | Keccak-f[1600], scalar and SIMD, single-state and lane-transposed. |
| `binary-jolt-integer` | Arithmetic modulo a prime chosen at proof time, and primality tests, for BitZ. It is not constant-time, because every value it handles is public. |
| `binary-jolt-isa` | RV64 instruction profiles, instruction and ELF decoding, and the row format the tracer emits. |
| `binary-jolt-transcript` | The Keccak duplex behind every Fiat–Shamir transcript, proof-of-work grinding and the transcript schedule. |
| `binary-jolt-arith` | The bit-level constraint system: configurations and extensions, the bytecode encoding, the layout of the committed table, per-cycle facts, the precompile family catalogue and the Spartan lane relation. |
| `binary-jolt-keccak-gkr` | The GKR reduction for batched Keccak-f[1600] over \\(\mathbb{F}\_{2^{128}}\\). The verifier is the default; the prover sits behind a feature. |
| `binary-jolt-keccak` | Runs the Keccak GKR reduction on a transcript the caller owns, and holds the RISC-V verifier guest that recursion builds on. |
| `binary-jolt-kernels` | The packed-bit sum-check cores. They take tables and points, not relations. |
| `binary-jolt-tracer` | Source tracing on the upstream RISC-V emulator, chunked trace delivery, and segment tracing for long executions. |
| `binary-jolt-verifier` | The trust boundary and the owner of the protocol: the statement, admission, the proof and key formats, the stage relations, the transcript order, the WHIR verifier and continuations. It also compiles for an RV64 guest, for recursion. |
| `binary-jolt-pcs` | The WHIR prover for the committed table: the additive NTT, Merkle trees, commitment, opening and continuation snapshots. |
| `binary-jolt-planner` | The offline planner that searches and certifies WHIR schedules and writes the release certificates. |
| `binary-jolt-lean-gen` | Renders the Rust protocol tables as Lean data for the formal development. Its tests fail when the committed Lean files drift from the Rust tables. |
| `binary-jolt-prover` | The staged prover: the packed witness, the batch stages and their kernel adapters, commitment orchestration, BitZ, precompile links, chunk planning and continuation proving. |
| `binary-jolt-trace` | The adapter from source rows to cycle facts, and program preprocessing. |
| `binary-jolt-cuda` | The CUDA backend. It builds and links device code only with its `cuda` feature. |
| `binary-jolt-bench-prod` | The CPU benchmark harness. |
| `binary-jolt-recursion` | Continuation proving of advised executions, the recursion tree and its node guest, and the block-proving tools. |
| `binary-jolt-secp256k1` | secp256k1 ECDSA recovery and verification and P-256 ECDSA verification for RISC-V guests, in software or on Xbigint. |

## Layering rules

Four rules shape the dependency graph.

- **The verifier owns the protocol.** Geometry, relations, transcript order, wire formats and
  admission live in `binary-jolt-verifier`, which depends on no prover crate. The prover and the
  WHIR prover import these definitions instead of restating them, so the two sides cannot disagree
  about a shape or a formula.
- **Kernels know tables, not relations.** `binary-jolt-kernels` depends on the constraint tables
  and the transcript but not on the verifier. The prover's adapters translate each relation into
  the tables and points a kernel needs. Each kernel can therefore be tested against a dense oracle
  of its sum, independently of the protocol.
- **Tracing does not depend on proving.** The tracer and the adapter run without the prover, which
  depends on the tracer for chunk planning.
- **Accelerators are leaves.** `binary-jolt-cuda` depends on the prover and plugs into it through
  the prover's placement trait. Only the recursion crate depends on it, behind an optional
  feature, so the default build needs no CUDA toolkit.

## From guest ELF to verified proof

A single proof passes through the crates in this order.

1. **Decode.** `binary-jolt-isa` decodes the ELF under the instruction profile of the chosen
   configuration and rejects any encoding the profile does not admit.
2. **Trace.** `binary-jolt-tracer` runs the decoded program on the upstream emulator under Binary
   Jolt's memory and halting rules and emits one row per executed source instruction.
3. **Adapt.** `binary-jolt-trace` turns the rows into per-cycle facts, collects the precompile
   records, and pads the trace to a power of two. Under Zicclsm it records each access that crosses
   a doubleword boundary as one cycle with a straddle event. [Tracing and chunk
   planning](tracing.md) covers steps 1 to 3.
4. **Preprocess.** `ProverPreprocessing` and `VerifierPreprocessing` bind the program, the WHIR
   setup and the descriptor row that `Admission` admitted. The program is either public or
   represented by a `ProgramKey`.
5. **Build the witness.** `binary-jolt-prover` replays the facts into the packed witness: the
   committed table `Bits` and the replay columns that only the prover reads.
6. **Commit and prove.** The prover commits `Bits` with `binary-jolt-pcs`, proves the Keccak
   permutations with `binary-jolt-keccak-gkr` and the integer records with BitZ, runs the batched
   sum-checks on the cores of `binary-jolt-kernels`, and opens the committed claims with WHIR. It
   writes the proof as one byte stream. [Prover kernels and adapters](prover.md) describes this
   step and [CUDA backend](cuda.md) its GPU variant.
7. **Verify.** `binary-jolt-verifier` admits the proof header, checks the `Statement` against its
   preprocessing, and reads every proof byte as untrusted input in stage order.

A long execution is cut into chunks between steps 2 and 5, each chunk is proved as above, and
`binary-jolt-recursion` proves that the chunk proofs verify
([Continuations and recursion](../06-continuations.md)).

## Upstream crates

Binary Jolt takes the modular crates of [a16z/jolt](https://github.com/a16z/jolt) at the revision
that `Cargo.lock` pins, without vendoring or patching them, and plugs its own witness plane,
kernels and proof state into their extension traits. `jolt-field` and `jolt-poly` supply the
field \\(\mathbb{F}\_{2^{128}}\\) and multilinear polynomials. `jolt-sumcheck`, `jolt-transcript`,
`jolt-kernels`, `jolt-prover` and `jolt-verifier` supply the sum-check driver, the transcript
traits and the staged prover and verifier frameworks. `jolt-riscv`, `jolt-program`, `common` and
`tracer` supply the RISC-V instruction kinds, program images, the memory layout and the emulator
that the source tracer drives.

## Build targets

Release builds on x86-64 require AVX2 and PCLMULQDQ, which the field and hashing kernels use.
[Getting started](../guide/getting-started.md) gives the build commands, including the CUDA build.

## In the code

The public entry points are `prove` and `ProverPreprocessing` in the `prover` module of
`binary-jolt-prover`, and `verify` and `VerifierPreprocessing` in the `verifier` and
`preprocessing` modules of `binary-jolt-verifier`. Admission starts at `Admission` in the
verifier's `admission` module.
