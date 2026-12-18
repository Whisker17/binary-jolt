# Architecture

Binary Jolt proves that a RISC-V program, started at its entry point on stated inputs, halts as
the statement says with the stated outputs in memory. The machine is RV64I plus optional add-ons,
and every proof works over the binary field \\(\mathbb{F}\_{2^{128}}\\). This chapter follows one
proof through the system: how an execution becomes a committed table of bits, what the verifier
trusts, and which sum-check stages reduce the execution relation to one opening of that table. The
later protocol chapters assume its vocabulary.

## What a proof states

The verifier's preprocessing fixes the program. A statement fixes the memory layout, the public
inputs and outputs, and a panic flag that selects which halt ends the run. The proof header
declares the trace length \\(T = 2^t\\), the RAM size and the final PC. An accepted
proof establishes that some run of the program from the canonical initial state reaches, within
\\(T\\) cycles, the halt that the panic flag names, with the stated outputs in RAM.
[Execution](../03-execution.md) defines the machine and the relation, following the definition
"RV64 execution relation" of paper §3 ("Preliminaries").

The format admits traces of up to \\(2^{31}\\) cycles, and release admission certifies each
configuration up to a smaller maximum ([Soundness parameters](../07-soundness.md)). Longer runs
split into chunks, which can also be proved in parallel
([Continuations and recursion](../06-continuations.md)).

## The pipeline

Four steps turn a program run into a verified proof.

**Trace.** The tracer executes the guest ELF and records one row per instruction: its operands,
the RAM doubleword it touches and its successor PC. An adapter turns each row into the facts of one
cycle and pads the run to a power of two with stall cycles that repeat the final halt. The verifier
never sees the trace.

**Preprocess.** Preprocessing decodes the program into its bytecode table and memory image and
fixes the configuration. It also binds the commitment setup and the admitted descriptor, which
together fix every size and parameter that a proof may use. The prover and the verifier preprocess
the same program, and `VerifierPreprocessing` is the verifier's half.

**Commit and prove.** The prover packs each cycle into one row of the bit table `Bits` and commits
to the table with WHIR. It then runs the sum-check stages below on one Fiat–Shamir transcript and
ends with one WHIR opening. Precompile families add records to the same table and members to the
same batches. The Keccak family adds a GKR proof, and the M and Xbigint families add integer
arithmetic over a prime field. A CUDA backend can run the prover.

**Verify.** `verify` checks the statement against the preprocessing, replays the transcript and
reads the proof as a stream, one message at the point where the transcript absorbs it. It never
builds a decoded proof object. Messages carry no labels, so a message's position tells the verifier
what it is.

## The trust boundary

The verifier trusts its preprocessing and nothing else. Every proof byte is untrusted input, and
the verifier rejects malformed input with typed errors in release builds. Three objects fix what it
accepts.

**The admitted descriptor.** A registration descriptor lists the configuration, the hash suite, the
program mode, the WHIR parameter set and bounds on every size and record count. `Admission` admits a
descriptor under a `DescriptorPolicy`, and nothing else admits one. The release policy requires the
release trace parameter set (rate 1/2, shrink 2) and accepts a descriptor only when every
declaration it allows lies inside a soundness certificate that an offline planner generated. A
multi-chunk run with advice also needs a certified continuation profile. The check is a subset test
on the descriptor's own fields, so the verifier never searches schedules or recomputes soundness
levels, and an unsupported descriptor fails before the verifier reads any statement.

**The program.** A public program gives the verifier the decoded bytecode and image, from which it
evaluates every bytecode function and the initial RAM itself. A committed program gives it only a
`ProgramKey`: the program digest, the program's metadata and a WHIR commitment to a static table
whose two faces are the encoded bytecode and the image. The prover then sends the static values
that the protocol needs, and the main opening proves them against the key. Both modes bind the
program into the transcript through one digest. Decoding a key does not make it trusted: its root
must come from trusted preprocessing or be derived again from the program.

**The statement.** A `Statement` carries the inputs, outputs, memory layout, panic flag and any
continuation boundary. The verifier checks it against the preprocessing and the proof header before
it reads any proof message, and every later stage reads sizes and public values from the checked
copy.

A verifier build reads exactly one proof format. The format number enters the object prefix, the
descriptor, the key digest and every session identifier, so a proof or key of another format fails
at its first bytes. A format change therefore invalidates every proof and key of the previous
format. In return the verifier has one decoding path per object, and a review of a release covers
one format.

## The committed table

The trace is one table `Bits` with 256 columns and one row per cycle. A row stores only what the
verifier cannot recompute from public data: the 64-bit increment `Inc` of the word that the cycle
writes, a few branch and position bits, and the one-hot chunks of the bytecode index and the RAM
index. Register values, RAM values, operands and every bytecode field are virtual. The protocol
proves claims about them by read checking against `Bits`, the bytecode and the initial RAM.
Precompile records fill the spare columns of the same table and, when those run out, extra sheets
of 256 columns.

The binary field makes bits cheap. A row of 256 bits packs into two field elements, so the
commitment encodes 128 committed bits per field element. Every challenge already lies in a field of
128 bits, so the protocol needs no extension field.

## The stages

The verifier runs four stages of batched sum-checks and then one opening. Each batch is one
sum-check whose members share its rounds. Every claim that a batch outputs is consumed by a later
batch or closed by the opening.

| Stage | Batch | Paper sum-check | What it proves |
| --- | --- | --- | --- |
| Constraints | `spartan.outer` | constraint | Each cycle satisfies its 64 constraint rows: the adder, AND or compare rail and three zero residual words |
| Routing | `router.slots`, `router.cycles` | slot-routing, cycle-routing | Every value that the rows read is the stated combination of operand words, row fields and committed bits |
| Memory | `memory.read` | read-checking | Register and RAM reads return the current contents, and the final RAM holds the stated outputs |
| | `memory.image` | (committed programs) | The image part of the initial RAM, reduced to the static table |
| | `memory.value` | value-evaluation | Each state is the initial state plus the increments of earlier writes |
| | `memory.bytecode` | bytecode | Every fetched field belongs to the row at the committed bytecode index; the entry, successor and halt checks |
| Reduction | `reduce.cycles` | reduction | Address claims become products of chunks, the chunks are one-hot, and all committed claims reduce to the row \\(C = \mathsf{Bits}(\cdot, r_6)\\) |
| Opening | | | \\(C\\) merges into one evaluation of `Bits`, which one WHIR opening proves, jointly with the static table for a committed program |

[PIOP relations and constraint system](piop.md) gives each relation, and
[Layout and stage order](../05-layout.md) lists every step of the verifier, including the family,
advice and continuation steps between these batches.

## Chapter map

| Topic | Chapter |
| --- | --- |
| The Fiat–Shamir sponge, sessions, statement binding and proof of work | [Transcript](../01-transcript.md) |
| WHIR over \\(\mathbb{F}\_{2^{128}}\\), parameter sets and committed programs | [Commitment](../02-commitment.md) |
| The machine, configurations, bytecode, memory layout and advice | [Execution](../03-execution.md) |
| The polynomial relations of every batch | [PIOP relations and constraint system](piop.md) |
| Precompile families | [Precompile families](../04-families.md) |
| Integer arithmetic for M and Xbigint | [BitZ integer arithmetic](bitz.md) |
| The committed layout and the stage order | [Layout and stage order](../05-layout.md) |
| Chunked proofs, snapshots and recursion | [Continuations and recursion](../06-continuations.md) |
| Proof, key and descriptor formats | [Formats and epochs](../08-formats.md) |
| Error terms and grinding | [Soundness parameters](../07-soundness.md) |

## In the code

`binary-jolt-tracer` and `binary-jolt-trace` produce the execution through
`binary_jolt_trace::trace_adapt`. `binary-jolt-prover` holds the prover and its entry point
`binary_jolt_prover::prover::prove`. `binary-jolt-verifier` holds
`binary_jolt_verifier::preprocessing::VerifierPreprocessing`,
`binary_jolt_verifier::statement::Statement` and `binary_jolt_verifier::verifier::verify`.
`binary-jolt-pcs` implements the WHIR prover and `binary-jolt-kernels` the sum-check kernels.
[Crate map and data flow](../implementation/crates.md) covers the remaining crates.
