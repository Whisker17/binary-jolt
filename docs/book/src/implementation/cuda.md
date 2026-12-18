# CUDA backend

`binary-jolt-cuda` runs the prover on one NVIDIA GPU. It plugs into the prover's placement trait
([Prover kernels and adapters](prover.md)) and replaces the CPU steps that it runs on the device.
Four rules shape its design:

- **Same bytes.** A proof made on the device is byte for byte the proof the CPU prover makes from
  the same inputs, in both hash suites.
- **Plan first.** Before it opens the device, the backend plans the whole proof: which steps run
  on the device, which tables each step needs, and where each table lives in device memory. The
  placement never changes while a proof runs.
- **Refuse early.** The backend checks the configuration, program and statement against the plan
  before any device work, and a refusal names the missing capability.
- **Planned memory.** The backend packs working tables into one arena. A streaming continuation
  also budgets for the advice and snapshots that live across chunk boundaries.

## What runs on the device

In a full device proof, every step after tracing runs on the device:

- uploading the committed trace rows and decoding them into the trace words of every cycle;
- the WHIR commitment of the trace and its opening, including the opening's grinding;
- the eight core sum-check batches and the final reduction to the columns of `Bits`;
- for a program with untrusted advice, the commitment, reduction and opening of the advice, and
  for a continuation, the snapshots that link its chunks;
- for M and Xbigint, the BitZ proof: the prime draw, the sum-checks over \\(\mathbb F_q\\), the
  product circuit, and the commitment, reduction and opening of the auxiliary table, together
  with all of BitZ's grinding;
- for Xkeccak, the Keccak GKR, including the rounds it shares with the BitZ product circuit.

The CPU keeps the work that is sequential or that defines what the device must prove:

- It runs the guest and builds the witness, so both backends prove a witness that the same code
  built and checked ([Tracing and chunk planning](tracing.md)).
- It chooses the chunk cuts of a continuation with the same planner as the CPU prover, so a
  continuation has the same chunks on both backends.
- It derives the device plan from the verifier's view of the statement.
- It compiles each sum-check batch into a transcript schedule and checks the device's results
  before they enter the proof.

### Batches without round trips

A sum-check batch alternates between the prover and the transcript: each round polynomial enters
the transcript, and the transcript returns the next challenge. A round trip to the host for every
round would leave the GPU idle for most of a batch. Instead, the host compiles each batch into a
schedule of transcript operations (absorb this round polynomial, squeeze this challenge, grind
this nonce), and the device runs the whole batch, including the Keccak sponge of the transcript.
The device returns a receipt with the round polynomials, the grinding nonces and its final sponge
state.

The host replays the receipt before the batch enters the proof. It checks each round polynomial
against the running claim, rebuilds the transcript and compares the sponge state with the
device's, and checks the final claim against the batch's relation, as the CPU stage driver does.
A bug in a batch kernel therefore surfaces as a prover error, not as a proof that the verifier
later rejects.

## Full and partial plans

A *full plan* places every step of a proof on the device. If a step would still run on the CPU,
the proof fails and names the step, so a proof from a full plan ran entirely on the device. The
backend makes full plans for a single proof, for a continuation, and for a Node proof of
recursion.

A *partial plan* places only part of a proof on the device. A continuation can, for example,
place only its commitment work there: the trace commitments and openings, the advice and the
snapshots. The steps that a partial plan leaves out run on the CPU. The plan fixes this split
before the proof starts, so a step never moves between the CPU and the device during a proof,
and the backend never retries a failed device step on the CPU.

The goal is a full plan for every configuration. A configuration gets full plans once the device
has kernels for all of its steps. The book does not list the current coverage: one capability check
per kind of plan decides which configurations, record families and statements a plan admits, and
its refusal names what is missing.

## Staying byte-identical

Byte identity is a correctness requirement, not a tolerance. The device follows the CPU's
transcript order and binding rules, and its grinding returns the least valid nonce, as the CPU's
does.

The trace words show how the backend keeps the bytes equal when the device recomputes data that
the CPU already has. The prover needs the replay words of every cycle: the register values, the
RAM doubleword read, the next program counter and the increment. Instead of uploading them, the
device replays the trace in segments, starting from the committed rows it already holds. The host
derives the replay's inputs from its own trace words: a starting state for each segment, a tape
of RAM reads, and a patch for every word that the device's replay would get wrong. The device's
words therefore equal the CPU's by construction.

Tests check the result at three levels. Conformance tests compare field arithmetic, equality
tables, round binding, transcript bytes and grinding nonces with the CPU. Stage tests compare
each device batch and commitment with its CPU counterpart. End-to-end tests prove the same
statement on both backends in both hash suites, compare the proofs, and check that no step of a
full plan ran on the CPU. The block-proving examples also have a parity mode that proves each
chunk on the CPU too and compares bytes, and a stage audit reports where and how long each stage
of a proof ran.

## Refusals and faults

Before any device work, the backend checks the statement against the plan: the configuration,
the program and its registration, the record families and the rounds they share, the chunk
geometry, and whether the tables fit in device memory. A refusal names the missing capability.

A device fault is final. The first CUDA error poisons the proof context, every later call fails,
and the prover reports a device error. The only retry happens at allocation: if the device cannot
allocate the arena, the backend plans once more with a smaller arena that regenerates the WHIR
codeword during the opening instead of keeping it.

## Device memory

The backend turns the proof's shape, which lists the steps to run and the sizes of their tables,
into an arena plan. It tracks when each table is live. Tables whose live ranges
do not overlap share addresses. The device allocates the arena in one call. The plan targets a
32 GB GPU such as the RTX 5090, less a margin for the CUDA context, and leaves room for the
working memory that some kernels allocate outside the arena. The backend refuses a plan that does
not fit before it opens the device. When memory is short, the plan regenerates the WHIR codeword
for the opening instead of keeping it from the commitment. Uploads run on a separate copy stream,
so they overlap with kernels.

## Continuations and recursion

The backend uses the CPU planner's chunk cuts. It can plan the whole continuation in one arena
or stream the chunks, keeping advice and RAM snapshots separate from the working arena. In the
streaming case, each chunk gets a fresh session. Its plan includes the Keccak GKR workspace
when needed and reserves space for the full rotation of snapshots alongside the arena.

The stream can reuse the working allocation within a request only after the chunk seals
successfully, the session reports no device fault and both compute and copy streams finish.
If the next plan needs more space, the backend frees the old arena before allocating the new
one. A failed cut discards the working backend.

The recursion prover accepts a GPU prover for its Node proofs. That prover plans one arena for
the Node proof's shape and keeps it across Node proofs, planning again only when the shape
changes ([Recursion and signature aggregation](../future/recursion.md)).

## Using the backend

The crate builds without CUDA by default and exposes the same types, so callers can name the
backend in every build. Without the `cuda` feature, opening a device reports that no device
exists. The `cuda` feature requires Linux and CUDA 13.3 or newer, the first release with the
carry-less multiply-add instruction the field kernels use. The backend refuses a GPU for which
the build has no kernel image. [Getting started](../guide/getting-started.md) lists the supported
GPUs and gives the build commands.

A device proof takes three steps: plan the proof, or all chunks of a continuation; open the
device, which allocates the arena for that plan; then open a session for each proof and pass it
to the prover in place of the CPU backend. A device runs one proof at a time, a session refuses a
proof other than the one its plan describes, and a proof uses one GPU.

## In the code

Start from `CudaBackend`, `CudaSession`, `Shape` and `CapabilityMiss` at the root of
`binary-jolt-cuda`, and from its `continuation_plan` module for continuations. The capability
checks live in its `capability` module. `GpuNodeProver` in `binary-jolt-recursion` proves Node
proofs on the device.
