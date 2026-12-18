# Tracing and chunk planning

This chapter describes how a guest ELF becomes the per-cycle facts the prover consumes, and how
the prover cuts a long execution into chunks.

The verifier trusts none of this code. The proof checks every fact the tracer produces, so a
tracer bug leads to a prover error or a rejected proof, never to a false statement. The tracer
follows the rules below so that the prover can prove every trace it produces against the
constraints that [Execution](../03-execution.md) defines.

## Decoding

The decoder reads the ELF under the instruction profile of the chosen configuration. An encoding
outside the profile is a decoding error, not a trap. By default the decoder also rejects any
undecodable word in an executable section. A second mode leaves such data words out of the
instruction table: loads may read them, stores must preserve them, and fetching one fails.

## The source tracer

The source tracer compiles the decoded program into a flat instruction table and runs it with its
own interpreter over the upstream RISC-V emulator's register state. It records one row per executed
source instruction, with the register and RAM values before and after it. Its rules differ from the
emulator's to match what the constraints prove:

- A fetch reads the decoded instruction table, not memory.
- Addresses are physical. There is no paging and no privilege mode.
- A store into the program text succeeds only if it leaves every doubleword unchanged. Stores to
  the input, advice and stack-canary regions fail.
- A misaligned access fails unless the caller enables misaligned accesses, as Zicclsm
  configurations do. An access that then crosses a doubleword boundary records both doublewords.
- A memory-call precompile, such as a Keccak or Xbigint call, checks every word it touches before
  it writes any of them.

The tracer stops before the first `jolt.success` or `ebreak` and does not record it. The panic bit
is 1 exactly when that instruction is `ebreak`. Any other fixed point, an instruction that leaves
the program counter unchanged, fails the run. `ecall` always fails, because guests have no host
I/O and no traps.

## Chunked delivery

The tracer can deliver rows to a sink in chunks, in strict order. With several threads, one
sequential pass records checkpoints and worker threads replay later chunks from them in parallel.
Errors match a serial run: the sink receives every chunk before the failing one and none after
it.

## The adapter

`binary-jolt-trace` turns source rows into cycle facts. It checks that each row's instruction
matches its program counter, collects the precompile records, and pads the trace to a power of two
with stall facts at the final program counter. Under Zicclsm it records each access that crosses a
doubleword boundary as one cycle with a straddle event. The adapter does not replay registers or
RAM. The witness replay checks those values ([Prover kernels and adapters](prover.md)). A streaming
form consumes the tracer's chunks without holding the whole fact vector.

## Segment tracing

Continuations need the machine state at each cut, and a long trace does not fit in memory. A fast
pass, the scout, runs the program in short segments and records, for each one:

- a checkpoint with the registers, the program counter and the position in the tape;
- a tape with the old value of every memory word the segment accesses, so that replaying the
  segment needs no RAM image;
- a census of the segment's rows, memory calls, precompile records, highest accessed address and
  change in the number of nonzero memory words.

Censuses add across segments, so the planner can price a run of segments, including the size of
its RAM snapshot, without replaying them. At a cut inside a segment, the scout replays that segment
from its tape up to the cut and publishes the cut state with an immutable RAM version. The version
shares unchanged pages with the live memory, so the scout keeps running while the prover builds
the chunk.

## Chunk planning

The chunk planner decides where each chunk ends. It accepts whole segments while their censuses
fit the chunk, and otherwise replays the boundary segment and adds facts one at a time. Each cut
obeys these rules ([Continuations and recursion](../06-continuations.md) states the protocol side):

- A chunk ends after a complete instruction. Every instruction takes one cycle, including an
  access that crosses a doubleword boundary.
- A nonterminal chunk shorter than its trace length ends in PAD rows, which the program must
  carry.
- The chunk's precompile families must have a placement in the committed table.
- The chunk takes the smallest RAM size that covers its accesses and snapshots, unless the caller
  pins a larger one.
- An operation that fits in no chunk fails the execution.

A caller can also cap each chunk's trace length, BitZ size, committed family rows, Keccak calls
and RAM size. Caps move cuts but never change proof content, because a chunk's proof depends only
on its facts, its role and its RAM size. Caps cannot raise the protocol's ceilings: at most
\\(2^{31}\\) cycles per chunk and at most \\(2^{20}\\) chunks per execution. Admission decides
which trace lengths a release proof may use ([Soundness](../07-soundness.md)).

## From chunks to proofs

The chunk prover proves and frees each witness as soon as the planner builds it. Each chunk after
the first needs a snapshot certificate that links it to its predecessor's RAM snapshot. The prover
computes that certificate on a worker thread while it seals the next chunk, and publishes chunks
in strict order. The block-proving pipeline in `binary-jolt-recursion` also runs the scout on its
own thread and keeps the witness assembler one chunk ahead of the prover, so tracing, witness
building and proving overlap.

## In the code

The tracer is `SourceTracerBackend` in `binary-jolt-tracer`, and the adapter is the `adapt`
function of `binary-jolt-trace`. The `continuation` module of `binary-jolt-prover` holds the chunk
planner `ChunkBuilder`, its scout front end `ScoutCutter` and the chunk prover `ChunkProver`.
