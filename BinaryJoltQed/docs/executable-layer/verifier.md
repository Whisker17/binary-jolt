# Decoder and transcript order

The executable [RV64I verifier](../executable-layer.md) checks a single execution.
Its public program determines the bytecode rows. After reading the header and
commitment, [`Decode.body`](../../BinaryJoltQed/Verifier/Chain/Defs/Body.lean)
reads the rest of the proof before [`Chain.run`](../../BinaryJoltQed/Verifier/Chain/Defs/Run.lean)
runs the stages. Rust reads from the stream as it verifies. Compare
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` and
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::from_upstream`.
The order of reads on a successful execution does not establish the same first
error on malformed input.

| Order after the commitment | Purpose |
| --- | --- |
| `F2` | Read the nonce for the initial constraint point if the difficulty is positive. |
| [`spartan.outer`](../../BinaryJoltQed/Verifier/Stages/SpartanOuter.lean) | Reduce the lane equations to three factor evaluations. |
| [`router.slots`](../../BinaryJoltQed/Verifier/Stages/Router/Slots.lean) | Reduce those evaluations to five weighted sums. |
| [`router.cycles`](../../BinaryJoltQed/Verifier/Stages/Router/Cycles.lean) | Reduce the sums to claims at the cycle point. |
| `Output` | Read the nonce for the output point if required, before the memory read rounds. |
| [`memory.read`](../../BinaryJoltQed/Verifier/Stages/Memory/Read.lean) | Check register reads, RAM reads, protection and public input and output. |
| [`memory.value`](../../BinaryJoltQed/Verifier/Stages/Memory/Value.lean) | Express register and RAM values in terms of earlier writes. |
| [`memory.bytecode`](../../BinaryJoltQed/Verifier/Stages/Memory/Bytecode.lean) | Check the selected halt and reduce the fetched fields to an address claim. |
| [`reduce.cycles`](stages/reduce-cycles.md) | Reduce the remaining claims to column values at one cycle point. |
| [Opening](../../BinaryJoltQed/Verifier/Commitment/Transparent.lean) | Read the table. The verifier checks its digest and the folded partial evaluations. |

A round nonce follows the coefficients of its own round. A nonce is a number
that the prover supplies to satisfy the work check. A site with zero difficulty
requires no nonce.

## Transcript inputs and outputs

The single public execution without advice has no protocol tag in its statement
payload. For a continuation, Rust appends the continuation payload after the
final PC. That payload starts with `ProtocolTag::Continuation` before the role
and index. Inspect `crates/binary-jolt-verifier/src/transcript.rs::statement_instance`
and `crates/binary-jolt-verifier/src/transcript.rs::continuation_payload`.

For a public program the verifier computes all 256 static bytecode columns
locally. It absorbs only the address claim as the native output of
`memory.bytecode`. Compare `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::transcript_outputs`
and `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::finish_stream`.
See the [comparison with committed programs](epoch5-port.md).
[Hosted checks](mask3-events.md#public-bytecode-and-hosted-records) can add their own outputs.

## Errors

A rejected proof of work during a `router.slots` round produces
`SumcheckError::ProofOfWorkRejected` internally.
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_window`
turns its text into the reason for `VerifierError::StageClaimSumcheckFailed`.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`
wraps the verifier error in the `router.slots` batch.
The caller sees `Batch → Verifier → StageClaimSumcheckFailed`.
In Lean, inspect `Chain.check` for batch and opening errors. The public
`verify` maps those errors to `.decode .proofShape`. For instance, in
[`verifyPrepared`](../../BinaryJoltQed/Verifier/Stages/Memory/Bytecode.lean)
a failed bytecode equation gives `outputMismatch 6` inside the stage.

## Theorems

### Stages

Each stage’s `run_sound` relates an accepting replay to the initial and final
claims of its sum-check under the stated agreement conditions. Check the
[common stage definitions](../../BinaryJoltQed/Verifier/Stages/Batch.lean)
and the theorem for the batch of interest. An accepted sum-check can still
contain a false evaluation.

### The theorem

Each stage supplies a conditional statement about its replay. For example,
[`run_sound`](stages/reduce-cycles.md) for the last batch requires the input
claims and evaluation context to agree with the replay.

[`Chain.verify_sound`](../../BinaryJoltQed/Verifier/Chain.lean) combines the
seven replays with the commitment check (`commit`) and the opening check (`open`).
The [commitment interface](../../BinaryJoltQed/Verifier/Commitment/Interface.lean)
calls the programs `verifyCommit` and `verifyOpening`. The theorem starts with
Lean acceptance. It makes no claim about acceptance by Rust.
