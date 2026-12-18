import BinaryJoltQed.Verifier.Commitment.Scheme
import BinaryJoltQed.Verifier.Stages.Configured

/-!
# Messages of the advice argument

An *advised execution* reads a region of RAM that the prover fills with untrusted data, its
*advice*, and commits to separately with WHIR. The verifier binds the advised execution to the
transcript after the statement and before the trace commitment: it absorbs the execution's
digest and the advice identity (the region and the WHIR commitment). A proof that starts the
execution (one without an incoming snapshot) then reduces the claims about the advice region to
one evaluation and opens the advice commitment there; a later chunk receives the advice through
its incoming snapshot instead.

Where the binding comes from depends on the advice form (`AdviceForm`). A standalone advised
proof carries the execution's header (the advice length, the WHIR commitment and the chunk cap),
and the verifier builds the execution using that header and the trace commitment's parameter
set. The statement fixes the region's position and capacity. The admitted registration row
bounds the length and the cap.
The verifier then recomputes the execution digest and rejects a proof whose supplied digest
differs. A chunk of an advised execution receives the checked execution from the verifier's
request, and the verifier only compares the proof's length, commitment, cap and digest with it.
In both cases the supplied digest, and for a chunk the whole header, are copies of values the
verifier holds once the comparison succeeds, so the decoded proof drops them and the encoder
writes them back from those values.
`crates/binary-jolt-verifier/src/advice/execution.rs::CheckedAdvisedExecution`

## Main definitions

* `Advice.StandaloneHeader`: the header of a standalone advised proof.
* `Advice.Reduction`: the reduction of the advice claims, sent after the memory read check.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier.Stages.Advice

open Transcript

/-- The header that a standalone advised proof carries before the trace commitment: the values
of the advised execution that the verifier does not hold. The verifier checks the length against
the statement's advice capacity, the commitment's parameters and sample count against the region,
and the length and cap against the admitted registration row, before binding the advice identity.
`crates/binary-jolt-verifier/src/advice/mod.rs::AdviceProof`,
`crates/binary-jolt-verifier/src/advice/mod.rs::AdviceIdentity::read_header`,
`crates/binary-jolt-verifier/src/advice/execution.rs::CheckedAdvisedExecution::new` -/
structure StandaloneHeader where
  /-- The length of the advice in bytes, which with the statement's memory layout fixes the
  advice region. The verifier accepts a length from one byte up to the layout's advice capacity.
  `crates/binary-jolt-verifier/src/advice/mod.rs::AdviceRegion` -/
  byteLength : UInt64
  /-- The WHIR commitment to the advice. Rust field `commitment` of
  `crates/binary-jolt-verifier/src/advice/mod.rs::AdviceIdentity`. -/
  commitment : WhirCommitmentPlaceholder
  /-- The most chunks that the advised execution may have, its chunk cap. Rust field `n_max` of
  `crates/binary-jolt-verifier/src/advice/mod.rs::AdviceProof`. -/
  chunkCap : UInt32

/-- The reduction of the claims about the advice region to one evaluation, sent by a proof that
starts the execution, after the memory read check: the supplied evaluation of the advice, the
Sum-check rounds, and the evaluations of the 256 columns of the advice table at the final point.
Rust variant `Genesis` of `crates/binary-jolt-verifier/src/advice/mod.rs::AdviceProofBody`,
field `reduction`, of type `crates/binary-jolt-verifier/src/advice/reduction.rs::AdviceReductionProof` -/
structure Reduction where
  /-- The supplied evaluation of the advice, absorbed before the rounds. Rust field
  `evaluation`. -/
  evaluation : F128
  /-- The Sum-check rounds, a placeholder whose number and degree Lean does not fix yet. Rust
  field `rounds`. -/
  rounds : UnshapedRounds
  /-- The evaluations of the 256 columns of the advice table at the final point, in column
  order. Rust field `columns`. -/
  columns : Vector F128 256

end BinaryJoltQed.Verifier.Stages.Advice
