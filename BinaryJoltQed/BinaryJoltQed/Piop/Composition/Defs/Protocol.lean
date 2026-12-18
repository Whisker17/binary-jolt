import BinaryJoltQed.Piop.Composition.Proofs.Schedule
import BinaryJoltQed.Piop.Ledger.Defs

/-!
# The PIOP with ideal commitment oracles

The prover commits all sheets before the verifier draws a challenge.
Every batch can query the same trace bits and records.

## Main definitions

* `binaryJoltSpec` specifies messages and challenges for a shape with mask 3.
* `binaryJolt` combines the initial commitment with the verifier's sequence of batches.
* `binaryJoltReduction` pairs the honest prover with the oracle verifier.
* `binaryJoltDraw` specifies a uniform distribution at each challenge node.
* `binaryJoltVerifierAt` restricts the verifier to one admitted instance.
* `phasePosition` counts earlier challenges that have more than one possible value.

## Main results

`Statements.lean` specifies completeness and knowledge soundness for the oracle reduction.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction PFunctor FreeM

variable (shape : Spec.Shape) (mask : shape.configuration.mask = 3)

/-- This is the schedule of messages and challenges after the initial commitment.
All instances of the same shape use this schedule.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def remainingSpec : OracleProtocolSpec := (headerMoves shape mask).spec

/-- Each challenge after the commitment has a uniform sampler for its set of values. -/
instance remainingUniform : Choreo.HasUniformChallenges (remainingSpec shape mask) :=
  ⟨(headerMoves shape mask).uniform⟩

/-- The first message for mask 3 gives the verifier oracle access to the committed sheets.
The remaining messages follow the schedule for the shape.
`crates/binary-jolt-verifier/src/verifier/commitments.rs::commitment_geometry` -/
def binaryJoltSpec : OracleProtocolSpec :=
  OracleProtocolSpec.oracle (Witness shape) (witnessInterface shape) (remainingSpec shape mask)

/-- The first message adds no challenge. The same uniform samplers cover the full protocol. -/
instance binaryJoltUniform : Choreo.HasUniformChallenges (binaryJoltSpec shape mask) :=
  ⟨.oracle _ _ (remainingUniform shape mask).uniform⟩

/-- These batches check the original commitment after the first message.
The verifier starts with no input oracles. The right component of the pair gives access to the
sheets.
Only the branch with M records can add an auxiliary commitment.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def remaining :
    Choreo.OracleScript (Spec.Instance shape) (.sum .empty (original shape)) Unit .empty
      (remainingSpec shape mask) :=
  fun inst => ((afterCommit inst mask).run (remainingSpec shape mask)
    (afterCommit_follows inst mask)).mapBundle
      (OracleMap.snd .empty (original shape))

/-- This script specifies the interactive protocol for RV64IM_Zicclsm (mask 3).
The prover commits the entire witness before any prime draw.
When the protocol samples a prime, it draws uniformly from the primes in the selected
interval.
The verifier checks the batches in this order.
* It checks the selected integer protocol and the Spartan outer sum-check.
* It checks registration, the routers and record preparation.
* It checks memory, cycle reduction and the final openings.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def binaryJolt : Choreo.OracleScript (Spec.Instance shape) .empty Unit .empty
    (binaryJoltSpec shape mask) (Witness shape) Unit :=
  fun inst => (Choreo.attachWitness (In := .empty) (witnessInterface shape) inst).bind
    (remaining shape mask)

/-- The oracle reduction pairs the honest prover with the oracle verifier of the mask-3 script.
Its verifier is `Choreo.oracleVerifier (binaryJolt shape mask)` by definition.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def binaryJoltReduction :
    OracleReduction (binaryJoltSpec shape mask) (Spec.Instance shape) .empty (Witness shape)
      Unit .empty Unit :=
  Choreo.oracleReduction (binaryJolt shape mask)

/-- The verifier samples each challenge uniformly from the values at its node.
The ideal prime sampler draws only primes from the selected interval.
A challenge with one possible value always returns that value. -/
def binaryJoltDraw : QueryImpl (challengeSpec oracleRoles (binaryJoltSpec shape mask)) ProbComp :=
  ⟨Choreo.uniformDraw (binaryJoltSpec shape mask)⟩

/-- This verifier checks one admitted instance with mask 3.
Only the public input is fixed. The verifier reads the same transcript and makes the same
oracle queries as the general verifier.
`crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header` -/
def binaryJoltVerifierAt (inst : Spec.Instance shape) :
    OracleVerifier (binaryJoltSpec shape mask) Unit Unit .empty .empty where
  verify _ := (binaryJoltReduction shape mask).verifier.verify inst
  outputMap _ := (binaryJoltReduction shape mask).verifier.outputMap inst

open Classical in
/-- The ledger position is the number of earlier challenges with more than one possible value.
Follow the verifier's path to the given node. Count each such vector challenge once,
regardless of length.
Prover messages and deterministic challenges do not increase the count.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows` -/
def phasePosition : {spec : OracleProtocolSpec} → Choreo.UniformChallenges spec →
    ChallengeNode oracleRoles spec → ℕ
  | _, .done, node => node.val.elim
  | _, .message _ _, ⟨.inl _, impossible⟩ => nomatch impossible
  | _, .message _ next, ⟨.inr ⟨value, node⟩, challenge⟩ =>
    phasePosition (next value) ⟨node, challenge⟩
  | _, .oracle _ _ _, ⟨.inl _, impossible⟩ => nomatch impossible
  | _, .oracle _ _ next, ⟨.inr ⟨⟨⟩, node⟩, challenge⟩ =>
    phasePosition next ⟨node, challenge⟩
  | _, @Choreo.UniformChallenges.challenge _ _ _ _, ⟨.inl _, _⟩ => 0
  | _, @Choreo.UniformChallenges.challenge carrier _ _ next, ⟨.inr ⟨⟨⟩, node⟩, challenge⟩ =>
    (if Subsingleton carrier then 0 else 1) + phasePosition next ⟨node, challenge⟩

end BinaryJoltQed.Piop.Composition
