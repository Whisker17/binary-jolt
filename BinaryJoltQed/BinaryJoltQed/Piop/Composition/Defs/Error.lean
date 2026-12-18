import BinaryJoltQed.Piop.Composition.Defs.Protocol

/-!
# Soundness error at a challenge node

The ledger lists error bounds in verifier order from prime projection through the column opening.
A deterministic challenge has zero error and needs no ledger entry.

## Main definitions

* `phaseAt` distinguishes a ledger position from a deterministic challenge.
* `binaryJoltNodeError` gives the error bound at one challenge node.
* `remainingError` gives the same bound after the initial commitment.

## Main results

`BinaryJoltPathErrorLe` bounds the sum of the errors on any path.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Ledger
open scoped ENNReal

variable (shape : Spec.Shape) (mask : shape.configuration.mask = 3)

open Classical in
-- CHECK: crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows
/-- Each mask-3 challenge has a ledger position or at most one possible value.
The left case gives the position. The right case certifies that the verifier has no choice of
value.
An empty membership point needs no entry.
The pointer certificate and column reads use one vector and share one entry.
`phaseAt_id` identifies the batch, layer and draw at each position.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows` -/
def phaseAt (node : ChallengeNode oracleRoles (binaryJoltSpec shape mask)) :
    ℕ ⊕
      PLift (Subsingleton ((challengeSpec oracleRoles (binaryJoltSpec shape mask)).Range node)) :=
  if unique : Subsingleton ((challengeSpec oracleRoles (binaryJoltSpec shape mask)).Range node)
  then .inr ⟨unique⟩
  else .inl (phasePosition (binaryJoltUniform shape mask).uniform node)

-- CHECK: crates/binary-jolt-verifier/src/grinding/phase.rs::loss
/-- The error bound at a mask-3 challenge node is the corresponding ledger error.
A deterministic challenge has zero error.
The prime projection includes the composite-prime term of `Ledger.Price.error` even though the
ideal sampler always returns a prime.
An absent entry gives infinity (`⊤`). An invalid position therefore cannot reduce the error
bound.
`phaseAt_lt` excludes that case under the phase correspondence.
`crates/binary-jolt-verifier/src/grinding/phase.rs::loss` -/
def binaryJoltNodeError (node : ChallengeNode oracleRoles (binaryJoltSpec shape mask)) : ℝ≥0∞ :=
  match phaseAt shape mask node with
  | .inl position =>
    match (ledger shape (ScheduleInputs.ofShape shape))[position]? with
    | some price => price.error
    | none => ⊤
  | .inr _ => 0

/-- Each challenge after the initial commitment has the same error bound as in the full protocol.
The witness message adds no challenge. The verifier can therefore use the same ledger
positions.
`crates/binary-jolt-verifier/src/grinding/phase.rs::loss` -/
def remainingError (node : ChallengeNode oracleRoles (remainingSpec shape mask)) : ℝ≥0∞ :=
  binaryJoltNodeError shape mask ⟨.inr ⟨⟨⟩, node.val⟩, node.property⟩

end BinaryJoltQed.Piop.Composition
