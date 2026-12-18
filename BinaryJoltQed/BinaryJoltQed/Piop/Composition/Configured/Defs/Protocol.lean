import BinaryJoltQed.Piop.Composition.Configured.Proofs.Schedule

/-!
# The protocol for every configuration in scope

The configured protocol commits the same sheets and runs the same batches as
`Composition.binaryJolt`. It accepts any shape whose configuration is RV64I, RV64IM,
RV64I_Zicclsm or RV64IM_Zicclsm.

## Main definitions

* `binaryJoltSpec` specifies messages and challenges for a shape in scope.
* `binaryJolt` combines the initial commitment with the configured batches.
* `binaryJoltReduction` pairs the honest prover with the oracle verifier.
* `binaryJoltDraw` specifies a uniform distribution at each challenge node.
* `binaryJoltNodeError` prices each challenge node by the shared ledger.
* `binaryJoltVerifierAt` restricts the verifier to one admitted instance.

## Main results

`Proofs/Agreement.lean` shows that each definition equals the mask-3 one under mask 3.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction PFunctor FreeM Ledger
open scoped ENNReal

variable (shape : Spec.Shape) (scope : shape.configuration.InScope = true)

/-- The schedule of messages and challenges after the initial commitment.
All instances of the same shape use this schedule.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def remainingSpec : OracleProtocolSpec := (headerMoves shape scope).spec

/-- Each challenge after the commitment has a uniform sampler for its set of values. -/
instance remainingUniform : Choreo.HasUniformChallenges (remainingSpec shape scope) :=
  ⟨(headerMoves shape scope).uniform⟩

/-- The first message gives the verifier oracle access to the committed sheets.
The remaining messages follow the schedule for the shape.
`crates/binary-jolt-verifier/src/verifier/commitments.rs::commitment_geometry` -/
def binaryJoltSpec : OracleProtocolSpec :=
  OracleProtocolSpec.oracle (Witness shape) (witnessInterface shape) (remainingSpec shape scope)

/-- The first message adds no challenge. The same uniform samplers cover the full protocol. -/
instance binaryJoltUniform : Choreo.HasUniformChallenges (binaryJoltSpec shape scope) :=
  ⟨.oracle _ _ (remainingUniform shape scope).uniform⟩

/-- These batches check the original commitment after the first message.
Only the M branch with a multilevel plan adds an auxiliary commitment.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def remaining :
    Choreo.OracleScript (Spec.Instance shape) (.sum .empty (original shape)) Unit .empty
      (remainingSpec shape scope) :=
  fun inst => ((afterCommit inst scope).run (remainingSpec shape scope)
    (afterCommit_follows inst scope)).mapBundle
      (OracleMap.snd .empty (original shape))

/-- This script specifies the interactive protocol for a configuration in scope.
The prover commits the entire witness before any prime draw.
The verifier checks the batches in the order of `Composition.binaryJolt`.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def binaryJolt : Choreo.OracleScript (Spec.Instance shape) .empty Unit .empty
    (binaryJoltSpec shape scope) (Witness shape) Unit :=
  fun inst => (Choreo.attachWitness (In := .empty) (witnessInterface shape) inst).bind
    (remaining shape scope)

/-- The oracle reduction pairs the honest prover with the oracle verifier of the script.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def binaryJoltReduction :
    OracleReduction (binaryJoltSpec shape scope) (Spec.Instance shape) .empty (Witness shape)
      Unit .empty Unit :=
  Choreo.oracleReduction (binaryJolt shape scope)

/-- The verifier samples each challenge uniformly from the values at its node. -/
def binaryJoltDraw :
    QueryImpl (challengeSpec oracleRoles (binaryJoltSpec shape scope)) ProbComp :=
  ⟨Choreo.uniformDraw (binaryJoltSpec shape scope)⟩

/-- This verifier checks one admitted instance. Only the public input is fixed.
`crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header` -/
def binaryJoltVerifierAt (inst : Spec.Instance shape) :
    OracleVerifier (binaryJoltSpec shape scope) Unit Unit .empty .empty where
  verify _ := (binaryJoltReduction shape scope).verifier.verify inst
  outputMap _ := (binaryJoltReduction shape scope).verifier.outputMap inst

open Classical in
-- CHECK: crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows
/-- Each challenge has a ledger position or at most one possible value.
The position counts earlier challenges with more than one value, as in `Composition.phaseAt`.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows` -/
def phaseAt (node : ChallengeNode oracleRoles (binaryJoltSpec shape scope)) :
    ℕ ⊕
      PLift (Subsingleton ((challengeSpec oracleRoles (binaryJoltSpec shape scope)).Range node)) :=
  if unique : Subsingleton ((challengeSpec oracleRoles (binaryJoltSpec shape scope)).Range node)
  then .inr ⟨unique⟩
  else .inl (phasePosition (binaryJoltUniform shape scope).uniform node)

-- CHECK: crates/binary-jolt-verifier/src/grinding/phase.rs::loss
/-- The error bound at a challenge node is the corresponding ledger error.
The ledger is `ScheduleInputs.ofShape`, which reads the configuration from the shape.
A deterministic challenge has zero error, and an absent entry gives infinity.
`crates/binary-jolt-verifier/src/grinding/phase.rs::loss` -/
def binaryJoltNodeError (node : ChallengeNode oracleRoles (binaryJoltSpec shape scope)) :
    ℝ≥0∞ :=
  match phaseAt shape scope node with
  | .inl position =>
    match (ledger shape (ScheduleInputs.ofShape shape))[position]? with
    | some price => price.error
    | none => ⊤
  | .inr _ => 0

/-- Each challenge after the initial commitment has the same error bound as in the full
protocol. The witness message adds no challenge. -/
def remainingError (node : ChallengeNode oracleRoles (remainingSpec shape scope)) : ℝ≥0∞ :=
  binaryJoltNodeError shape scope ⟨.inr ⟨⟨⟩, node.val⟩, node.property⟩

end BinaryJoltQed.Piop.Composition.Configured
