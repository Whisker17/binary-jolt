import BinaryJoltQed.Piop.Composition.Configured.Defs.Protocol
import BinaryJoltQed.Piop.Composition.Statements

/-!
# Completeness and knowledge soundness for every configuration in scope

These are the guarantees of `Composition/Statements.lean` for the configured protocol.
A shape is in scope when its configuration is RV64I, RV64IM, RV64I_Zicclsm or RV64IM_Zicclsm.
The relations are unchanged. `HonestProverInput` specifies completeness, and
`Spec.HaltingSailRun` specifies soundness.

## Main definitions

* `BinaryJoltComplete` requires zero completeness error for every challenge oracle.
* `BinaryJoltRbrKnowledgeSoundAt` specifies knowledge soundness at one shape.
* `BinaryJoltRbrKnowledgeSound` covers every shape in scope.
* `BinaryJoltPathErrorLe` bounds the sum of the errors along each path.

## Main results

`Proofs/Agreement.lean` derives the mask-3 statements from these.
`Proofs/Composition.lean` derives these from the family obligations of `Defs/Families.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction PFunctor.FreeM Spec Ledger

-- CHECK: crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::trace_exponent
/-- For every configuration in scope, the honest prover succeeds with probability one.
This holds for every stateful challenge oracle and every honest input.
The final zero is the completeness error.
`crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::trace_exponent` -/
def BinaryJoltComplete : Prop :=
  ∀ (shape : Shape) (scope : shape.configuration.InScope = true)
      (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (binaryJoltSpec shape scope))),
    (binaryJoltReduction shape scope).completeness oracle
      {input | Nonempty (HonestProverInput input.1.1 input.2)} Set.univ 0

-- CHECK: crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent
/-- For one shape in scope, the verifier must satisfy round-by-round knowledge soundness.
The extractor must recover a step count for a Sail run within the header bounds and at the
declared final PC.
ArkLib's variant of [BCFW25] Definition 4.2 uses one-way endpoint conditions and no proximity
parameter. It bounds the error at each uniform challenge node and gives no extraction-time bound.
The output relation accepts every output.
`crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent` -/
def BinaryJoltRbrKnowledgeSoundAt (shape : Shape) (scope : shape.configuration.InScope = true) :
    Prop :=
  (binaryJoltReduction shape scope).verifier.rbrKnowledgeSoundness
    (fun input => HaltingSailRun input.1) (fun _ _ _ (_ : Unit) => True)
    (binaryJoltNodeError shape scope)

-- CHECK: crates/binary-jolt-verifier/src/verifier.rs::verify_body
/-- Round-by-round knowledge soundness must hold for every shape in scope.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def BinaryJoltRbrKnowledgeSound : Prop :=
  ∀ (shape : Shape) (scope : shape.configuration.InScope = true),
    BinaryJoltRbrKnowledgeSoundAt shape scope

-- CHECK: crates/binary-jolt-verifier/src/grinding/phase.rs::loss
/-- For every shape in scope, the sum of challenge errors along any path is at most the total
error in the ledger. The ledger reads the configuration from the shape.
`crates/binary-jolt-verifier/src/grinding/phase.rs::loss` -/
def BinaryJoltPathErrorLe : Prop :=
  ∀ (shape : Shape) (scope : shape.configuration.InScope = true)
      (path : Path (binaryJoltSpec shape scope)),
    ∑ node ∈ challengeNodesOn oracleRoles (binaryJoltSpec shape scope) path,
      binaryJoltNodeError shape scope node ≤ binaryJoltError shape

end BinaryJoltQed.Piop.Composition.Configured
