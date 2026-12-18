import BinaryJoltQed.Piop.Composition.Defs.Error
import BinaryJoltQed.Spec.Defs.Header.Decoded
import BinaryJoltQed.Spec.Defs.HonestHeader

/-!
# Completeness and knowledge soundness of the PIOP

The two guarantees concern the interactive protocol for RV64IM_Zicclsm (mask 3).
The verifier uses ideal commitment oracles. The prover commits the witness in the first message.
A multilevel exponent plan requires an auxiliary commitment before the exponent challenges.

## Main definitions

`HonestProverInput` specifies the completeness relation. The witness consists of the committed sheets.

* `steps` gives the number of steps before the halt.
* `run` requires a valid Sail run of that length.
* `header` requires the honest header for the run under the default ladder policy.
* `traceExponent` checks the padded length of each sheet.
* `table` requires an honest representation of the run.

`Spec.HaltingSailRun` specifies the soundness relation. The extractor returns the step count.

* `withinTrace` bounds the number of steps.
* `run` requires a valid Sail run within the record capacities.
* `haltsAtFinalPc` checks the final PC against the header.

## Main results

* `BinaryJoltComplete` requires zero completeness error for every challenge oracle.
* `BinaryJoltRbrKnowledgeSoundAt` specifies knowledge soundness at one shape.
* `BinaryJoltRbrKnowledgeSound` covers all shapes with mask 3.
* `BinaryJoltPathErrorLe` bounds the sum of the errors along each path.

`Proofs/Statements.lean` also gives the knowledge soundness statement for a decoded proof.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction PFunctor.FreeM Spec Ledger

-- CHECK: crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram
/-- The sheets must encode a run of the public program with its honest header.
`Nonempty` means that some step count satisfies all the conditions below.
Only the sheets are the prover's witness.
`crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram` -/
structure HonestProverInput {shape : Shape} (inst : Instance shape) (sheets : Witness shape) where
  /-- This is the number of steps before the halt. The run, the header and the sheets must use the
  same step count. -/
  steps : ℕ
  /-- The public statement must be true for this run.
  Sail must execute the program within the trace bound and the record capacities. -/
  run : SailRelation inst steps
  /-- The honest header records the PC at halt and the exact live count of each M class,
  one record per active instruction. The prover counts crossing loads and stores separately.
  This completeness statement uses the default ladder rule `ladder_k(2, ·)` for each
  M class and crossing family. The rule omits unused types and rounds a count of 9 to
  capacity 10. A pinned profile can reserve unused types. It rejects a count above
  capacity or a nonzero count for an omitted type.

  Soundness requires only that each M live count bound the corresponding instruction
  count. Duplicate records can cancel in pairs under parity coverage.
  `crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations`,
  `crates/binary-jolt-prover/src/family/capacity.rs::CapacityRule::round`,
  `crates/binary-jolt-arith/src/family/capacity.rs::ladder_k`,
  `crates/binary-jolt-prover/src/family/capacity.rs::CapacityPolicy::capacity`,
  `crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
  header : honestHeader inst steps = some inst.header
  /-- Each sheet must contain exactly `2^logT` cycles after padding.
  The prover writes the trace exponent before the first challenge. This check ensures that the
  header specifies the correct table size.
  `crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::trace_exponent` -/
  traceExponent : honestTraceExponent (cycleCount sheets) = some inst.header.logT
  /-- The sheets must contain the native rows and both types of records for this run.
  The verifier reads these cells at the positions that admission selected.
  `crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram` -/
  table : HonestTable inst steps sheets

-- CHECK: crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::trace_exponent
/-- For mask 3, the honest prover succeeds with probability one on every honest input.
This holds for every stateful challenge oracle and every honest representation of the run.
`Set.univ` imposes no further condition on the output. The final zero is the completeness error.
When the protocol samples a prime, the model uses the ideal prime sampler.
`crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::trace_exponent` -/
def BinaryJoltComplete : Prop :=
  ∀ (shape : Shape) (mask : shape.configuration.mask = 3)
      (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (binaryJoltSpec shape mask))),
    (binaryJoltReduction shape mask).completeness oracle
      {input | Nonempty (HonestProverInput input.1.1 input.2)} Set.univ 0

-- CHECK: crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent
/-- For one shape with mask 3, the verifier must satisfy round-by-round knowledge soundness.
The extractor must recover a step count for a Sail run within the header bounds and at the
declared final PC.
ArkLib's variant of [BCFW25] Definition 4.2 uses one-way endpoint conditions and no proximity
parameter. It bounds the error at each uniform challenge node and gives no extraction-time bound.
The output relation accepts every output.
`crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent` -/
def BinaryJoltRbrKnowledgeSoundAt (shape : Shape) (mask : shape.configuration.mask = 3) : Prop :=
  (binaryJoltReduction shape mask).verifier.rbrKnowledgeSoundness
    (fun input => HaltingSailRun input.1) (fun _ _ _ (_ : Unit) => True)
    (binaryJoltNodeError shape mask)

-- CHECK: crates/binary-jolt-verifier/src/verifier.rs::verify_body
/-- Round-by-round knowledge soundness must hold for every shape with mask 3.
Each shape determines the challenge schedule for RV64IM_Zicclsm.
The theorem explicitly assumes the published lower bound on the number of primes.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def BinaryJoltRbrKnowledgeSound : Prop :=
  ∀ (shape : Shape) (mask : shape.configuration.mask = 3), BinaryJoltRbrKnowledgeSoundAt shape mask

-- CHECK: crates/binary-jolt-verifier/src/grinding/phase.rs::loss
/-- For mask 3, the sum of challenge errors along any path cannot exceed the total error in the
ledger.
This bound includes paths on which the prover adapts each message to previous challenges.
`crates/binary-jolt-verifier/src/grinding/phase.rs::loss` -/
def BinaryJoltPathErrorLe : Prop :=
  ∀ (shape : Shape) (mask : shape.configuration.mask = 3)
      (path : Path (binaryJoltSpec shape mask)),
    ∑ node ∈ challengeNodesOn oracleRoles (binaryJoltSpec shape mask) path,
      binaryJoltNodeError shape mask node ≤ binaryJoltError shape

end BinaryJoltQed.Piop.Composition
