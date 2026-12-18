import ArkLib.Interactive.Choreo.AttachWitness
import BinaryJoltQed.Piop.Composition.Defs.Phases

/-!
# Passing the claims from one batch to the next

Each batch fixes some of the parameters of the next batch. The claims can depend on the
messages, but the types and number of the remaining moves depend only on the shape.

## Main definitions

* `Batches` retains the public output of each batch for its continuation.
* `Batches.Follows` checks the remaining schedule after every possible output.
* `Batches.run` binds the scripts on that schedule.

## Main results

The composition rules for these scripts are in `Proofs/Carry.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction PFunctor FreeM
open scoped Interactive.Choreo.ProtocolNotation

/-- The verifier passes the new claims to the continuation, which also retains earlier
claims. The oracle bundle can grow when the prover commits the auxiliary partials.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
inductive Batches : OracleBundle → Type 1 where
  /-- The opening has checked all the remaining claims. -/
  | finish {bundle : OracleBundle} : Batches bundle
  /-- Run one batch with its inputs and local phase identifiers already supplied. -/
  | step {bundle next : OracleBundle} {Output : Type} {spec : OracleProtocolSpec}
      (batch : Choreo .oracle (.base bundle) next Unit Unit Output spec)
      (phases : PhaseMap spec) (rest : Output → Batches next) : Batches bundle

namespace Batches

variable {bundle next : OracleBundle} {Input Output : Type} {spec : OracleProtocolSpec}

/-- Supply a batch with the projection of the accumulated claims that it reads. -/
def applyBatch (batch : Choreo.OracleScript Input bundle Output next spec)
    (input : Input) (phases : PhaseMap spec) (rest : Output → Batches next) : Batches bundle :=
  .step (batch input) phases rest

-- CHECK: crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records
-- determines the windows before the first challenge.
/-- All possible output claims of a batch give the same schedule for its continuation. -/
def Follows : {bundle : OracleBundle} → Batches bundle → OracleProtocolSpec → Prop
  | _, .finish, schedule => schedule = OracleProtocolSpec.done
  | _, @step _ _ _ first _ _ rest, schedule =>
    ∃ tail : OracleProtocolSpec, schedule = first.append (fun _ => tail) ∧
      ∀ output, (rest output).Follows tail

/-- Discard the oracle handles once all the opening checks have run.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def discard (bundle : OracleBundle) :
    Choreo.OracleScript Unit bundle Unit .empty OracleProtocolSpec.done :=
  protocol
    input _
    output ()

/-- Run the batches in order. The proof of `Follows` identifies the types of the
remaining messages after every possible value of the new claims. -/
def run : {bundle : OracleBundle} → (batches : Batches bundle) →
    (schedule : OracleProtocolSpec) → batches.Follows schedule →
    Choreo .oracle (.base bundle) .empty Unit Unit Unit schedule
  | bundle, .finish, schedule, follows =>
    (show schedule = OracleProtocolSpec.done from follows).symm ▸ discard bundle ()
  | _, @step _ _ _ first batch _ rest, schedule, follows =>
    let tail := follows.choose
    let same : schedule = first.append (fun _ => tail) := follows.choose_spec.1
    same.symm ▸ batch.bind (fun output => (rest output).run tail (follows.choose_spec.2 output))

end Batches

end BinaryJoltQed.Piop.Composition
