import BinaryJoltQed.Piop.Composition.Configured.Proofs.Composition
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Families
import BinaryJoltQed.Piop.Composition.Proofs.Statements

/-!
# Security of the configured protocol

The three guarantees hold for every configuration in scope.

## Main results

* `binaryJolt_complete` gives perfect completeness with the ideal prime sampler.
* `binaryJolt_rbrKnowledgeSound` gives knowledge soundness against Sail.
* `binaryJolt_pathError_le` bounds the error of each path.
* `soundness_of_proof` takes the shape from a decoded proof.
* `soundness_of_admitted_proof` binds the extracted run to the admitted header.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Bytecode Spec Verifier Interactive

-- CHECK: crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram
/-- For every configuration in scope, the prover with the ideal prime sampler always succeeds.
This holds on every honest table of a Sail run with its matching header. -/
theorem binaryJolt_complete : BinaryJoltComplete :=
  complete_of_families familyObligations

-- CHECK: crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected
/-- For every configuration in scope, the verifier satisfies ArkLib's variant of round-by-round knowledge
soundness ([BCFW25], Definition 4.2). The endpoint conditions are one-way, the error depends
on the challenge node and there is no proximity parameter. The proof gives no extraction-time
bound. It assumes the published lower bounds on prime counts in the sampling intervals. -/
theorem binaryJolt_rbrKnowledgeSound (primeCount : Integer.PublishedPrimeCountBound) :
    BinaryJoltRbrKnowledgeSound :=
  rbrKnowledgeSound_of_families familyObligations primeCount

-- CHECK: crates/binary-jolt-verifier/src/grinding/phase.rs::loss
/-- Each charged challenge on a path consumes a distinct ledger position. -/
theorem binaryJolt_pathError_le : BinaryJoltPathErrorLe :=
  pathErrorLe_of_ledger (familyObligations .base).ledger

-- CHECK: crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read
/-- The decoded header fixes the trace bound and counts. This specialization takes any
placement and plan.
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::Header::records` -/
theorem soundness_of_proof (sound : BinaryJoltRbrKnowledgeSound)
    {dimensions : Dims} {scheme : CommitmentScheme} (registration : Registration)
    (scope : registration.configuration.InScope = true)
    (proof : DecodedExecution registration.configuration dimensions scheme)
    (placement : Placement) (plan : Option BitzPlan) :
    BinaryJoltRbrKnowledgeSoundAt (Shape.ofProof registration proof placement plan) scope := by
  exact sound (Shape.ofProof registration proof placement plan) scope

-- CHECK: crates/binary-jolt-verifier/src/statement/registration.rs::CheckedInputs::admit_registered_header
-- CHECK: crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header
/-- The run extracted at an admitted proof in scope fits this proof's trace and record bounds
and halts at its final PC. The other conclusions and hypotheses are those of
`Composition.soundness_of_admitted_proof`.
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::Header::records` -/
theorem soundness_of_admitted_proof (primeCount : Integer.PublishedPrimeCountBound)
    {dimensions : Dims} {scheme : CommitmentScheme} (registration : Registration)
    (scope : registration.configuration.InScope = true)
    (proof : DecodedExecution registration.configuration dimensions scheme)
    (publicProgram : dimensions.program = .publicProgram)
    (single : dimensions.role = .single)
    (unadvised : dimensions.advice = .none)
    (placement : Placement) (plan : Option BitzPlan)
    (statement : ConfiguredStatement registration.configuration)
    (source : Rv64i.Program) (admitted : Spec.Admitted registration dimensions.logT)
    (accepted : admitHeader registration statement (Spec.Header.ofProof proof) placement plan =
      .ok admitted)
    (bytecode : statement.program.logKBytecode = dimensions.logKBytecode)
    (sheets : placement.logSheets = dimensions.logCommittedSheets)
    (listed : SourceProgram registration.configuration admitted.base source)
    (digest : statement.program.DigestMatches source) :
    let shape := Shape.ofProof registration proof placement plan
    let inst := Instance.ofProof registration proof placement plan statement source admitted
      accepted bytecode listed digest
    dimensions = (dimensions_of_admission inst).choose ∧
    admitted.header.logKRam.toNat = dimensions.logKRam ∧
    admitted.placement.logSheets = dimensions.logCommittedSheets ∧
    letI := binaryJoltUniform shape scope
    (binaryJoltVerifierAt shape scope inst).rbrKnowledgeSoundness
      (fun _ steps =>
        (steps ≤ 2 ^ dimensions.logT ∧ ∃ states, AdmissibleRun inst steps states ∧
          FitsCapacity (Spec.Header.ofProof proof) admitted.bitzPlan source states) ∧
        haltPc inst steps = proof.finalPc)
      (fun _ _ _ (_ : Unit) => True)
      (binaryJoltNodeError shape scope) := by
  intro shape inst
  have fields := acceptedFields inst
  refine ⟨?_, (congrArg (fun header => header.logKRam.toNat) fields.1).trans (ofProof_ram proof),
    (congrArg Placement.logSheets fields.2.1).trans sheets, ?_⟩
  · obtain ⟨trace, ram, programSize, sheetCount, role, program, advice⟩ :=
      (dimensions_of_admission inst).choose_spec
    generalize (dimensions_of_admission inst).choose = checked at *
    have sameRam : dimensions.logKRam = checked.logKRam := (ofProof_ram proof).symm.trans ram.symm
    have sameBytecode : dimensions.logKBytecode = checked.logKBytecode := programSize.symm
    have sameWidths : dimensions.widths = checked.widths := by
      apply Option.some.inj
      rw [← dimensions.hLayout, ← checked.hLayout, sameBytecode, sameRam]
    cases dimensions
    cases checked
    rw [Dims.mk.injEq]
    exact ⟨trace.symm, sameRam, sameBytecode, sheets.symm.trans sheetCount.symm, sameWidths,
      single.trans role.symm, publicProgram.trans program.symm, unadvised.trans advice.symm⟩
  have atShape := soundness_of_proof (binaryJolt_rbrKnowledgeSound primeCount)
    registration scope proof placement plan
  unfold BinaryJoltRbrKnowledgeSoundAt at atShape
  have atInstance := Choreo.rbrKnowledgeSoundnessUsing_comap (binaryJolt shape scope)
    (fun _ : Unit => inst) atShape
  have relation := funext fun steps => propext (haltingSailRun_ofProof registration proof
    placement plan statement source admitted accepted bytecode listed digest steps)
  change (binaryJoltVerifierAt shape scope inst).rbrKnowledgeSoundnessUsing
    (fun _ => HaltingSailRun inst) (fun _ _ _ (_ : Unit) => True)
    (binaryJoltDraw shape scope) (binaryJoltNodeError shape scope) at atInstance
  rw [relation] at atInstance
  exact atInstance

end BinaryJoltQed.Piop.Composition.Configured
