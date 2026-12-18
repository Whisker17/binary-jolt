import ArkLib.Interactive.Choreo.Knowledge
import BinaryJoltQed.Piop.Composition.Proofs.Composition
import BinaryJoltQed.Spec.Proofs.Header.Decoded

/-!
# Security of the composed protocol

All three guarantees concern the interactive protocol for RV64IM_Zicclsm.

## Main definitions

The security properties are in `Composition/Statements.lean`.

## Main results

* `binaryJolt_complete` gives perfect completeness with the ideal prime sampler.
* `binaryJolt_rbrKnowledgeSound` gives knowledge soundness against Sail.
* `soundness_of_proof` takes the shape from a decoded proof.
* `soundness_of_admitted_proof` binds the extracted run to the admitted header.
* `binaryJolt_pathError_le` bounds the price of each execution.
-/

namespace BinaryJoltQed.Piop.Composition

open Bytecode Spec Verifier Interactive

-- CHECK: crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram
/-- The mask-3 prover with the ideal prime sampler always succeeds on every honest
table of a Sail run with its matching header. -/
theorem binaryJolt_complete : BinaryJoltComplete := by
  intro shape mask oracle
  exact (binaryJolt_perfectlyComplete shape mask).completeness oracle

-- CHECK: crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected
/-- For mask 3, the verifier satisfies ArkLib's variant of round-by-round knowledge
soundness ([BCFW25], Definition 4.2). The endpoint conditions are one-way, the error depends
on the challenge node and there is no proximity parameter. The proof gives no extraction-time
bound. It assumes the published lower bounds on prime counts in the sampling intervals.
The ledger retains the error for composite candidates in the modular projection. -/
theorem binaryJolt_rbrKnowledgeSound (primeCount : Integer.PublishedPrimeCountBound) :
    BinaryJoltRbrKnowledgeSound := by
  intro shape mask
  obtain ⟨state, bounded, _⟩ := extract_run shape mask primeCount
  unfold BinaryJoltRbrKnowledgeSoundAt
  rw [Choreo.rbrKnowledgeSoundness_iff_uniformDraw,
    OracleVerifier.rbrKnowledgeSoundnessUsing_iff_exists_locallyBounded]
  exact ⟨state, bounded⟩

-- CHECK: crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read
/-- The decoded header fixes the trace bound and counts. This specialization takes
any placement and plan. Admission and the final PC enter through the instance in
`soundness_of_admitted_proof`.
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::Header::records` -/
theorem soundness_of_proof (sound : BinaryJoltRbrKnowledgeSound)
    {dimensions : Dims} {scheme : CommitmentScheme} (registration : Registration)
    (mask : registration.configuration.mask = 3)
    (proof : DecodedExecution registration.configuration dimensions scheme)
    (placement : Placement) (plan : Option BitzPlan) :
    BinaryJoltRbrKnowledgeSoundAt (Shape.ofProof registration proof placement plan) mask := by
  exact sound (Shape.ofProof registration proof placement plan) mask

-- CHECK: crates/binary-jolt-verifier/src/proof.rs::check_trace_exponent
-- CHECK: crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header
/-- The run extracted at an admitted mask-3 proof fits this proof's trace and record
bounds and halts at its final PC. The decoded dimensions agree with those of the
admitted instance. The verifier schedule covers a single public execution without
advice. These three indices must be checked separately because `Header.ofProof`
forgets them. Admission checks the header, placement and plan.
The bytecode and sheet exponents connect the decoded dimensions to the public program
and commitment. The source listing and digest come from trusted preprocessing.
The published prime count bounds the error of the sampled branch.
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::Header::records` -/
theorem soundness_of_admitted_proof (primeCount : Integer.PublishedPrimeCountBound)
    {dimensions : Dims} {scheme : CommitmentScheme} (registration : Registration)
    (mask : registration.configuration.mask = 3)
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
    letI := binaryJoltUniform shape mask
    (binaryJoltVerifierAt shape mask inst).rbrKnowledgeSoundness
      (fun _ steps =>
        (steps ≤ 2 ^ dimensions.logT ∧ ∃ states, AdmissibleRun inst steps states ∧
          FitsCapacity (Spec.Header.ofProof proof) admitted.bitzPlan source states) ∧
        haltPc inst steps = proof.finalPc)
      (fun _ _ _ (_ : Unit) => True)
      (binaryJoltNodeError shape mask) := by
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
    registration mask proof placement plan
  unfold BinaryJoltRbrKnowledgeSoundAt at atShape
  have atInstance := Choreo.rbrKnowledgeSoundnessUsing_comap (binaryJolt shape mask)
    (fun _ : Unit => inst) atShape
  have relation := funext fun steps => propext (haltingSailRun_ofProof registration proof
    placement plan statement source admitted accepted bytecode listed digest steps)
  change (binaryJoltVerifierAt shape mask inst).rbrKnowledgeSoundnessUsing
    (fun _ => HaltingSailRun inst) (fun _ _ _ (_ : Unit) => True)
    (binaryJoltDraw shape mask) (binaryJoltNodeError shape mask) at atInstance
  rw [relation] at atInstance
  exact atInstance

open Interaction Ledger in
-- CHECK: crates/binary-jolt-verifier/src/grinding/phase.rs::loss
/-- Each charged challenge on a mask-3 path consumes a distinct ledger position. -/
theorem binaryJolt_pathError_le : BinaryJoltPathErrorLe := by
  classical
  intro shape mask path
  let phases := ledger shape (ScheduleInputs.ofShape shape)
  let nodes := challengeNodesOn oracleRoles (binaryJoltSpec shape mask) path
  let charged := nodes.filter fun node => binaryJoltNodeError shape mask node ≠ 0
  have priced (node : charged) : ∃ i : Fin phases.length,
      phaseAt shape mask node.val = .inl i.val ∧
      binaryJoltNodeError shape mask node.val = phases[i.val].error := by
    cases atPhase : phaseAt shape mask node.val with
    | inl i =>
      have inBounds := phaseAt_lt shape mask node.val i atPhase
      refine ⟨⟨i, inBounds⟩, rfl, ?_⟩
      simp only [binaryJoltNodeError, atPhase, List.getElem?_eq_getElem inBounds, phases]
    | inr _ =>
      have nonzero := (Finset.mem_filter.mp node.property).2
      exact (nonzero (by rw [binaryJoltNodeError, atPhase])).elim
  choose position atPosition price using priced
  have distinct : Function.Injective position := by
    intro left right same
    apply Subtype.ext
    exact phaseAt_injective shape mask path left.val right.val
      (Finset.mem_filter.mp left.property).1 (Finset.mem_filter.mp right.property).1
      (position right).val (by rw [atPosition left, same]) (atPosition right)
  rw [← Finset.sum_filter_ne_zero, ← Finset.sum_attach charged, binaryJoltError, pathError,
    ← Fin.sum_univ_fun_getElem phases Phase.error]
  exact Finset.sum_le_sum_of_injOn position distinct.injOn (Finset.subset_univ _)
    (fun node _ => (price node).le) (fun _ _ _ => bot_le)

end BinaryJoltQed.Piop.Composition
