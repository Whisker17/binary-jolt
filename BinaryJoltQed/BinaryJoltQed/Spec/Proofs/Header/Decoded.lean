import BinaryJoltQed.Spec.Defs.Header.Decoded
import BinaryJoltQed.Spec.Proofs.PublicRows
import BinaryJoltQed.Spec.Proofs.Relation

/-!
# The run relation at the decoded proof header

## Main results

* `dimensions_of_admission` gives every admitted shape the indices of a decoded proof.
* `ofProof_ram` recovers the RAM exponent without truncation.
* `haltingSailRun_ofProof` identifies the cycle bound, record counts and halt PC of the
  extracted run with the fields of the decoded proof.
-/

namespace BinaryJoltQed.Spec

open Bytecode Verifier Rv64i

variable {dimensions : Dims} {scheme : CommitmentScheme}

/-- The address partition in the base checks exists even when the family placement
subsequently selects different chunk widths. -/
private theorem base_layout {shape : Shape} (inst : Instance shape) :
    ∃ widths, layoutOf shape.logKBytecode shape.logKRam.toNat = some widths := by
  rw [← inst.bytecodeExponent]
  cases layout : layoutOf inst.statement.program.logKBytecode shape.logKRam.toNat with
  | some widths => exact ⟨widths, rfl⟩
  | none =>
    have accepted := (acceptedFields inst).2.2
    cases checked : admitLayout shape.logT inst.statement.program.logKBytecode
        shape.logKRam.toNat inst.statement.program.lowestAddress.toNat with
    | error failure =>
      unfold admitBase at accepted
      simp only [checked, bind, Except.bind, throw, throwThe,
        MonadExceptOf.throw] at accepted
      repeat' first | contradiction | split at accepted
    | ok result =>
      unfold admitLayout at checked
      simp only [layout, bind, Except.bind, throw, throwThe,
        MonadExceptOf.throw] at checked
      repeat' first | contradiction | split at checked

-- CHECK: crates/binary-jolt-verifier/src/proof.rs::check_trace_exponent
-- checks the proof's exponent against the selected registration. The placement supplies
-- the additional sheet exponent in crates/binary-jolt-verifier/src/statement.rs::check_row_exponent.
/-- Every admitted public execution has proof dimensions with the same trace length, RAM
size, bytecode size and number of sheets. This also covers registrations whose traces
exceed the transparent scheme's opening limit. -/
theorem dimensions_of_admission {shape : Shape} (inst : Instance shape) :
    ∃ dimensions : Dims, dimensions.logT = shape.logT ∧
      dimensions.logKRam = shape.logKRam.toNat ∧
      dimensions.logKBytecode = shape.logKBytecode ∧
      dimensions.logCommittedSheets = shape.placement.logSheets ∧
      dimensions.role = .single ∧ dimensions.program = .publicProgram ∧ dimensions.advice = .none := by
  obtain ⟨widths, layout⟩ := base_layout inst
  have lower := inst.base.layout.1.trace.1
  rw [inst.admitted.traceExponent] at lower
  have rows := inst.admitted.placementValid.2.2.1
  rw [(acceptedFields inst).2.1] at rows
  have ram : Decode.RamExponentAdmitted shape.logKRam.toNat := by
    rw [← (baseFields inst).2.2.1]
    exact inst.base.layout.1.ram
  have bytecode : 1 ≤ shape.logKBytecode ∧ shape.logKBytecode ≤ 24 := by
    rw [← inst.bytecodeExponent]
    exact inst.statement.program.dimension
  exact ⟨⟨shape.logT, shape.logKRam.toNat, shape.logKBytecode, shape.placement.logSheets,
    ⟨lower, (baseFields inst).2.2.2.1⟩, rows, ram, bytecode, widths, layout, .single,
    .publicProgram, .none, nofun, nofun⟩, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- The RAM exponent validated by the decoder fits in the header byte.
`crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read` -/
theorem ofProof_ram {configuration : Configuration}
    (proof : DecodedExecution configuration dimensions scheme) :
    (Header.ofProof proof).logKRam.toNat = dimensions.logKRam := by
  have upper : dimensions.logKRam ≤ 32 := dimensions.hRam.2
  change dimensions.logKRam.toUInt8.toNat = dimensions.logKRam
  rw [Nat.toUInt8, UInt8.toNat_ofNat', Nat.mod_eq_of_lt (by omega)]

-- CHECK: crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent reads the trace exponent
-- and crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::check_finish checks the
-- final PC. Soundness quantifies over the proof that supplied them.
/-- At the instance of an admitted proof, the run fits the trace and the record capacities
of this proof and halts at its reported PC.
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::Header::records` -/
theorem haltingSailRun_ofProof (registration : Registration)
    (proof : DecodedExecution registration.configuration dimensions scheme)
    (placement : Placement) (plan : Option BitzPlan)
    (statement : ConfiguredStatement registration.configuration)
    (source : Program) (admitted : Admitted registration dimensions.logT)
    (accepted : admitHeader registration statement (Header.ofProof proof) placement plan =
      .ok admitted)
    (bytecode : statement.program.logKBytecode = dimensions.logKBytecode)
    (listed : SourceProgram registration.configuration admitted.base source)
    (digest : statement.program.DigestMatches source) (n : ℕ) :
    let inst := Instance.ofProof registration proof placement plan statement source admitted
      accepted bytecode listed digest
    HaltingSailRun inst n ↔
      (n ≤ 2 ^ dimensions.logT ∧ ∃ states, AdmissibleRun inst n states ∧
        FitsCapacity (Header.ofProof proof) admitted.bitzPlan source states) ∧
      haltPc inst n = proof.finalPc := by
  intro inst
  rw [haltingSailRun_iff, sailRelation_iff]
  rw [(acceptedFields inst).1]
  rfl

end BinaryJoltQed.Spec
