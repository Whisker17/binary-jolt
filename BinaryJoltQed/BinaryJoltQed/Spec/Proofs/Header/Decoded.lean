import BinaryJoltQed.Spec.Defs.Header.Decoded
import BinaryJoltQed.Spec.Full.Proofs.Header
import BinaryJoltQed.Spec.Proofs.PublicRows
import BinaryJoltQed.Spec.Proofs.Relation

/-!
# The run relation at the decoded proof header

## Main results

* `dimensions_of_admission` gives every admitted shape the indices of a decoded proof.
* `ofProof_ram` recovers the RAM exponent without truncation.
* `haltingSailRun_ofProof` identifies the cycle bound, record counts and halt PC of the
  extracted run with the fields of the decoded proof.
* `Epoch1.Header.ofProof_fields`, `Epoch1.familyLive_le_reserved`: the epoch-1 header keeps
  the proof's final PC, RAM exponent and records, and its family totals come from one block.
* `Epoch1.DecodedExecution.integerPointer_iff`, `Epoch1.reserved_zero_live`: the M pointer
  follows the reservation, which counts and exponents alone do not determine.
* `Epoch1.recordExponents_toOption`, `Epoch1.DecodedExecution.flags_toOption`: each flag slot
  is the size byte of its family reservation, sent exactly when the family is enabled.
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
  have bytecode : 1 ≤ shape.logKBytecode ∧ shape.logKBytecode ≤ 28 := by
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

/-! ### The epoch-1 decoded header -/

namespace BinaryJoltQed.Spec.Epoch1

open Bytecode Verifier

variable {configuration : Configuration} {dimensions : Dims} {scheme : CommitmentScheme}

/-- The epoch-1 header of a decoded proof keeps its RAM exponent, final PC and record block,
and its trace exponent is the proof's. -/
theorem Header.ofProof_fields (proof : DecodedExecution configuration dimensions scheme) :
    (Header.ofProof proof).logKRam = dimensions.logKRam.toUInt8 ∧
      (Header.ofProof proof).finalPc = proof.finalPc ∧
      (Header.ofProof proof).records = proof.records ∧
      (Header.ofProof proof).logT = dimensions.logT :=
  ⟨rfl, rfl, rfl, rfl⟩

/-- The live population and the reservation of every family come from the same checked block:
the live population is at most the reservation, which fits the trace. -/
theorem familyLive_le_reserved (proof : DecodedExecution configuration dimensions scheme)
    (kind : Full.FamilyKind) :
    (Header.ofProof proof).familyLive kind ≤ (Header.ofProof proof).familyReserved kind ∧
      (Header.ofProof proof).familyReserved kind ≤ 2 ^ dimensions.logT := by
  have h := proof.checked
  simp only [Full.Epoch1.Header.wellFormed, Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨Full.Epoch1.familyLive_le_familyCapacity h.1.1 kind,
    (Full.Epoch1.familyCapacity_le_capacityCharge _ kind).trans h.2⟩

/-- The M pointer is set exactly when the block reserves M ranks. -/
theorem DecodedExecution.integerPointer_iff
    (proof : DecodedExecution configuration dimensions scheme) :
    proof.integerPointer = true ↔ 0 < Full.Epoch1.familyCapacity proof.records .integerM := by
  rw [proof.pointer]
  simp

/-- A block without M entries leaves the M pointer unset. -/
theorem DecodedExecution.integerPointer_absent
    (proof : DecodedExecution configuration dimensions scheme)
    (absent : ∀ entry ∈ proof.records, entry.type.family ≠ .integerM) :
    proof.integerPointer = false := by
  have empty : proof.records.filter (·.type.family == .integerM) = [] :=
    List.filter_eq_nil_iff.mpr fun entry mem => by simp [absent entry mem]
  simp [proof.pointer, Full.Epoch1.familyCapacity, empty]

/-- An empty block and a reserved DIV class with no live record have the same live counts and
flag exponents, yet only the second reserves M ranks. The pointer field separates them. -/
theorem reserved_zero_live (cfg : Configuration) :
    integerWords cfg [⟨.m 4, 16, some 0⟩] = integerWords cfg [] ∧
      bigintWords cfg [⟨.m 4, 16, some 0⟩] = bigintWords cfg [] ∧
      recordExponents cfg [⟨.m 4, 16, some 0⟩] = recordExponents cfg [] ∧
      Full.Epoch1.familyCapacity [⟨.m 4, 16, some 0⟩] .integerM = 16 ∧
      Full.Epoch1.familyCapacity [] .integerM = 0 := by
  have live (ty : Full.Epoch1.RecordType) :
      Full.Epoch1.RecordEntries.liveCount [⟨.m 4, 16, some 0⟩] ty =
        Full.Epoch1.RecordEntries.liveCount [] ty := by
    simp only [Full.Epoch1.RecordEntries.liveCount, Full.Epoch1.RecordEntries.get, List.find?_cons]
    split <;> rfl
  refine ⟨?_, ?_, rfl, rfl, rfl⟩
  · simp only [integerWords, live]
  · simp only [bigintWords, live]

/-- Each flag slot of `recordExponents` is sent exactly when its family is enabled. Its value is
the size byte of the family reservation, and each Keccak slot reads its own partition. -/
theorem recordExponents_toOption (cfg : Configuration) (records : Full.Epoch1.RecordEntries) :
    let byte := fun n => UInt8.ofNat (Full.sizeByte n)
    let exps := recordExponents cfg records
    exps.gfMultiply.toOption =
        (if cfg.xgf128 then some (byte (Full.Epoch1.familyCapacity records .gfMultiply))
          else none) ∧
      exps.keccakShort.toOption =
        (if cfg.xkeccak then some (byte (records.capacityOf (.keccak false))) else none) ∧
      exps.keccakSponge.toOption =
        (if cfg.xkeccak then some (byte (records.capacityOf (.keccak true))) else none) ∧
      exps.carrylessMultiply.toOption =
        (if cfg.zbc then some (byte (Full.Epoch1.familyCapacity records .carrylessMultiply))
          else none) ∧
      exps.straddleLoad.toOption =
        (if cfg.zicclsm then some (byte (Full.Epoch1.familyCapacity records .straddleLoad))
          else none) ∧
      exps.straddleStore.toOption =
        (if cfg.zicclsm then some (byte (Full.Epoch1.familyCapacity records .straddleStore))
          else none) := by
  have slot (enabled : Bool) (value : UInt8) :
      (show When enabled UInt8 from
        if h : enabled = true then .some h value else .none (by simpa using h)).toOption =
        (if enabled then some value else none) := by
    cases enabled <;> rfl
  simp [recordExponents, slot, Full.Epoch1.familyExponent]

/-- The flag slots of a decoded epoch-1 proof are the projections of `recordExponents` on its
record block. -/
theorem DecodedExecution.flags_toOption
    (proof : DecodedExecution configuration dimensions scheme) :
    let byte := fun n => UInt8.ofNat (Full.sizeByte n)
    let exps := proof.familyExponents
    exps.gfMultiply.toOption =
        (if configuration.xgf128 then
          some (byte (Full.Epoch1.familyCapacity proof.records .gfMultiply)) else none) ∧
      exps.keccakShort.toOption =
        (if configuration.xkeccak then
          some (byte (proof.records.capacityOf (.keccak false))) else none) ∧
      exps.keccakSponge.toOption =
        (if configuration.xkeccak then
          some (byte (proof.records.capacityOf (.keccak true))) else none) ∧
      exps.carrylessMultiply.toOption =
        (if configuration.zbc then
          some (byte (Full.Epoch1.familyCapacity proof.records .carrylessMultiply)) else none) ∧
      exps.straddleLoad.toOption =
        (if configuration.zicclsm then
          some (byte (Full.Epoch1.familyCapacity proof.records .straddleLoad)) else none) ∧
      exps.straddleStore.toOption =
        (if configuration.zicclsm then
          some (byte (Full.Epoch1.familyCapacity proof.records .straddleStore)) else none) := by
  rw [proof.flags]
  exact recordExponents_toOption configuration proof.records

end BinaryJoltQed.Spec.Epoch1
