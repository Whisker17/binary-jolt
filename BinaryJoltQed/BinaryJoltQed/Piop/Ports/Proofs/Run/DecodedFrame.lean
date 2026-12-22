import BinaryJoltQed.Spec.Defs.Machine.Epoch1
import BinaryJoltQed.Spec.Program.Proofs.Check
import BinaryJoltQed.Spec.Proofs.Geometry
import BinaryJoltQed.Spec.Proofs.Header.Decoded
import BinaryJoltQed.Spec.Proofs.Selection.Epoch1

/-!
# The replay frame of a checked public epoch-1 proof

The record reader and the descriptor check the same block. The placement search uses
its reservations and the public program's table size. Its packing certificate supplies
the geometry needed by `capacityReplay_of_liveTables`.

The proof dimensions carry the initial address partition. The selected placement can
change that partition while preserving both address sizes. Relating the selected widths
and the checked base to a particular replay machine remains a separate obligation.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open Verifier
open Spec.Epoch1 (DecodedExecution Header PlacedHeader PlacementAdmitted selectedPlacement)
open Spec.ProgramCheck (Listing checkEpochOne checkEpochOneDigest_iff check_iff epochOnePublic)
open VCVio.Algorithms.Keccak (sha3Digest256)
open private native from BinaryJoltQed.Spec.Proofs.Geometry

variable {dimensions : Dims} {scheme : CommitmentScheme}

/-- A successful mask lookup inherits the limits of the registered size range.
`crates/binary-jolt-verifier/src/admission/descriptor/rows.rs::general_sizes` -/
private theorem inRange {mask lo hi bits : ℕ} (limit : hi < 64)
    (within : Full.maskWithin mask (Full.exponentMask lo hi) = true)
    (found : Full.maskContains mask bits = true) : lo ≤ bits ∧ bits ≤ hi := by
  apply (Full.maskContains_exponentMask limit).mp
  have subset : mask &&& Full.exponentMask lo hi = mask :=
    eq_of_beq (Bool.and_eq_true_iff.mp within).2
  obtain ⟨small, member⟩ := Bool.and_eq_true_iff.mp found
  have bit : (mask &&& Full.exponentMask lo hi).testBit bits = true := by
    rw [subset]
    exact member
  rw [Nat.testBit_and] at bit
  exact Bool.and_eq_true_iff.mpr ⟨small, (Bool.and_eq_true_iff.mp bit).2⟩

/-- The base check retains the trace exponent and uses the decoder's initial partition.
`crates/binary-jolt-verifier/src/statement.rs::check_layout` -/
private theorem baseIndices {cfg : Bytecode.Configuration} {s : Spec.ConfiguredStatement cfg}
    {base : Spec.BaseAdmitted cfg} {pc : UInt64}
    (accepted : Spec.admitBase s dimensions.logT dimensions.logKRam pc = .ok base)
    (bytecode : s.program.logKBytecode = dimensions.logKBytecode) :
    base.traceExponent = dimensions.logT ∧ base.widths = dimensions.widths := by
  have initial : layoutOf s.program.logKBytecode dimensions.logKRam = some dimensions.widths := by
    rw [bytecode, dimensions.hLayout]
  unfold Spec.admitBase Spec.checkFinish at accepted
  cases layout : admitLayout dimensions.logT s.program.logKBytecode dimensions.logKRam
      s.program.lowestAddress.toNat <;>
    simp only [layout, bind, Except.bind, pure, Except.pure, throw, throwThe,
      MonadExceptOf.throw] at accepted
  case error => repeat' first | contradiction | split at accepted
  case ok result =>
    have widths : result.val = dimensions.widths := by
      unfold admitLayout at layout
      simp only [initial, bind, Except.bind, pure, Except.pure, throw, throwThe,
        MonadExceptOf.throw] at layout
      repeat' first | contradiction | split at layout
      cases layout
      rfl
    repeat' first | contradiction | split at accepted
    cases accepted
    exact ⟨rfl, widths⟩

/-- The search succeeds for the decoded block and certifies the actual rectangles,
including any rank padding chosen by the final trial.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::with_integer_capacities`,
`crates/binary-jolt-arith/src/family/segments.rs::Placement::from_admitted_rects` -/
private theorem decodedPlacement {registration : Full.Epoch1.Registration}
    (proof : DecodedExecution registration.configuration dimensions scheme)
    (valid : proof.records.valid = true)
    (trace : 1 ≤ dimensions.logT ∧ dimensions.logT ≤ 28)
    (ram : 5 ≤ (Header.ofProof proof).logKRam.toNat ∧ (Header.ofProof proof).logKRam.toNat ≤ 31)
    {b : ℕ} (bytecode : 1 ≤ b ∧ b ≤ 28) :
    ∃ p, PlacementAdmitted registration (Header.ofProof proof) b p := by
  have limits : Spec.Epoch1.Limits (Header.ofProof proof) :=
    ⟨trace, ram, fun f => (Spec.Epoch1.familyLive_le_reserved proof
      (Full.Epoch1.straddleKind (f == .store))).2⟩
  have total : ∑ i, (Header.ofProof proof).integerCapacity i ≤ 2 ^ dimensions.logT := by
    have bound := (Spec.Epoch1.familyLive_le_reserved proof .integerM).2
    change Full.Epoch1.familyCapacity proof.records .integerM ≤ 2 ^ dimensions.logT at bound
    have classes : Full.Epoch1.familyTypes .integerM =
        (List.finRange 13).map Full.Epoch1.RecordType.m :=
      Full.Epoch1.familyTypes_eq .integerM
    rw [Full.Epoch1.familyCapacity_eq_sum valid, classes, List.map_map] at bound
    change ((List.finRange mClassCount).map (Header.ofProof proof).integerCapacity).sum ≤
      2 ^ dimensions.logT at bound
    rw [← List.sum_toFinset _ (List.nodup_finRange _), List.toFinset_finRange] at bound
    exact bound
  obtain ⟨candidate, chosen, trial⟩ := Spec.Epoch1.selectedTrial limits total bytecode
  obtain ⟨layout, tally, _⟩ := native (p := candidate.placement) bytecode.2 ram.2 trial.member
  obtain ⟨sizes, inside, apart⟩ := trial.correct
  rw [← tally] at inside
  have rows : dimensions.logT + candidate.placement.logSheets ≤ Spec.maxLogRows :=
    Nat.add_le_add trace.2 trial.sheets
  exact ⟨_, chosen, layout, rows, sizes, inside, apart⟩

/-- The public descriptor and proof form exclude advised executions.
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::DescriptorFields::classify_route` -/
private theorem publicRoute {registration : Full.Epoch1.Registration}
    (valid : registration.Valid) (mode : registration.programMode = .publicProgram)
    (publicProgram : dimensions.program = .publicProgram) :
    registration.route = some .single ∧ dimensions.advice = .none := by
  constructor
  · have route : registration.route.isSome = true := (Bool.and_eq_true_iff.mp valid).2
    cases h : registration.continuationScope <;>
      simp [Full.Epoch1.Registration.route, h, mode] at route ⊢
  · have bare : dimensions.advice.isAdvised ≠ true := by
      intro advised
      have committed := dimensions.hAdviceProgram advised
      rw [publicProgram] at committed
      contradiction
    cases h : dimensions.advice <;> simp [h, AdviceForm.isAdvised] at bare ⊢

/-- Build the replay frame from the successful component checks for one public execution.
The sheet exponent is an explicit decoder index. The source check reads the RAM of the
returned base and compares the original epoch-1 digest.
`crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read`,
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities`,
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::check_finish`,
`crates/binary-jolt-verifier/src/program.rs::PublicProgram::new` -/
theorem decodedFrame_of_checks (registration : Full.Epoch1.Registration)
    (proof : DecodedExecution registration.configuration dimensions scheme)
    (statement : Spec.ConfiguredStatement registration.configuration)
    (base : Spec.BaseAdmitted registration.configuration) (text : Listing)
    (placement : Spec.Placement)
    (scope : registration.configuration.InScope = true)
    (valid : registration.Valid) (mode : registration.programMode = .publicProgram)
    (publicProgram : dimensions.program = .publicProgram) (single : dimensions.role = .single)
    (traceMask : Full.maskWithin registration.sizes.traceBits (Full.exponentMask 1 28) = true)
    (ramMask : Full.maskWithin registration.sizes.ramBits (Full.exponentMask 5 31) = true)
    (ramChecked : Full.maskContains registration.sizes.ramBits dimensions.logKRam = true)
    (capacities : registration.capacitiesAdmitted dimensions.logT proof.records = true)
    (accepted : Spec.admitBase statement dimensions.logT dimensions.logKRam proof.finalPc = .ok base)
    (program : checkEpochOne dimensions.logKBytecode statement.program text (Spec.ramImage base) = true)
    (selected : selectedPlacement (Header.ofProof proof) dimensions.logKBytecode = some placement)
    (sheets : placement.logSheets = dimensions.logCommittedSheets) :
    ∃ (frame : PlacedHeader) (cfg : frame.registration.configuration = registration.configuration)
        (time : frame.logT = dimensions.logT),
      frame.registration = registration ∧ frame.registration.configuration.InScope = true ∧
      frame.registration.route = some .single ∧ dimensions.role = .single ∧ dimensions.advice = .none ∧
      cast (congrArg₂ Header cfg time) frame.header = Header.ofProof proof ∧
      frame.header.records = proof.records ∧ frame.header.finalPc = proof.finalPc ∧
      frame.logKRam = dimensions.logKRam ∧ frame.logKBytecode = dimensions.logKBytecode ∧
      frame.placement = placement ∧ frame.placement.logSheets = dimensions.logCommittedSheets ∧
      selectedPlacement (Header.ofProof proof) statement.program.logKBytecode = some frame.placement ∧
      frame.placement.integerCapacity = (Header.ofProof proof).integerCapacity ∧
      frame.widths = placement.widths dimensions.logKBytecode dimensions.logKRam ∧
      LayoutFacts base.logKBytecode base.logKRam frame.widths ∧
      base.statement = statement ∧ base.traceExponent = frame.logT ∧
      base.logKRam = frame.logKRam ∧ base.logKBytecode = frame.logKBytecode ∧
      base.finalPc = frame.header.finalPc ∧ base.widths = dimensions.widths ∧
      FinalPcChecked statement.program.pcBase dimensions.logKBytecode proof.finalPc ∧
      Spec.checkMemoryBounds statement dimensions.logKRam = .ok () ∧
      Spec.SourceProgram registration.configuration base (Spec.ProgramCheck.source text) ∧
      statement.program.digest.toArray =
        (sha3Digest256 (epochOnePublic statement.program text)).data := by
  obtain ⟨route, bare⟩ := publicRoute (dimensions := dimensions) valid mode publicProgram
  obtain ⟨same, final, ram, _, memory⟩ := (Spec.admitBase_checks accepted).1
  simp only [checkEpochOne, Bool.and_eq_true, decide_eq_true_eq, checkEpochOneDigest_iff] at program
  obtain ⟨⟨bytecode, listing⟩, digest⟩ := program
  have listed : Spec.SourceProgram registration.configuration base (Spec.ProgramCheck.source text) := by
    rw [← same] at listing
    exact ((check_iff base).mp listing).2
  obtain ⟨time, initial⟩ := baseIndices (dimensions := dimensions) accepted bytecode
  have finish := base.finalChecked
  rw [same, bytecode, final] at finish
  rw [same] at memory
  have decodedRam : (Header.ofProof proof).logKRam.toNat = dimensions.logKRam := by
    have upper : dimensions.logKRam ≤ 32 := dimensions.hRam.2
    change dimensions.logKRam.toUInt8.toNat = dimensions.logKRam
    rw [Nat.toUInt8, UInt8.toNat_ofNat', Nat.mod_eq_of_lt (by omega)]
  have wire := proof.checked
  simp only [Full.Epoch1.Header.wellFormed, Bool.and_eq_true] at wire
  have records : Spec.Epoch1.recordsAdmitted registration dimensions.logT proof.records = true :=
    Bool.and_eq_true_iff.mpr ⟨wire.1.1, capacities⟩
  have checks := capacities
  simp only [Full.Epoch1.Registration.capacitiesAdmitted, Full.Epoch1.Registration.traceAdmitted,
    Bool.and_eq_true] at checks
  have traceRange := inRange (by decide) traceMask checks.1.1.1.2
  have ramRange := inRange (by decide) ramMask ramChecked
  rw [← decodedRam] at ramRange
  obtain ⟨p, placed⟩ := decodedPlacement (registration := registration) proof wire.1.1
    traceRange ramRange statement.program.dimension
  have chosen := selected
  rw [← bytecode] at chosen
  have eq := Option.some.inj (placed.1.symm.trans chosen)
  subst p
  let frame : PlacedHeader :=
    ⟨registration, dimensions.logT, statement.program.logKBytecode, Header.ofProof proof,
      placement, records, placed⟩
  refine ⟨frame, rfl, rfl, rfl, scope, route, single, bare, rfl, rfl, rfl, decodedRam, bytecode,
    rfl, sheets, chosen, Spec.Epoch1.selectedCapacity selected, ?_, ?_, same, time,
    ram.trans decodedRam.symm, ?_, final, initial, finish, memory, listed, digest⟩
  · change placement.widths statement.program.logKBytecode (Header.ofProof proof).logKRam.toNat = _
    rw [bytecode, decodedRam]
  · unfold Spec.BaseAdmitted.logKBytecode
    rw [same, ram, ← decodedRam]
    exact placed.2.1
  · change base.statement.program.logKBytecode = statement.program.logKBytecode
    rw [same]

end BinaryJoltQed.Constraints.Run.Epoch1
