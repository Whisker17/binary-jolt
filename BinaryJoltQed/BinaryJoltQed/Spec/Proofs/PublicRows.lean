import BinaryJoltQed.Spec.Statements.Machine
import BinaryJoltQed.Run.Bridge.Program
import BinaryJoltQed.Run.Sail.Offset
import BinaryJoltQed.Verifier.CodeCoverage.Proof

/-!
# Public rows at the selected widths

The statement checks fix the RAM origin, PC and dimensions. The source supplies the
instruction at each valid row, including the low bit of each PC-relative offset.
-/

namespace BinaryJoltQed.Spec

open Bytecode Rv64i Run Protocol Verifier
open Protocol.Tables (PublicRows logKRam logKBytecode)

/-- Successful base admission preserves the statement and final PC. The layout has the
requested RAM dimension, and both the I/O mask and the initial image fit in that domain. -/
theorem admitBase_checks {configuration : Configuration}
    {statement : ConfiguredStatement configuration} {logT logKRam : ℕ} {finalPc : UInt64}
    {base : BaseAdmitted configuration}
    (accepted : admitBase statement logT logKRam finalPc = .ok base) :
    (base.statement = statement ∧ base.finalPc = finalPc ∧ base.logKRam = logKRam ∧
      logT ≤ 31 ∧ checkMemoryBounds base.statement logKRam = .ok ()) ∧
    base.io.maskEnd ≤ 2 ^ logKRam ∧
      base.statement.program.imageStart + 2 ^ base.statement.program.logImageWords ≤
        2 ^ logKRam := by
  unfold admitBase checkFinish at accepted
  cases layout : admitLayout logT statement.program.logKBytecode logKRam
      statement.program.lowestAddress.toNat <;>
    simp only [layout, bind, Except.bind, pure, Except.pure, throw, throwThe,
      MonadExceptOf.throw] at accepted
  case error => repeat' first | contradiction | split at accepted
  case ok widths =>
    cases memory : checkMemoryBounds statement logKRam <;> rw [memory] at accepted <;>
      repeat' first | contradiction | split at accepted
    cases accepted
    exact ⟨⟨rfl, rfl, widths.property.2.1.2.2.1, Nat.le_of_not_lt (by assumption), memory⟩,
      Nat.le_of_not_lt (by assumption), Nat.le_of_not_lt (by assumption)⟩

/-- Successful header admission uses the given placement and header and checks the
registration's dimensions, statement caps and record entries on the returned base. -/
theorem admitHeader_checks {registration : Registration} {logT : ℕ}
    {statement : ConfiguredStatement registration.configuration}
    {header : Header registration.configuration logT} {placement : Placement}
    {plan : Option BitzPlan} {admitted : Admitted registration logT}
    (accepted : admitHeader registration statement header placement plan = .ok admitted) :
    admitted.placement = placement ∧
    admitBase statement logT header.logKRam.toNat header.finalPc = .ok admitted.base ∧
    dimensionsAdmitted registration admitted.base.statement header = true ∧
    statementCapsAdmitted registration admitted.base.statement = true ∧
    recordsAdmitted registration logT header.records = true ∧ admitted.header = header := by
  unfold admitHeader at accepted
  have valid := admitted.validRegistration
  simp only [valid.1, valid.2.1, valid, ↓reduceIte, ↓reduceDIte] at accepted
  cases checked : admitBase statement logT header.logKRam.toNat header.finalPc <;>
    simp only [checked, Except.mapError, bind, Except.bind, pure, Except.pure,
      throw, throwThe, MonadExceptOf.throw] at accepted <;>
    repeat' first | contradiction | split at accepted
  cases accepted
  exact ⟨rfl, rfl, by assumption, by assumption, by assumption, rfl⟩

variable {shape : Shape}

/-- Recover the actual header, selected placement and successful base check. -/
theorem acceptedFields (inst : Instance shape) :
    inst.admitted.header = inst.header ∧ inst.admitted.placement = shape.placement ∧
    admitBase inst.statement shape.logT shape.logKRam.toNat inst.finalPc = .ok inst.base := by
  obtain ⟨placement, checked, _, _, _, header⟩ := admitHeader_checks inst.accepted
  exact ⟨header, placement, checked⟩

/-- Recover the input statement, trace bound, RAM dimension and final PC from base admission. -/
theorem baseFields (inst : Instance shape) :
    inst.base.statement = inst.statement ∧ inst.base.finalPc = inst.finalPc ∧
    inst.base.logKRam = shape.logKRam.toNat ∧ shape.logT ≤ 31 ∧
    checkMemoryBounds inst.base.statement shape.logKRam.toNat = .ok () :=
  (admitBase_checks (acceptedFields inst).2.2).1

/-- The PC aperture is independent of the RAM and I/O fields. -/
theorem basePcRange (inst : Instance shape) : inst.base.pub.PcRangeFits :=
  ⟨inst.base.statement.program.pcRange.aligned, inst.base.statement.program.pcRange.fits⟩

/-- Bidirectional source coverage follows by inverting the row index on the PC aperture. -/
theorem sourceCoverage (inst : Instance shape) :
    Constraints.Run.ProgramRows shape.configuration inst.source inst.base.lowestAddress.toBitVec
      inst.base.pub ∧
    Constraints.Run.ListsProgram shape.configuration inst.source inst.base.lowestAddress.toBitVec
      inst.base.pub := by
  constructor
  · intro pc i hi
    obtain ⟨k, row, hk, lower, stored⟩ := inst.sourceProgram.lowers pc i hi
    exact ⟨k, row, pc_of_rowIndex (basePcRange inst) hk, lower, stored⟩
  · intro k hv
    have hk := rowIndex_pc (basePcRange inst) k
    obtain ⟨i, hi⟩ := Option.isSome_iff_exists.mp (inst.sourceProgram.listed _ k hk hv)
    obtain ⟨j, row, hj, lower, stored⟩ := inst.sourceProgram.lowers _ i hi
    obtain rfl := Option.some.inj (hj.symm.trans hk)
    exact ⟨i, row, hi, lower, stored⟩

/-- The row index checks PC alignment and the RAM bytes fix offset alignment. -/
theorem sourceAligned (inst : Instance shape) : inst.source.Aligned := by
  intro pc i hi
  obtain ⟨_, _, hk, _⟩ := inst.sourceProgram.lowers pc i hi
  refine ⟨rowIndex_aligned hk, ?_⟩
  obtain ⟨_, _, _, _, _, _, _, _, _, hd, _⟩ := inst.sourceProgram.decodes pc i hi
  have he := evenOffset_of_sourceDecodes hd
  cases i <;> first | trivial | exact (Bool.not_eq_true' _).mp he

/-- The selected placement uses the same RAM and bytecode dimensions as the statement. -/
theorem selectedDimensions (inst : Instance shape) :
    logKRam inst.admitted.widths = inst.base.logKRam ∧
      logKBytecode inst.admitted.widths = inst.base.logKBytecode := by
  have h := inst.admitted.placementValid.2.1.2.2
  refine ⟨h.1.trans ?_, h.2⟩
  rw [(acceptedFields inst).1]
  exact (baseFields inst).2.2.1.symm

/-- Transport the row premises together so no individual column needs casting. -/
theorem validAtWidths (inst : Instance shape) (widths : Layout.ChunkWidths)
    (ha : logKRam widths = inst.base.logKRam)
    (hb : logKBytecode widths = inst.base.logKBytecode)
    (hw : Exec.WidthsChecked widths) (hadm : Layout.Admissible widths) :
    ∃ rows : PublicRows (logKRam widths) (logKBytecode widths),
      HEq rows inst.base.pub ∧ rows.final = inst.finalPc.toBitVec ∧
        Constraints.Run.ValidInstance shape.configuration shape.logT widths rows
          inst.base.lowestAddress.toBitVec inst.source := by
  have dims : ExponentRange shape.logT widths := by
    refine ⟨inst.admitted.traceExponent ▸ inst.base.layout.1.trace, ?_, ?_⟩
    · rw [ha]; exact inst.base.layout.1.ram
    · rw [hb]; exact ⟨inst.base.statement.program.dimension.1,
        inst.base.statement.program.dimension.2.trans (by decide)⟩
  have fits : inst.base.lowestAddress.toNat + 8 * 2 ^ logKRam widths ≤ 2 ^ 64 := by
    rw [ha]; exact inst.base.ramFits
  have encoding : Protocol.Configured.RowsEncoded shape.configuration
      inst.base.lowestAddress.toBitVec inst.base.pub := by
    have h := inst.base.statement.program.encoded
    exact ⟨h.invalid, h.kinds, h.registers, h.target, h.window⟩
  have transported : ∃ rows : PublicRows (logKRam widths) (logKBytecode widths),
      HEq rows inst.base.pub ∧ rows.final = inst.finalPc.toBitVec ∧
      Protocol.Configured.RowsEncoded shape.configuration inst.base.lowestAddress.toBitVec rows ∧
      rows.PcRangeFits ∧
      Constraints.Run.ListsProgram shape.configuration inst.source inst.base.lowestAddress.toBitVec rows ∧
      Constraints.Run.ProgramRows shape.configuration inst.source inst.base.lowestAddress.toBitVec rows := by
    rw [ha, hb]
    exact ⟨inst.base.pub, HEq.rfl, congrArg UInt64.toBitVec (baseFields inst).2.1, encoding,
      basePcRange inst, (sourceCoverage inst).2, (sourceCoverage inst).1⟩
  obtain ⟨rows, same, final, encoded, aperture, lists, stored⟩ := transported
  exact ⟨rows, same, final, dims, hw, hadm, encoded, aperture, inst.base.ramAligned, fits,
    sourceAligned inst, lists, stored⟩

/-- The checked layout and the statement agree on the lowest byte address. -/
theorem memoryChecked (inst : Instance shape) :
    inst.base.lowestAddress.toNat = inst.base.statement.memoryLayout.lowestAddress ∧
    ∃ m, inst.base.statement.memoryLayout.canonical = .ok m ∧
      m.words = inst.base.statement.memoryLayout.words := by
  have h := (baseFields inst).2.2.2.2
  unfold checkMemoryBounds at h
  cases hc : inst.base.statement.memoryLayout.canonical <;>
    simp only [hc, Except.mapError, bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at h
  · cases h
  split at h
  · cases h
  split at h
  · cases h
  exact ⟨not_not.mp (by assumption), _, rfl, not_not.mp (by assumption)⟩

open private valid_before_extent code_interval from BinaryJoltQed.Verifier.CodeCoverage.Proof

/-- The extent scan bounds every valid PC, so each of its bytes is in the clipped hull. -/
theorem publicCodeProtected (inst : Instance shape) :
    CodeProtected inst.base.lowestAddress.toBitVec inst.base.pub inst.base.protectedWords := by
  intro k b word hv hb hw
  let program := inst.base.statement.program
  have size : program.rows.flags.size = 2 ^ inst.base.logKBytecode :=
    program.sized.2.2.2.2.2.2.2.2.2
  have he := valid_before_extent program.rows k.val (by rw [size]; exact k.isLt) hv
  have hfit := (basePcRange inst).fits
  have hpc : (inst.base.pub.pc k).toNat = program.pcBase.toNat + 4 * k.val := by
    rw [PublicRows.pc, BitVec.toNat_add, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]
    rfl
  refine code_interval _ _ _ _ inst.base.protectedOf word ((inst.base.pub.pc k).toNat + b) ?_ ?_ ?_
  · change program.pcBase.toNat ≤ _
    omega
  · change _ < program.pcBase.toNat + 4 * program.rows.extent
    omega
  · rw [← (memoryChecked inst).1]
    exact hw

open private merge_fold mask_indicator Covered from BinaryJoltQed.Verifier.CodeCoverage.Ranges

/-- Merging clipped ranges preserves the bound on their right endpoints. -/
private theorem mergedBound (limit : ℕ) (rs acc : List (ℕ × ℕ))
    (hrs : ∀ r ∈ rs, r.2 ≤ limit) (hacc : ∀ r ∈ acc, r.2 ≤ limit) :
    ∀ r ∈ rs.foldl (fun acc r => match acc with
      | c :: cs => if r.1 ≤ c.2 then (c.1, max c.2 r.2) :: cs else r :: acc
      | [] => [r]) acc, r.2 ≤ limit := by
  induction rs generalizing acc with
  | nil => exact hacc
  | cons r rs ih =>
    rw [List.forall_mem_cons] at hrs
    apply ih _ hrs.2
    cases acc with
    | nil => simpa using hrs.1
    | cons c cs =>
      rw [List.forall_mem_cons] at hacc
      simp only
      split <;> simp [hrs, hacc] <;> exact fun _ _ hx => hacc.2 _ hx

/-- The admitted mask is exactly membership in the merged intervals, all within RAM. -/
theorem protectionFacts (inst : Instance shape) :
    (∀ r ∈ inst.base.protectedWords, r.2 ≤ 2 ^ inst.base.logKRam) ∧
    ∀ k : Fin (2 ^ inst.base.logKRam), ProtectedWord inst.base.protectedWords k ↔
      ∃ r ∈ inst.base.protectedWords, r.1 ≤ k.val ∧ k.val < r.2 := by
  have hp := inst.base.protectedOf
  unfold protectedWordsOf at hp
  simp only [bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at hp
  repeat' first | contradiction | split at hp
  injection hp with he
  rw [← he]
  generalize hsorted : List.mergeSort _ _ = rs
  have sorted : rs.Pairwise (fun x y => x.1 ≤ y.1) := by
    rw [← hsorted]
    exact (List.pairwise_mergeSort (le := fun x y : ℕ × ℕ => decide (x.1 ≤ y.1))
      (by simp; intros; omega) (by simp; intros; omega) _).imp (fun h => of_decide_eq_true h)
  have valid : ∀ r ∈ rs, r.1 < r.2 ∧ r.2 ≤ 2 ^ inst.base.logKRam := by
    rw [← hsorted]
    intro r hr
    rw [List.mem_mergeSort] at hr
    obtain ⟨x, _, hx⟩ := List.mem_filterMap.mp hr
    split at hx
    · cases hx; simp only; unfold BaseAdmitted.logKRam; omega
    · cases hx
  constructor
  · simpa only [mergeRanges, List.mem_reverse] using!
      mergedBound _ rs [] (fun r h => (valid r h).2) (by simp)
  intro k
  cases rs with
  | nil => simp [ProtectedWord, Tables.protectedMask, mergeRanges]
  | cons r rs =>
    obtain ⟨hd, hv, _⟩ := merge_fold r.1 (r :: rs) [] sorted (by simp) (by simp) (by simp)
      (fun x h => (valid x h).1.le)
      (Or.inr ⟨r, List.mem_cons_self, le_rfl, (valid r List.mem_cons_self).1⟩)
    classical
    have mask : Tables.protectedMask (R := ZMod 2) (mergeRanges (r :: rs)) k =
        if Covered k.val (mergeRanges (r :: rs)) then 1 else 0 :=
      mask_indicator k _ (List.pairwise_reverse.mpr hd) (by simpa only [mergeRanges, List.mem_reverse] using! hv)
    unfold ProtectedWord
    rw [mask]
    change _ ↔ Covered _ _
    split <;> simp_all only [zero_ne_one, iff_self]

end BinaryJoltQed.Spec
