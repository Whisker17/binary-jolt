import BinaryJoltQed.Cycle.Straddle.Access

/-!
# Witnesses for an access at a known address

The machine location supplies the word index and byte offset. A contained
access needs no records. At a crossing one record supplies both old words,
and the instruction row leaves RAM unchanged.

## Main definitions

* `accessParts` encodes the location and the register or RAM increment.
* `StraddleRecord.KeepsProtected` requires zero increments at protected words.

## Main results

* `access_parts_of_location` proves that encoding preserves the address.
* `records_of_location` constructs a checked list with at most one record.
* `keeps_protected_of_single_update` derives protection from the machine update.
-/

namespace BinaryJoltQed.Rv64i.Configured

open BinaryJoltQed.Bytecode StraddleRecord

variable {memorySize : Nat} {config : Configuration} {state : State memorySize}
  {window : Window memorySize} {row : BytecodeRow} {base : BaseWords} {parts : SourceParts}
  {width offset : Nat} {first : Fin memorySize} {address : Word}

/-- The machine location encodes a bounded index and a position below eight,
and their decoded relative address equals the effective address minus the
window base. The supported width lets us use the machine's location law.
Neither the increment nor the other source words affect the address. -/
theorem access_parts_of_location (hSize : width = 1 ∨ width = 2 ∨ width = 4 ∨ width = 8)
    (hLocate : window.locate address width = some (first, offset))
    (increment : Word) (row : BytecodeRow) (base : BaseWords) :
    let parts := accessParts increment first.val offset
    parts.ramIndex.toNat = first.val ∧ parts.pos.toNat % 8 = offset ∧ parts.pos.toNat < 64 ∧
      Sources.fromParts row base parts window.lowestAddress .RamAddress =
        address - window.lowestAddress := by
  intro parts
  obtain ⟨hAddress, hOffset, _, _⟩ := (locate_spec window address width first offset hSize).mp hLocate
  have hFit := window.fits
  have hIndex : parts.ramIndex.toNat = first.val := by
    simp only [parts, accessParts, BitVec.toNat_ofNat]; omega
  have hPosition : parts.pos.toNat = offset := by
    simp only [parts, accessParts, BitVec.toNat_ofNat]; omega
  refine ⟨hIndex, by omega, by omega, ?_⟩
  apply BitVec.eq_of_toNat_eq
  rw [ramAddress_toNat _ _ _ _ (by omega), hIndex, hPosition, BitVec.toNat_sub]
  have hBound := address.isLt
  omega

/-- At a located crossing the second word exists. The location bounds the
last byte, and the crossing puts it strictly beyond the first word. -/
private theorem second_word_inside (hLocate : window.locate address width = some (first, offset))
    (hCross : straddles width offset = true) : first.val + 1 < memorySize := by
  dsimp only [Window.locate] at hLocate
  split at hLocate
  · rename_i hBounds
    simp only [Option.some.injEq, Prod.mk.injEq, Fin.ext_iff] at hLocate
    simp only [straddles, decide_eq_true_eq] at hCross
    omega
  · contradiction

/-- A located access has a checked record list with at most one entry. The
index, offset and width identify the same access as the row. At a crossing
Zicclsm sets the parity bit, and the supplied selector and load equation bind
the result. The store source is copied directly from the old register value.
The list is chosen before any protected set. -/
theorem records_of_location (hEnabled : config.zicclsm = true) (state : State memorySize)
    (cycle : Nat) (hLocate : window.locate address width = some (first, offset))
    (hWidth : row.accessWidth = some width) (hIndex : parts.ramIndex.toNat = first.val)
    (hOffset : parts.pos.toNat % 8 = offset)
    (hSelector : straddles width offset = true →
      ∃ kind, row.accessKind config = some kind ∧
        ∀ record : StraddleRecord, record.kind = kind → record.offset = offset →
          record.oldLow = state.ram first → record.oldHigh = state.nextWord first →
          kind.isStore = false → record.loadResult = base.rdPreValue ^^^ parts.inc) :
    ∃ records, StraddleObligations config state row base parts records cycle ∧
      records.length ≤ 1 ∧
      ∀ record ∈ recordsAt records cycle, (recordsAt records cycle).head? = some record ∧
        straddles width offset = true := by
  cases hCross : straddles width offset with
  | false =>
    refine ⟨[], ⟨?_, by simp [recordsAt]⟩, by decide, by simp [recordsAt]⟩
    simp [recordsAt, BytecodeRow.crosses_word_eq, hWidth, hOffset, hCross]
  | true =>
    obtain ⟨kind, hKind, hResult⟩ := hSelector hCross
    have hInside := second_word_inside hLocate hCross
    have hSize := Option.some.inj ((BytecodeRow.width_of_access_kind hKind).symm.trans hWidth)
    let record : StraddleRecord :=
      { cycle, kind, offset, straddling := by rw [hSize]; exact hCross
        baseWord := first.val, oldLow := state.ram first, oldHigh := state.nextWord first
        source := base.rdPreValue }
    have hRecords : recordsAt [record] cycle = [record] := by simp [recordsAt, record]
    have agrees : record.Agrees config state row base parts :=
      { kind := hKind, baseWord := hIndex.symm, offset := hOffset.symm, inside := hInside
        oldLow := rfl, oldHigh := by simp [record, State.nextWord, hInside]
        source := fun _ => rfl, result := hResult record rfl rfl rfl rfl }
    refine ⟨[record], ⟨?_, ?_⟩, by simp, ?_⟩
    · simp [hRecords, BytecodeRow.crosses_word_eq, hWidth, hOffset, hEnabled, hCross]
    · simpa only [hRecords, List.mem_singleton, forall_eq] using agrees
    · simp [hRecords]

/-- If one record supplies the entire RAM update, preserving a protected word
forces the corresponding increment to vanish. The address premise in
`KeepsProtected` identifies which of the two increments applies. -/
theorem keeps_protected_of_single_update (record : StraddleRecord)
    (ram : Fin memorySize → Word) (isProtected : Fin memorySize → Prop)
    (hPreserved : ∀ index, isProtected index → record.applyIncrements ram index = ram index) :
    record.KeepsProtected isProtected := by
  intro lane index hIndex hProtected
  have hUpdate := congrArg (ram index ^^^ ·) (hPreserved index hProtected)
  fin_cases lane <;> simp [applyIncrements, hIndex] at hUpdate ⊢ <;> exact hUpdate

end BinaryJoltQed.Rv64i.Configured
