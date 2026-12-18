import BinaryJoltQed.Cycle.Straddle
import BinaryJoltQed.Cycle.Access.Sound

/-!
# Straddle records for contained and crossing accesses

A straddle record describes an access that crosses the boundary between two
consecutive RAM words. Its kind determines its width even when the destination
is the zero register. Thus agreement rules out records for contained accesses.
At a Zicclsm crossing the required odd count gives a first record.

## Main definitions

* `BytecodeRow.accessWidth` reads the byte count before configuration selects
  the record kind.

## Main results

* `StraddleObligations.records_eq_nil_of_contained` excludes even duplicate pairs.
* `StraddleObligations.head_of_crossing` supplies an authenticated first record.
* `Configured.locate_of_checked_address` bounds the entire machine access.
-/

namespace BinaryJoltQed.Bytecode

/-- The byte width of the row's memory access, if any. Unlike the record kind,
the width is present even for a byte load to the zero register.
`crates/binary-jolt-arith/src/variant.rs::Access` -/
def BytecodeRow.accessWidth (row : BytecodeRow) : Option Nat :=
  row.variant.bind fun variant => variant.line.access.map (·.width)

/-- The crossing bit tests the unconfigured width when misalignment is enabled.
Rows without a data access contribute zero. -/
theorem BytecodeRow.crosses_word_eq (row : BytecodeRow) (config : Configuration) (offset : Nat) :
    row.crossesWord config offset =
      (row.accessWidth.map fun width => config.zicclsm && straddles width offset).getD false := by
  unfold crossesWord accessWidth
  cases row.variant with
  | none => rfl
  | some variant => cases hAccess : variant.line.access <;> simp [hAccess]

/-- A selected kind has the byte width of the underlying row. Requiring a
selector excludes rows without a data access and loads without a record kind. -/
theorem BytecodeRow.width_of_access_kind {row : BytecodeRow} {config : Configuration}
    {kind : AccessKind} (hKind : row.accessKind config = some kind) :
    row.accessWidth = some kind.width := by
  unfold accessKind at hKind
  unfold accessWidth
  revert hKind
  cases row.variant with
  | none => intro hKind; contradiction
  | some variant =>
    simp only [Option.bind_some, Variant.lineFor_eq_withFlags config]
    cases config.zicclsm <;> cases config.ap <;> cases variant <;> intro hKind <;> cases hKind <;> rfl

end BinaryJoltQed.Bytecode

namespace BinaryJoltQed.Rv64i

open BinaryJoltQed.Bytecode StraddleRecord

variable {memorySize : Nat} {config : Configuration} {state : State memorySize}
  {row : BytecodeRow} {base : BaseWords} {parts : SourceParts}
  {records : List StraddleRecord} {cycle width : Nat}

/-- The load row retains the instruction width for every destination. -/
theorem load_access_width (lowestAddress programCounter : Word) (operation : LoadOp)
    (destination baseRegister : Reg) (immediate : BitVec 12) :
    (rowOf lowestAddress programCounter (.load operation destination baseRegister immediate)).accessWidth =
      some operation.width := by
  by_cases hDiscard : destination = 0 <;> cases operation <;>
    simp only [rowOf, BytecodeRow.accessWidth, sourceRow, hDiscard, ↓reduceIte] <;> rfl

/-- The store row retains the instruction width for every source register. -/
theorem store_access_width (lowestAddress programCounter : Word) (operation : StoreOp)
    (source baseRegister : Reg) (immediate : BitVec 12) :
    (rowOf lowestAddress programCounter (.store operation source baseRegister immediate)).accessWidth =
      some operation.width := by
  by_cases hZero : source = 0 <;> cases operation <;>
    simp only [rowOf, BytecodeRow.accessWidth, sourceRow, hZero, ↓reduceIte] <;> rfl

/-- A crossing load has an ordinary kind for a nonzero destination and a discard
kind otherwise. Zicclsm enables discard kinds, and the crossing excludes byte
loads, which have no discard kind. -/
theorem load_kind_of_crossing (hEnabled : config.zicclsm = true) (lowestAddress programCounter : Word)
    (operation : LoadOp) (destination baseRegister : Reg) (immediate : BitVec 12)
    {offset : Nat} (hCross : straddles operation.width offset = true) :
    ∃ kind, (rowOf lowestAddress programCounter (.load operation destination baseRegister immediate)).accessKind
        config = some kind ∧ kind.isStore = false ∧
      (destination = 0 → kind.discards = true) ∧
      (destination ≠ 0 → kind = operation.accessKind) := by
  simp only [straddles, decide_eq_true_eq] at hCross
  by_cases hDiscard : destination = 0
  · cases operation <;> simp only [LoadOp.width] at hCross <;> try omega
    all_goals
      simp only [rowOf, BytecodeRow.accessKind, sourceRow, hDiscard, ↓reduceIte,
        Option.bind_some, Variant.lineFor_eq_withFlags config, hEnabled]
      cases config.ap <;> exact ⟨_, rfl, rfl, fun _ => rfl, fun hNonzero => False.elim (hNonzero rfl)⟩
  · refine ⟨operation.accessKind, ?_, by cases operation <;> rfl,
      fun hZero => (hDiscard hZero).elim, fun _ => rfl⟩
    cases operation <;> simp only [rowOf, BytecodeRow.accessKind, sourceRow, ite_eq_right hDiscard,
      Option.bind_some, Variant.lineFor_eq_withFlags config, hEnabled] <;> cases config.ap <;> rfl

/-- A store row selects the instruction's kind even when storing zero. -/
theorem store_access_kind (config : Configuration) (lowestAddress programCounter : Word)
    (operation : StoreOp) (source baseRegister : Reg) (immediate : BitVec 12) :
    (rowOf lowestAddress programCounter (.store operation source baseRegister immediate)).accessKind config =
      some operation.accessKind := by
  by_cases hZero : source = 0 <;> cases operation <;>
    simp only [rowOf, BytecodeRow.accessKind, sourceRow, hZero, ↓reduceIte, Option.bind_some,
      Variant.lineFor_eq_withFlags config] <;> cases config.zicclsm <;> cases config.ap <;> rfl

/-- A record agreeing with the cycle contains the two consecutive words of
pre-cycle RAM. The index bound forms the row’s first address, and agreement
supplies the bound for its successor. -/
theorem StraddleRecord.Agrees.old_words {record : StraddleRecord}
    (agrees : record.Agrees config state row base parts) (hIndex : parts.ramIndex.toNat < memorySize) :
    record.oldLow = state.ram ⟨parts.ramIndex.toNat, hIndex⟩ ∧
      record.oldHigh = state.nextWord ⟨parts.ramIndex.toNat, hIndex⟩ := by
  have hBase := agrees.baseWord
  have hInside := agrees.inside
  rw [agrees.oldLow, agrees.oldHigh, State.nextWord, dite_eq_left (by dsimp; omega)]
  exact ⟨congrArg state.ram (Fin.ext hBase), congrArg state.ram (Fin.ext (congrArg Nat.succ hBase))⟩

namespace StraddleObligations

/-- A contained access has no matching records. Agreement identifies the width
and offset of every candidate, contradicting the crossing in its flag. This also
applies when the configuration requires alignment. -/
theorem records_eq_nil_of_contained
    (checked : StraddleObligations config state row base parts records cycle)
    (hWidth : row.accessWidth = some width) (hContained : parts.pos.toNat % 8 + width ≤ 8) :
    recordsAt records cycle = [] := by
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro record hMember
  have agrees := checked.agrees record hMember
  have hSize := Option.some.inj ((BytecodeRow.width_of_access_kind agrees.kind).symm.trans hWidth)
  have hCross := record.straddling
  simp only [straddles, decide_eq_true_eq, agrees.offset, hSize] at hCross
  omega

/-- At a Zicclsm crossing the checked count is odd, so the list starts with a
record. Agreement authenticates this record even when the list has duplicates. -/
theorem head_of_crossing (checked : StraddleObligations config state row base parts records cycle)
    (hEnabled : config.zicclsm = true) (hWidth : row.accessWidth = some width)
    (hCross : straddles width (parts.pos.toNat % 8) = true) :
    ∃ record, (recordsAt records cycle).head? = some record ∧
      record.Agrees config state row base parts := by
  cases hRecords : recordsAt records cycle with
  | nil =>
    have hParity := checked.parity
    simp [hRecords, BytecodeRow.crosses_word_eq, hWidth, hEnabled, hCross] at hParity
  | cons record rest => exact ⟨record, rfl, checked.agrees record (by simp [hRecords])⟩

end StraddleObligations

/-- In a window allowing misalignment, the checked address locates the entire
access. The row width and address equation identify the bytes, the index bound
covers the first word, and Zicclsm coverage supplies the second bound at a crossing.
The four machine widths ensure at most two words are needed. -/
theorem Configured.locate_of_checked_address {window : Window memorySize}
    (hWindow : window.zicclsm = true) (hEnabled : config.zicclsm = true)
    (checked : StraddleObligations config state row base parts records cycle)
    (hWidth : row.accessWidth = some width)
    (hSize : width = 1 ∨ width = 2 ∨ width = 4 ∨ width = 8)
    (hIndex : parts.ramIndex.toNat < memorySize) (address : Word)
    (hAddress : Sources.fromParts row base parts window.lowestAddress .RamAddress =
      address - window.lowestAddress) :
    window.locate address width = some (⟨parts.ramIndex.toNat, hIndex⟩, parts.pos.toNat % 8) := by
  have hFit := window.fits
  have hRelative := ramAddress_toNat row base parts window.lowestAddress (by omega)
  rw [hAddress, BitVec.toNat_sub] at hRelative
  have hAddressBound := address.isLt
  have hLowBound := window.lowestAddress.isLt
  apply (locate_spec window address width _ _ hSize).mpr
  refine ⟨?_, Nat.mod_lt _ (by decide), ?_, Or.inl hWindow⟩
  · dsimp only
    omega
  · dsimp only
    by_cases hContained : parts.pos.toNat % 8 + width ≤ 8
    · omega
    obtain ⟨record, _, agrees⟩ := checked.head_of_crossing hEnabled hWidth
      (by simp only [straddles, decide_eq_true_eq]; omega)
    have hInside := agrees.inside
    rw [agrees.baseWord] at hInside
    omega

end BinaryJoltQed.Rv64i
