import BinaryJoltQed.Cycle.Straddle.Records
import BinaryJoltQed.Cycle.M

/-!
# Cycles that need no straddle record

Without a data access, enabling misalignment leaves the row equations unchanged.
With the base alignment checks, a data access is always contained in one word.

## Main definitions

* `BytecodeRow.accessWidth` distinguishes access rows from all other rows.
* `Configuration.BaseLines` requires alignment and excludes expansion rows.

## Main results

* `lane_words_of_no_access` transports the RV64I lane equations.
* `records_eq_nil_of_no_access` and `records_eq_nil_of_base_access` rule out
  records in the two cases above.
-/

namespace BinaryJoltQed.Rv64i.Configured

open BinaryJoltQed.Bytecode StraddleRecord

variable {memorySize : Nat} {config : Configuration} {row : BytecodeRow}
  {state : State memorySize} {base : BaseWords} {parts : SourceParts}
  {records : List StraddleRecord} {cycle : Nat}

/-- A successfully lowered instruction other than a load or store has no memory
width. Lowering also covers multiplication and division rows with a mode. -/
theorem access_width_eq_none_of_lower_of_no_access {lowestAddress programCounter : Word} {instr : Instr}
    (hLower : lower config lowestAddress programCounter instr = some row)
    (hNoAccess : instr.isAccess = false) : row.accessWidth = none := by
  unfold lower at hLower
  split at hLower
  · contradiction
  rename_i hEnabled
  cases instr <;> try contradiction
  case' opImm operation _ _ _ => cases operation
  case' shiftImm operation _ _ _ => cases operation
  case' shiftImmW operation _ _ _ => cases operation
  case' op operation _ _ _ => cases operation
  case' opW operation _ _ _ => cases operation
  case' branch operation _ _ _ => cases operation
  all_goals
    cases hLower
    simp only [BytecodeRow.accessWidth, rowOf, sourceRow]
    first | rfl | split <;> rfl

/-- An instruction without a data access cannot have a matching record. Agreement
would give the row the width of the record's selected kind. -/
theorem records_eq_nil_of_no_access (hWidth : row.accessWidth = none)
    (checked : StraddleObligations config state row base parts records cycle) :
    recordsAt records cycle = [] := by
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro record hMember
  have hSome := BytecodeRow.width_of_access_kind (checked.agrees record hMember).kind
  rw [hWidth] at hSome
  contradiction

/-- For a variant with no data access, only expansion rows can change its line.
Excluding them keeps the ordinary indirect jump checks. -/
private theorem line_of_no_access (hOrdinary : config.ap = false)
    (variant : Variant) (hNoAccess : variant.line.access = none) :
    variant.lineFor config = variant.lineFor .rv64i := by
  rw [Variant.lineFor_eq_withFlags, hOrdinary]
  cases config.zicclsm <;> cases variant <;> first | rfl | contradiction

/-- A row without a memory width has the RV64I lane words when expansion rows
are disabled. The width hypothesis removes the configured load and store forms. -/
theorem lane_words_of_no_access (hOrdinary : config.ap = false) (hWidth : row.accessWidth = none)
    (lowestAddress : Word) (base : BaseWords) (parts : SourceParts) :
    laneWords config lowestAddress row base parts = Rv64i.laneWords lowestAddress row base parts := by
  unfold BytecodeRow.accessWidth at hWidth
  unfold Rv64i.laneWords laneWords
  cases hVariant : row.variant with
  | none => rfl
  | some variant =>
    have hNoAccess : variant.line.access = none := by simpa [hVariant] using hWidth
    have hLine := line_of_no_access hOrdinary variant hNoAccess
    have hBase : Configuration.rv64i.ap = false := rfl
    simp only [BytecodeRow.outputs, hVariant, loadOutput, storeInc, shiftOutput,
      branchOutput, exitOutput, straddleOutput_eq_zero, hLine, hOrdinary, hBase,
      Variant.lineFor_no_access _ _ hNoAccess]
    rfl

/-- A base access row has no matching records. Its decoded equations enforce
alignment, which puts all bytes in the first word. Record agreement then rules
out a crossing even though the parity check alone allows pairs of records. -/
theorem records_eq_nil_of_base_access (hLines : config.BaseLines)
    (lowestAddress programCounter : Word) (instr : Instr) (hAccess : instr.isAccess = true)
    (hDecoded : DecodedRelation config lowestAddress (rowOf lowestAddress programCounter instr)
      base parts)
    (checked : StraddleObligations config state (rowOf lowestAddress programCounter instr)
      base parts records cycle) : recordsAt records cycle = [] := by
  rw [decodedRelation_of_baseLines hLines] at hDecoded
  cases instr with
  | load operation destination baseRegister immediate =>
    obtain ⟨_, _, _, hAligned⟩ := (load_decoded _ _ _ _ _ _ _ _).mp hDecoded
    exact checked.records_eq_nil_of_contained (load_access_width ..)
      (aligned_access_contained (Nat.mod_lt _ (by decide))
        (by cases operation <;> simp [LoadOp.width]) hAligned)
  | store operation source baseRegister immediate =>
    obtain ⟨_, _, _, _, hAligned⟩ := (store_decoded _ _ _ _ _ _ _ _).mp hDecoded
    exact checked.records_eq_nil_of_contained (store_access_width ..)
      (aligned_access_contained (Nat.mod_lt _ (by decide))
        (by cases operation <;> simp [StoreOp.width]) hAligned)
  | _ => contradiction

end BinaryJoltQed.Rv64i.Configured
