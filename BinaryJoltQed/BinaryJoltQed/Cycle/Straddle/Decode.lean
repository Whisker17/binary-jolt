import BinaryJoltQed.Cycle.M
import BinaryJoltQed.Cycle.Statements.Zicclsm
import Batteries.Tactic.OpenPrivate

/-!
# Load and store equations with misaligned accesses

An instruction row reads one RAM word. Its load and store forms are XOR sums
of selected bits of the input words. At a crossing the load form copies the
claimed destination value for a nonzero register. The record verifies this
value. The store form leaves the word unchanged so the record supplies both writes.

## Main definitions

* `DecodedRelation` checks the address addition, word outputs and control bits.
* `loadOutput` and `storeInc` evaluate the forms at the selected byte offset.

## Main results

* `load_decoded_zicclsm` and `store_decoded_zicclsm` characterize the equations
  at every offset, including misaligned accesses contained in one word.
-/

namespace BinaryJoltQed.Rv64i.Configured

open BinaryJoltQed.Bytecode
open private loadVariant storeVariant rowOf_load rowOf_store withRdX0_store
  signed_form unsigned_form store_form form_word form_nil xor_left_iff
  from BinaryJoltQed.Cycle.Access.Decode

/-- At a contained offset the configured load form reads and extends a subword.
At a crossing it copies the old destination XOR its increment. The offset bound
selects a table entry in the Zicclsm load forms. -/
private theorem load_form_zicclsm (sources : Sources) (operation : LoadOp)
    (offset : Nat) (hOffset : offset < 8) :
    Form.eval sources ((loadFormZicclsmTable operation.accessKind).getD offset []) =
      if offset + operation.width ≤ 8 then
        operation.extend (sources .RamReadValue >>> (8 * offset))
      else sources .RdPreValue ^^^ sources .Inc := by
  have hCopy : Form.eval sources [⟨.RdPreValue, 0, 0, 64, false⟩, ⟨.Inc, 0, 0, 64, false⟩] =
      sources .RdPreValue ^^^ sources .Inc := by simp [Form.eval, Term.eval]
  cases operation <;> interval_cases offset
  all_goals first
    | exact hCopy
    | exact signed_form sources _ _ (by decide) (by decide)
    | exact unsigned_form sources _ _ (by decide)

/-- XOR with the configured store form writes the subword when it fits and
preserves the old word at a crossing. The offset bound selects a table entry. -/
private theorem store_form_zicclsm (sources : Sources) (operation : StoreOp)
    (offset : Nat) (hOffset : offset < 8) :
    sources .RamReadValue ^^^
      Form.eval sources ((storeFormZicclsmTable operation.accessKind).getD offset []) =
      if offset + operation.width ≤ 8 then
        storeBytes (sources .RamReadValue) (sources .RdPreValue) operation.width offset
      else sources .RamReadValue := by
  cases operation <;> interval_cases offset
  all_goals first
    | exact store_form sources _ _ (by decide)
    | exact BitVec.xor_zero

/-- The load selector determines the destination output and contributes no RAM
increment. The zero register selects a discard variant with zero output.
The configuration enables misaligned forms and ordinary control flow. -/
private theorem load_outputs (config : Configuration) (hLines : config.ZicclsmLines)
    (operation : LoadOp) (destination : Reg) (sources : Sources) :
    let variant := if destination = 0 then withRdX0 (loadVariant operation) else loadVariant operation
    let offset := (sources .Pos).toNat % 8
    loadOutput config variant sources =
      (if destination = 0 then 0 else if offset + operation.width ≤ 8 then
        operation.extend (sources .RamReadValue >>> (8 * offset))
      else sources .RdPreValue ^^^ sources .Inc) ∧
      storeInc config variant sources = 0 := by
  dsimp only
  unfold loadOutput storeInc
  have hOffset : (sources .Pos).toNat % 8 < 8 := Nat.mod_lt _ (by decide)
  generalize (sources .Pos).toNat % 8 = offset at hOffset ⊢
  simp only [Variant.lineFor_eq_withFlags config, loadFormForTable, storeFormForTable,
    hLines.1, hLines.2, ↓reduceIte]
  by_cases hDiscard : destination = 0
  · simp only [hDiscard, ↓reduceIte]
    cases operation <;> interval_cases offset <;> exact ⟨rfl, rfl⟩
  · simp only [ite_eq_right hDiscard]
    constructor
    · have hForm := load_form_zicclsm sources operation offset hOffset
      cases operation <;> exact hForm
    · cases operation <;> interval_cases offset <;> rfl

/-- The store selector contributes no load result and its increment implements
the contained store or vanishes. The configuration selects the misaligned forms. -/
private theorem store_outputs (config : Configuration) (hLines : config.ZicclsmLines)
    (operation : StoreOp) (sources : Sources) :
    let offset := (sources .Pos).toNat % 8
    loadOutput config (storeVariant operation) sources = 0 ∧
      sources .RamReadValue ^^^ storeInc config (storeVariant operation) sources =
        if offset + operation.width ≤ 8 then
          storeBytes (sources .RamReadValue) (sources .RdPreValue) operation.width offset
        else sources .RamReadValue := by
  dsimp only
  unfold loadOutput storeInc
  have hOffset : (sources .Pos).toNat % 8 < 8 := Nat.mod_lt _ (by decide)
  generalize (sources .Pos).toNat % 8 = offset at hOffset ⊢
  simp only [Variant.lineFor_eq_withFlags config, loadFormForTable, storeFormForTable,
    hLines.1, hLines.2, ↓reduceIte]
  constructor
  · cases operation <;> interval_cases offset <;> rfl
  · have hForm := store_form_zicclsm sources operation offset hOffset
    cases operation <;> exact hForm

/-- Under Zicclsm, a load checks the relative address and advances by four.
The destination is zero for a discard, the extended subword for a contained load,
and the claimed register update for a crossing. The configuration removes the
alignment check and excludes expansion rows. -/
theorem load_decoded_zicclsm {config : Configuration} (hLines : config.ZicclsmLines)
    (lowestAddress programCounter : Word) (operation : LoadOp) (destination baseRegister : Reg)
    (immediate : BitVec 12) (base : BaseWords) (parts : SourceParts) :
    let row := rowOf lowestAddress programCounter (.load operation destination baseRegister immediate)
    let offset := parts.pos.toNat % 8
    DecodedRelation config lowestAddress row base parts ↔
      Sources.fromParts row base parts lowestAddress .RamAddress =
        base.rs2Value + (sext immediate - lowestAddress) ∧
      base.rdWriteValue = (if destination = 0 then 0 else if offset + operation.width ≤ 8 then
        operation.extend (base.ramReadValue >>> (8 * offset))
        else base.rdPreValue ^^^ parts.inc) ∧
      base.nextPc = programCounter + 4 := by
  intro row offset
  let variant := if destination = 0 then withRdX0 (loadVariant operation) else loadVariant operation
  have hVariant : row.variant = some variant := by unfold row; rw [rowOf_load]; rfl
  have hNext : row.fallThroughPc = programCounter + 4 := by unfold row; rw [rowOf_load]; rfl
  have hImmediate : row.imm = sext immediate - lowestAddress := by unfold row; rw [rowOf_load]; rfl
  have hStores : stores row = false := rowOf_load_stores ..
  have hShape :
      (variant.lineFor config).rails = .adder [⟨.Rs2Value, 0, 0, 64, false⟩]
        [⟨.Imm, 0, 0, 64, false⟩] [⟨.RamAddress, 0, 0, 64, false⟩] ∧
      (variant.lineFor config).rdExpected = [] ∧
      (variant.lineFor config).nextPcExpected = [⟨.FallThroughPC, 0, 0, 64, false⟩] ∧
      (variant.lineFor config).control = [] ∧ (variant.lineFor config).shift = none ∧
      (variant.lineFor config).branch = none := by
    rw [Variant.lineFor_eq_withFlags, hLines.1, hLines.2]
    unfold variant
    split <;> cases operation <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
  obtain ⟨hRails, hDestination, hFallThrough, hControl, hShift, hBranch⟩ := hShape
  obtain ⟨hLoad, hStore⟩ := load_outputs config hLines operation destination
    (Sources.fromParts row base parts lowestAddress)
  simp only [DecodedRelation, hVariant, BytecodeRow.outputs, hStores, hRails, hDestination,
    hFallThrough, hControl, shiftOutput, branchOutput, straddleOutput_eq_zero, exitOutput,
    hLines.2, hShift, hBranch, RailRelation, form_word, form_nil]
  unfold variant
  rw [hLoad, hStore]
  simp [Adder.rows_iff, Sources.fromParts, hNext, hImmediate, offset]

/-- Under Zicclsm, a store checks the relative address, preserves the source register
and advances by four. XOR with the native increment performs a contained store and
leaves the first word intact at a crossing. The configuration selects these forms
without an alignment check. -/
theorem store_decoded_zicclsm {config : Configuration} (hLines : config.ZicclsmLines)
    (lowestAddress programCounter : Word) (operation : StoreOp) (source baseRegister : Reg)
    (immediate : BitVec 12) (base : BaseWords) (parts : SourceParts) :
    let row := rowOf lowestAddress programCounter (.store operation source baseRegister immediate)
    let offset := parts.pos.toNat % 8
    DecodedRelation config lowestAddress row base parts ↔
      Sources.fromParts row base parts lowestAddress .RamAddress =
        base.rs2Value + (sext immediate - lowestAddress) ∧
      base.rdWriteValue = base.rdPreValue ∧
      base.ramReadValue ^^^ parts.inc = (if offset + operation.width ≤ 8 then
        storeBytes base.ramReadValue base.rdPreValue operation.width offset
        else base.ramReadValue) ∧ base.nextPc = programCounter + 4 := by
  intro row offset
  have hVariant : row.variant = some (storeVariant operation) := by
    unfold row
    rw [rowOf_store]
    simp only [sourceRow, withRdX0_store, ite_self]
  have hNext : row.fallThroughPc = programCounter + 4 := by unfold row; rw [rowOf_store]; rfl
  have hImmediate : row.imm = sext immediate - lowestAddress := by unfold row; rw [rowOf_store]; rfl
  have hStores : stores row = true := rowOf_store_stores ..
  have hShape : (storeVariant operation).lineFor config =
      { rails := .adder [⟨.Rs2Value, 0, 0, 64, false⟩] [⟨.Imm, 0, 0, 64, false⟩]
          [⟨.RamAddress, 0, 0, 64, false⟩]
        rdExpected := [⟨.RdPreValue, 0, 0, 64, false⟩]
        nextPcExpected := [⟨.FallThroughPC, 0, 0, 64, false⟩]
        control := [], shift := none, access := some ⟨operation.width, some operation.accessKind⟩
        branch := none } := by
    rw [Variant.lineFor_eq_withFlags, hLines.1, hLines.2]
    cases operation <;> rfl
  obtain ⟨hLoad, hStore⟩ := store_outputs config hLines operation
    (Sources.fromParts row base parts lowestAddress)
  have hPosition : (Sources.fromParts row base parts lowestAddress .Pos).toNat % 8 = offset := by
    simp [Sources.fromParts, offset]
  rw [hPosition] at hStore
  simp only [Sources.fromParts] at hStore
  rw [← hStore, xor_left_iff]
  simp only [DecodedRelation, hVariant, BytecodeRow.outputs, hStores, hShape, hLoad,
    shiftOutput, branchOutput, straddleOutput_eq_zero, exitOutput, hLines.2, RailRelation, form_word]
  simp [Adder.rows_iff, Sources.fromParts, hNext, hImmediate, Form.eval]

end BinaryJoltQed.Rv64i.Configured
