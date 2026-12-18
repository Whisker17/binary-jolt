import BinaryJoltQed.Cycle.Straddle.Witness

/-!
# Complete cycles for misaligned accesses

For a successful load we use the actual destination value, including zero for
a discarded result. For a store we use the one-word XOR difference when the
access fits and zero when it crosses. Both constructions work for either
alignment policy of the machine.

## Main definitions

* `accessBase` supplies the authenticated reads and the fall-through address.
* `accessParts` supplies the index, offset and native increment.

## Main results

* `load_witness` and `store_witness` construct witnesses that respect every
  protected set preserved by the step.
-/

namespace BinaryJoltQed.Rv64i.Configured

open BinaryJoltQed.Bytecode StraddleRecord

variable {memorySize : Nat} {config : Configuration} {program : Program}
  {window : Window memorySize} {state successor : State memorySize}
  {first : Fin memorySize} {offset : Nat}

/-- The access words authenticate the routed registers and the located RAM word.
The encoded index and position bounds justify the reads, the write equation
ties the increment to the destination, and the program must list the next
instruction. -/
private theorem access_obligations (row : BytecodeRow) (value : Word) (parts : SourceParts)
    (hIndex : parts.ramIndex.toNat = first.val) (hPosition : parts.pos.toNat < 64)
    (hWrite : value = state.read (row.rd.setWidth 5) ^^^ (if stores row then 0 else parts.inc))
    (hListed : (program (state.pc + 4)).isSome) :
    Obligations program window state row (accessBase state row value first) parts := by
  refine ⟨rfl, rfl, rfl, hWrite, hIndex.symm ▸ first.isLt, ?_, hListed, hPosition⟩
  exact congrArg state.ram (Fin.ext hIndex.symm)

/-- A successful located load has a checked cycle at any cycle index. Execution
identifies the successor and the listed address validates the next fetch. The
location fixes the bytes. Zicclsm supplies a load form at each offset and a
discard kind for a two-, four- or eight-byte load to the zero register. A byte
load cannot cross a word boundary and needs no record kind. Load records have
zero increments for every protected set. -/
theorem load_witness (hLines : config.ZicclsmLines) (operation : LoadOp)
    (destination baseRegister : Reg) (immediate : BitVec 12)
    (hExec : exec window (.load operation destination baseRegister immediate) state = some successor)
    (hListed : (program successor.pc).isSome)
    (hLocate : window.locate (state.read baseRegister + sext immediate) operation.width =
      some (first, offset)) (cycle : Nat) :
    let row := rowOf window.lowestAddress state.pc (.load operation destination baseRegister immediate)
    ∃ base parts records, ∃ authenticated : Obligations program window state row base parts,
      Lane.CycleRelation (laneWords config window.lowestAddress row base parts) ∧
      StraddleObligations config state row base parts records cycle ∧
      (∀ isProtected : Fin memorySize → Prop, ∀ record ∈ recordsAt records cycle,
        record.KeepsProtected isProtected) ∧
      postWithRecord state row base parts authenticated.ramIndex
        (recordsAt records cycle).head? = successor := by
  intro row
  let value : Word := if destination = 0 then 0 else
    operation.extend (state.loadAt first offset operation.width)
  let base := accessBase state row value first
  let parts := accessParts (base.rdPreValue ^^^ value) first.val offset
  have hSize : operation.width = 1 ∨ operation.width = 2 ∨
      operation.width = 4 ∨ operation.width = 8 := by cases operation <;> simp [LoadOp.width]
  obtain ⟨hIndex, hOffset, hPosition, hAddress⟩ :=
    access_parts_of_location hSize hLocate (base.rdPreValue ^^^ value) row base
  have hNext : successor.pc = state.pc + 4 := by
    simp only [exec, hLocate, Option.bind_eq_bind, Option.bind_some, Option.some.injEq] at hExec
    rw [← hExec]
    rfl
  have hValue : base.rdPreValue ^^^ parts.inc = value := xor_cancel_left _ _
  have authenticated : Obligations program window state row base parts := by
    apply access_obligations row value parts hIndex hPosition _ (by rw [← hNext]; exact hListed)
    rw [show stores row = false from rowOf_load_stores ..]
    exact hValue.symm
  have hDecoded : DecodedRelation config window.lowestAddress row base parts := by
    apply (load_decoded_zicclsm hLines _ _ _ _ _ _ _ _).mpr
    refine ⟨hAddress.trans ?_, ?_, rfl⟩
    · rw [add_sub_lowestAddress]
      simp [base, accessBase, row]
    · change value = _
      rw [show parts.pos.toNat % 8 = offset from hOffset, hValue]
      by_cases hDiscard : destination = 0#5 <;> by_cases hContained : offset + operation.width ≤ 8 <;>
        simp [value, State.loadAt, hDiscard, hContained, base, accessBase]
  obtain ⟨records, checked, _, hMemberFacts⟩ := records_of_location hLines.1 state cycle hLocate
    (load_access_width window.lowestAddress state.pc operation destination baseRegister immediate)
    (parts := parts) (base := base) hIndex hOffset (by
      intro hCross
      obtain ⟨kind, hKind, _, hDiscard, hOrdinary⟩ :=
        load_kind_of_crossing hLines.1 window.lowestAddress state.pc operation destination baseRegister
          immediate hCross
      refine ⟨kind, hKind, ?_⟩
      intro record hSelected hPosition hLow hHigh _
      rw [hValue]
      by_cases hZero : destination = 0
      · rw [loadResult, hSelected, ite_eq_left (hDiscard hZero)]
        exact (ite_eq_left hZero).symm
      · rw [load_result_eq_of_kind state first offset operation record
          (hSelected.trans (hOrdinary hZero)) hPosition hLow hHigh]
        exact (ite_eq_right hZero).symm)
  refine ⟨base, parts, records, authenticated, (laneWords_relation _ _ _ _ _ authenticated.pos).mpr
    hDecoded, checked, ?_, ?_⟩
  · intro isProtected record hMember lane index _ _
    obtain ⟨kind, hKind, hLoad, _, _⟩ := load_kind_of_crossing hLines.1 window.lowestAddress
      state.pc operation destination baseRegister immediate (hMemberFacts record hMember).2
    have hSelected := Option.some.inj ((checked.agrees record hMember).kind.symm.trans hKind)
    simp [increment, hSelected, hLoad]
  · have hChecked := exec_of_checked_load hLines operation destination baseRegister immediate
      authenticated hDecoded checked (by
        rw [hLocate, show parts.pos.toNat % 8 = offset from hOffset,
          show (⟨parts.ramIndex.toNat, authenticated.ramIndex⟩ : Fin memorySize) = first from
            Fin.ext hIndex])
    exact Option.some.inj (hChecked.symm.trans hExec)

/-- A successful located store has a checked cycle at any cycle index. The
location fixes the source bytes' positions and the Zicclsm forms assign the
writes to the instruction or to one record. The listed successor validates
the next fetch. Execution identifies the resulting RAM, so preservation of
any protected set forces zero record increments on that set. -/
theorem store_witness (hLines : config.ZicclsmLines) (operation : StoreOp)
    (source baseRegister : Reg) (immediate : BitVec 12)
    (hExec : exec window (.store operation source baseRegister immediate) state = some successor)
    (hListed : (program successor.pc).isSome)
    (hLocate : window.locate (state.read baseRegister + sext immediate) operation.width =
      some (first, offset)) (cycle : Nat) :
    let row := rowOf window.lowestAddress state.pc (.store operation source baseRegister immediate)
    ∃ base parts records, ∃ authenticated : Obligations program window state row base parts,
      Lane.CycleRelation (laneWords config window.lowestAddress row base parts) ∧
      StraddleObligations config state row base parts records cycle ∧
      (∀ isProtected : Fin memorySize → Prop,
        (∀ index, isProtected index → successor.ram index = state.ram index) →
        ∀ record ∈ recordsAt records cycle, record.KeepsProtected isProtected) ∧
      postWithRecord state row base parts authenticated.ramIndex
        (recordsAt records cycle).head? = successor := by
  intro row
  let base := accessBase state row (state.read source) first
  let updated := if offset + operation.width ≤ 8 then
      storeBytes (state.ram first) (state.read source) operation.width offset
    else state.ram first
  let parts := accessParts (state.ram first ^^^ updated) first.val offset
  have hSize : operation.width = 1 ∨ operation.width = 2 ∨
      operation.width = 4 ∨ operation.width = 8 := by cases operation <;> simp [StoreOp.width]
  obtain ⟨hIndex, hOffset, hPosition, hAddress⟩ :=
    access_parts_of_location hSize hLocate (state.ram first ^^^ updated) row base
  have hNext : successor.pc = state.pc + 4 := by
    simp only [exec, hLocate, Option.bind_eq_bind, Option.bind_some] at hExec
    split at hExec <;> cases hExec <;> rfl
  have authenticated : Obligations program window state row base parts := by
    apply access_obligations row (state.read source) parts hIndex hPosition _
      (by rw [← hNext]; exact hListed)
    simp [row]
  have hUpdate : base.ramReadValue ^^^ parts.inc = updated := xor_cancel_left (state.ram first) updated
  have hDecoded : DecodedRelation config window.lowestAddress row base parts := by
    apply (store_decoded_zicclsm hLines _ _ _ _ _ _ _ _).mpr
    refine ⟨hAddress.trans ?_, ?_, ?_, rfl⟩
    · rw [add_sub_lowestAddress]
      simp [base, accessBase, row]
    · simp [base, accessBase, row]
    · rw [show parts.pos.toNat % 8 = offset from hOffset, hUpdate]
      simp [base, accessBase, row, updated]
  obtain ⟨records, checked, _, hMemberFacts⟩ := records_of_location hLines.1 state cycle hLocate
    (store_access_width window.lowestAddress state.pc operation source baseRegister immediate)
    (parts := parts) (base := base) hIndex hOffset (by
      intro _
      refine ⟨operation.accessKind, store_access_kind .., ?_⟩
      intro record _ _ _ _ hLoad
      cases operation <;> contradiction)
  have hFirst : (⟨parts.ramIndex.toNat, authenticated.ramIndex⟩ : Fin memorySize) = first :=
    Fin.ext hIndex
  have hChecked := exec_of_checked_store hLines operation source baseRegister immediate
    authenticated hDecoded checked (by rw [hLocate, show parts.pos.toNat % 8 = offset from hOffset, hFirst])
  have hPost := Option.some.inj (hChecked.symm.trans hExec)
  refine ⟨base, parts, records, authenticated, (laneWords_relation _ _ _ _ _ authenticated.pos).mpr
    hDecoded, checked, ?_, hPost⟩
  intro isProtected hPreserved record hMember
  obtain ⟨hHead, hCross⟩ := hMemberFacts record hMember
  have hUnchanged : updated = state.ram first := by
    simp only [straddles, decide_eq_true_eq] at hCross
    exact ite_eq_right (Nat.not_le.mpr hCross.2)
  have hRam : successor.ram = record.applyIncrements state.ram := by
    rw [← hPost, hHead]
    simp only [postWithRecord, native_store_update operation source baseRegister immediate authenticated rfl,
      hUpdate, hFirst, hUnchanged, Function.update_eq_self]
  rw [hRam] at hPreserved
  exact keeps_protected_of_single_update record state.ram isProtected hPreserved

end BinaryJoltQed.Rv64i.Configured
