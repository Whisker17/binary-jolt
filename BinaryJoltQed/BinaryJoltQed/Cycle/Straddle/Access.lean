import BinaryJoltQed.Cycle.Straddle.Decode
import BinaryJoltQed.Cycle.Straddle.Execution
import BinaryJoltQed.Cycle.Straddle.Records

/-!
# Execution of a checked access

The address equation and the record bounds locate the access. Once located, a
contained access uses the ordinary instruction update. A crossing takes the load
value or both store increments from the first record naming the cycle.

## Main definitions

* `postWithRecord` applies the selected record after the instruction row.

## Main results

* `exec_of_checked_load` and `exec_of_checked_store` identify the checked
  update with execution in either window policy given the location.
* `exec_of_checked_access` derives the location in a window allowing misalignment.
-/

namespace BinaryJoltQed.Rv64i.Configured

open BinaryJoltQed.Bytecode StraddleRecord

variable {memorySize : Nat} {program : Program} {window : Window memorySize}
  {config : Configuration} {state : State memorySize} {base : BaseWords}
  {parts : SourceParts} {records : List StraddleRecord} {cycle : Nat}

/-- A checked load writes the machine value and preserves RAM. The location
certifies the address under the window policy. Authentication supplies the old
word and the destination update, the Zicclsm equations fix the contained result
and successor, and record agreement fixes a crossing result or a discard. -/
theorem exec_of_checked_load (hLines : config.ZicclsmLines) (operation : LoadOp)
    (destination baseRegister : Reg) (immediate : BitVec 12)
    (authenticated : Obligations program window state
      (rowOf window.lowestAddress state.pc (.load operation destination baseRegister immediate)) base parts)
    (hDecoded : DecodedRelation config window.lowestAddress
      (rowOf window.lowestAddress state.pc (.load operation destination baseRegister immediate)) base parts)
    (checked : StraddleObligations config state
      (rowOf window.lowestAddress state.pc (.load operation destination baseRegister immediate))
      base parts records cycle)
    (hLocate : window.locate (state.read baseRegister + sext immediate) operation.width =
      some (⟨parts.ramIndex.toNat, authenticated.ramIndex⟩, parts.pos.toNat % 8)) :
    exec window (.load operation destination baseRegister immediate) state =
      some (postWithRecord state
        (rowOf window.lowestAddress state.pc (.load operation destination baseRegister immediate))
        base parts authenticated.ramIndex (recordsAt records cycle).head?) := by
  obtain ⟨_, hWrite, hNext⟩ := (load_decoded_zicclsm hLines _ _ _ _ _ _ _ _).mp hDecoded
  have hWidth := load_access_width window.lowestAddress state.pc operation destination baseRegister immediate
  by_cases hContained : parts.pos.toNat % 8 + operation.width ≤ 8
  · rw [checked.records_eq_nil_of_contained hWidth hContained]
    by_cases hDiscard : destination = 0#5 <;>
      simp [exec, hLocate, State.loadAt, hContained, postWithRecord, post, write_set_pc,
        State.next, hNext, hWrite, hDiscard, authenticated.ramRead]
  have hCross : straddles operation.width (parts.pos.toNat % 8) = true := by
    simp only [straddles, decide_eq_true_eq]; omega
  obtain ⟨record, hHead, agrees⟩ := checked.head_of_crossing hLines.1 hWidth hCross
  obtain ⟨kind, hKind, hLoad, _, hOrdinary⟩ :=
    load_kind_of_crossing hLines.1 window.lowestAddress state.pc operation destination baseRegister immediate hCross
  cases Option.some.inj (agrees.kind.symm.trans hKind)
  have hRam (ram : Fin memorySize → Word) : record.applyIncrements ram = ram := by
    funext index
    simp [applyIncrements, increment, hLoad]
  have hResult := agrees.result hLoad
  have hValue := authenticated.rdWrite
  simp only [rowOf_load_stores, Bool.false_eq_true, ↓reduceIte, ← hResult] at hValue
  rw [hHead]
  simp only [postWithRecord, post, rowOf_load_stores, Bool.false_eq_true, ↓reduceIte,
    rowOf_load_rd, hRam, write_set_pc, hValue, hNext]
  by_cases hDiscard : destination = 0
  · simp [exec, hLocate, State.next, hDiscard]
  · obtain ⟨hLow, hHigh⟩ := agrees.old_words authenticated.ramIndex
    exact exec_of_straddle_load window state operation destination baseRegister immediate _ _
      hLocate record (hOrdinary hDiscard) agrees.offset hLow hHigh

/-- Before applying a record, a store preserves every register and XORs the
instruction increment into the first RAM word. Authentication identifies the
old source and RAM word. The successor equation advances execution by four. -/
theorem native_store_update (operation : StoreOp) (source baseRegister : Reg) (immediate : BitVec 12)
    (authenticated : Obligations program window state
      (rowOf window.lowestAddress state.pc (.store operation source baseRegister immediate)) base parts)
    (hNext : base.nextPc = state.pc + 4) :
    post state (rowOf window.lowestAddress state.pc (.store operation source baseRegister immediate))
      base parts authenticated.ramIndex =
      { state with
        pc := state.pc + 4
        ram := Function.update state.ram
          ⟨parts.ramIndex.toNat, authenticated.ramIndex⟩ (base.ramReadValue ^^^ parts.inc) } := by
  have hWrite := authenticated.rdWrite
  simp [authenticated.rdPre] at hWrite
  simp only [post, rowOf_store_stores, ↓reduceIte, rowOf_store_rd, hNext, hWrite,
    write_set_pc, write_read_self]

/-- A checked store writes exactly the machine bytes. The location validates
the address. Authentication identifies the old word and source, and the
Zicclsm equations determine the native update and successor. A crossing uses
the agreeing record for both writes. -/
theorem exec_of_checked_store (hLines : config.ZicclsmLines) (operation : StoreOp)
    (source baseRegister : Reg) (immediate : BitVec 12)
    (authenticated : Obligations program window state
      (rowOf window.lowestAddress state.pc (.store operation source baseRegister immediate)) base parts)
    (hDecoded : DecodedRelation config window.lowestAddress
      (rowOf window.lowestAddress state.pc (.store operation source baseRegister immediate)) base parts)
    (checked : StraddleObligations config state
      (rowOf window.lowestAddress state.pc (.store operation source baseRegister immediate))
      base parts records cycle)
    (hLocate : window.locate (state.read baseRegister + sext immediate) operation.width =
      some (⟨parts.ramIndex.toNat, authenticated.ramIndex⟩, parts.pos.toNat % 8)) :
    exec window (.store operation source baseRegister immediate) state =
      some (postWithRecord state
        (rowOf window.lowestAddress state.pc (.store operation source baseRegister immediate))
        base parts authenticated.ramIndex (recordsAt records cycle).head?) := by
  obtain ⟨_, _, hUpdate, hNext⟩ := (store_decoded_zicclsm hLines _ _ _ _ _ _ _ _).mp hDecoded
  have hWidth := store_access_width window.lowestAddress state.pc operation source baseRegister immediate
  have hSource : base.rdPreValue = state.read source := by rw [authenticated.rdPre, rowOf_store_rd]
  unfold postWithRecord
  rw [native_store_update operation source baseRegister immediate authenticated hNext, hUpdate]
  by_cases hContained : parts.pos.toNat % 8 + operation.width ≤ 8
  · rw [checked.records_eq_nil_of_contained hWidth hContained]
    simp only [exec, hLocate, Option.bind_eq_bind, Option.bind_some, hContained, ↓reduceIte,
      List.head?_nil, hSource, authenticated.ramRead, Option.some.injEq]
    congr 1
    funext index
    simp only [Function.update_apply]
  obtain ⟨record, hHead, agrees⟩ := checked.head_of_crossing hLines.1 hWidth
    (by simp only [straddles, decide_eq_true_eq]; omega)
  have hKind := Option.some.inj (agrees.kind.symm.trans
    (store_access_kind config window.lowestAddress state.pc operation source baseRegister immediate))
  have hStore : record.kind.isStore = true := by rw [hKind]; cases operation <;> rfl
  obtain ⟨hLow, hHigh⟩ := agrees.old_words authenticated.ramIndex
  simp only [hHead, ite_eq_right hContained, authenticated.ramRead, Function.update_eq_self]
  exact exec_of_straddle_store window state operation source baseRegister immediate _ _ hLocate
    record hKind agrees.offset agrees.baseWord hLow hHigh ((agrees.source hStore).trans hSource)

/-- A checked load or store executes to the combined instruction and record
update. The access premise selects these two instruction classes. The Zicclsm
equations constrain the address, outputs and next program counter but omit
alignment, so the window must allow misalignment. Authentication bounds the
first word and supplies the reads. At a crossing, parity supplies a record and
agreement bounds the second word and ties the record to the cycle. -/
theorem exec_of_checked_access (hLines : config.ZicclsmLines) (hWindow : window.zicclsm = true)
    (instr : Instr) (hAccess : instr.isAccess = true)
    (authenticated : Obligations program window state (rowOf window.lowestAddress state.pc instr)
      base parts)
    (hDecoded : DecodedRelation config window.lowestAddress
      (rowOf window.lowestAddress state.pc instr) base parts)
    (checked : StraddleObligations config state (rowOf window.lowestAddress state.pc instr)
      base parts records cycle) :
    exec window instr state = some (postWithRecord state (rowOf window.lowestAddress state.pc instr)
      base parts authenticated.ramIndex (recordsAt records cycle).head?) := by
  cases instr with
  | load operation destination baseRegister immediate =>
    have hAddress := ((load_decoded_zicclsm hLines _ _ _ _ _ _ _ _).mp hDecoded).1
    apply exec_of_checked_load hLines operation destination baseRegister immediate authenticated hDecoded checked
    apply locate_of_checked_address hWindow hLines.1 checked (load_access_width ..)
      (by cases operation <;> simp [LoadOp.width])
    rw [hAddress, authenticated.rs2, rowOf_load_rs2, add_sub_lowestAddress]
  | store operation source baseRegister immediate =>
    have hAddress := ((store_decoded_zicclsm hLines _ _ _ _ _ _ _ _).mp hDecoded).1
    apply exec_of_checked_store hLines operation source baseRegister immediate authenticated hDecoded checked
    apply locate_of_checked_address hWindow hLines.1 checked (store_access_width ..)
      (by cases operation <;> simp [StoreOp.width])
    rw [hAddress, authenticated.rs2, rowOf_store_rs2, add_sub_lowestAddress]
  | _ => contradiction

end BinaryJoltQed.Rv64i.Configured
