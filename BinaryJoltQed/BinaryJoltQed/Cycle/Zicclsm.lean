import BinaryJoltQed.Cycle.Straddle.Complete
import BinaryJoltQed.Cycle.Straddle.Unchanged

/-!
# One checked cycle with misaligned memory accesses

The RV64IM cycle proofs apply unchanged outside loads and stores. For memory
accesses we combine the instruction row with the first matching straddle record,
a record of an access spanning two consecutive RAM words.

## Main definitions

* `CycleSoundZicclsm` and `CycleCompleteZicclsm` specify the two directions
  between a checked cycle and a machine step.

## Main results

* `cycle_sound_zicclsm` proves soundness for windows that allow misalignment.
* `cycle_complete_zicclsm` constructs witnesses under either window policy.
* `exec_of_straddle_load` and `exec_of_straddle_store` give the two-word
  execution calculations used for crossing accesses.
-/

namespace BinaryJoltQed.Rv64i.Configured

open BinaryJoltQed.Bytecode StraddleRecord
open private lower_of_base_instruction from BinaryJoltQed.Cycle.M

/-- Every checked cycle gives a machine step to the update using the first
matching record. As specified by `CycleSoundZicclsm`, program alignment validates
the two program counters, the window allows misalignment, and expansion rows
are excluded. The integer and straddle records supply the values left free by
the lane equations. Base rows enforce alignment and need no straddle record. -/
theorem cycle_sound_zicclsm : CycleSoundZicclsm := by
  intro memorySize config hOrdinary program hAligned window hWindow state instr hFetch row
    hLower base parts authenticated hLane hInteger records cycle checked
  cases hAccess : instr.isAccess with
  | false =>
    have hWidth := access_width_eq_none_of_lower_of_no_access hLower hAccess
    rw [records_eq_nil_of_no_access hWidth checked]
    rw [lane_words_of_no_access hOrdinary hWidth] at hLane
    let alignedConfig := { config with zicclsm := false }
    have hBase : alignedConfig.BaseLines := by
      refine ⟨rfl, ?_⟩
      rw [Configuration.ap_eq] at hOrdinary ⊢
      exact hOrdinary
    exact cycle_sound_rv64im alignedConfig hBase program hAligned window state instr hFetch row
      hLower base parts authenticated (by rw [laneWords_of_baseLines hBase]; exact hLane) hInteger
  | true =>
    have hBaseInstr : instr.inM = false := by cases instr <;> first | rfl | contradiction
    rw [(lower_of_base_instruction _ _ _ _ hBaseInstr).1] at hLower
    cases hLower
    have hDecoded := (laneWords_relation _ _ _ _ _ authenticated.pos).mp hLane
    cases hEnabled : config.zicclsm with
    | false =>
      have hBase : config.BaseLines := ⟨hEnabled, hOrdinary⟩
      rw [records_eq_nil_of_base_access hBase _ _ instr hAccess hDecoded checked]
      exact Configured.cycle_sound_all config hBase program hAligned window state instr
        hFetch hBaseInstr base parts authenticated hLane
    | true =>
      have hExec := exec_of_checked_access ⟨hEnabled, hOrdinary⟩ hWindow instr hAccess
        authenticated hDecoded checked
      apply (step_eq_some_iff program window state _).mpr
      refine ⟨(hAligned _ _ hFetch).1, instr, hFetch, hExec, ?_⟩
      obtain ⟨nextInstr, hNextFetch⟩ := Option.isSome_iff_exists.mp authenticated.succ
      have hNext : (postWithRecord state (rowOf window.lowestAddress state.pc instr)
          base parts authenticated.ramIndex (recordsAt records cycle).head?).pc = base.nextPc := by
        cases (recordsAt records cycle).head? <;> exact post_pc ..
      rw [hNext]
      exact ⟨(hAligned _ nextInstr hNextFetch).1, authenticated.succ⟩

/-- Every successful step of an admitted instruction has checked witnesses at
any cycle index. In `CycleCompleteZicclsm` the listed fetch identifies the row,
nonempty RAM supplies a read even for arithmetic instructions, and admission
enables multiplication and division when needed. Zicclsm accepts either window
policy. The witnesses work for every protected set the step preserves. -/
theorem cycle_complete_zicclsm : CycleCompleteZicclsm := by
  intro memorySize config hLines program window hNonempty state successor instr hFetch
    hAdmitted hStep cycle
  obtain ⟨_, fetched, hFetched, hExec, _, hListed⟩ :=
    (step_eq_some_iff program window state successor).mp hStep
  cases Option.some.inj (hFetched.symm.trans hFetch)
  cases hAccess : instr.isAccess with
  | false =>
    have hNative : ∃ row base parts, lower config window.lowestAddress state.pc instr = some row ∧
        ∃ authenticated : Obligations program window state row base parts,
          Lane.CycleRelation (laneWords config window.lowestAddress row base parts) ∧
          IntegerRecord row base ∧
          post state row base parts authenticated.ramIndex = successor := by
      cases hInteger : instr.inM with
      | true =>
        exact cycle_of_exec_m config (hAdmitted hInteger) program window hNonempty
          state successor instr hInteger hExec hListed
      | false =>
        obtain ⟨hLower, hMode⟩ := lower_of_base_instruction config window.lowestAddress state.pc
          instr hInteger
        have hWidth := access_width_eq_none_of_lower_of_no_access hLower hAccess
        have hBase : ∃ base parts, ∃ authenticated : Obligations program window state
            (rowOf window.lowestAddress state.pc instr) base parts,
            Lane.CycleRelation (Rv64i.laneWords window.lowestAddress
              (rowOf window.lowestAddress state.pc instr) base parts) ∧
            post state (rowOf window.lowestAddress state.pc instr) base parts
              authenticated.ramIndex = successor := by
          rcases instr.inS1_or_inS2_or_isAccess hInteger with hArithmetic | hShift | hMemory
          · exact cycle_complete program window hNonempty state successor instr hArithmetic hFetch hStep
          · exact cycle_complete_shift program window hNonempty state successor instr hShift hFetch hStep
          · rw [hAccess] at hMemory; contradiction
        obtain ⟨base, parts, authenticated, hLane, hPost⟩ := hBase
        refine ⟨_, base, parts, hLower, authenticated, ?_, by simp [IntegerRecord, hMode], hPost⟩
        rw [lane_words_of_no_access hLines.2 hWidth]
        exact hLane
    obtain ⟨row, base, parts, hLower, authenticated, hLane, hInteger, hPost⟩ := hNative
    have hWidth := access_width_eq_none_of_lower_of_no_access hLower hAccess
    refine ⟨row, base, parts, [], hLower, authenticated, hLane, hInteger, ⟨?_, ?_⟩, ?_, hPost⟩
    · simp [recordsAt, BytecodeRow.crosses_word_eq, hWidth]
    · simp [recordsAt]
    · simp [recordsAt]
  | true =>
    have hBase : instr.inM = false := by cases instr <;> first | rfl | contradiction
    obtain ⟨hLower, hMode⟩ := lower_of_base_instruction config window.lowestAddress state.pc instr hBase
    cases instr with
    | load operation destination baseRegister immediate =>
      cases hLocate : window.locate (state.read baseRegister + sext immediate) operation.width with
      | none => simp [exec, hLocate] at hExec
      | some location =>
        obtain ⟨base, parts, records, authenticated, hLane, checked, hProtected, hPost⟩ :=
          load_witness hLines operation destination baseRegister immediate hExec hListed hLocate cycle
        exact ⟨_, base, parts, records, hLower, authenticated, hLane, by simp [IntegerRecord, hMode],
          checked, fun isProtected _ => hProtected isProtected, hPost⟩
    | store operation source baseRegister immediate =>
      cases hLocate : window.locate (state.read baseRegister + sext immediate) operation.width with
      | none => simp [exec, hLocate] at hExec
      | some location =>
        obtain ⟨base, parts, records, authenticated, hLane, checked, hProtected, hPost⟩ :=
          store_witness hLines operation source baseRegister immediate hExec hListed hLocate cycle
        exact ⟨_, base, parts, records, hLower, authenticated, hLane, by simp [IntegerRecord, hMode],
          checked, hProtected, hPost⟩
    | _ => contradiction

end BinaryJoltQed.Rv64i.Configured
