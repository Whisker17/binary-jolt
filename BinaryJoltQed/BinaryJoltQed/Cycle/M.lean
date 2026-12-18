import BinaryJoltQed.Cycle.Configured
import BinaryJoltQed.Cycle.Statements.M

/-!
# One cycle is one machine step for RV64IM: the proofs

This file proves the statements of `Cycle/Statements/M.lean`. An M instruction (integer
multiplication, division or remainder) lowers to an `ADVICE` row, whose lane relation fixes only
the next program counter, so the integer record supplies the result. When the destination is
`x0`, it lowers to a `NOOP` row instead, and the machine discards the result. Neither row's lane
relation depends on the configuration.

## Main results

* `exec_of_cycle_m` and `cycle_of_exec_m`: a checked cycle of an M instruction matches its
  execution, in both directions and in every configuration that admits it.
* `cycle_sound_rv64im`: a checked cycle of any RV64IM instruction gives the machine step.
* `cycle_complete_rv64im`: every machine step of an admitted RV64IM instruction has a checked
  cycle, in a window that requires aligned data accesses.
-/

namespace BinaryJoltQed.Rv64i.Configured

open BinaryJoltQed.Bytecode

/-- An RV64I instruction lowers to its row `rowOf` in every configuration, and that row has no
mode, so its integer record holds trivially. -/
private theorem lower_of_base_instruction (config : Configuration) (lowestAddress programCounter : Word)
    (instr : Instr) (hBase : instr.inM = false) :
    lower config lowestAddress programCounter instr = some (rowOf lowestAddress programCounter instr) ∧
      (rowOf lowestAddress programCounter instr).mode = none := by
  cases instr <;> try exact ⟨rfl, rfl⟩
  case op operation _ _ _ => cases operation <;> exact ⟨rfl, rfl⟩
  case opW operation _ _ _ => cases operation <;> exact ⟨rfl, rfl⟩
  all_goals contradiction

/-- In every configuration, the lane relation of the row of an M instruction (an `ADVICE` row, or
a `NOOP` row when the destination is `x0`) holds exactly when the next program counter is the
fall-through address and, for destination `x0`, the write value is zero. The position bound lets
the lane relation be read as its decoded equations. -/
private theorem cycleRelation_m_iff (config : Configuration) (lowestAddress programCounter immediate : Word)
    (firstSource secondSource destination : Reg) (mode : Option Mode)
    (base : BaseWords) (parts : SourceParts) (hPosition : parts.pos.toNat < 64) :
    Lane.CycleRelation (laneWords config lowestAddress
      { sourceRow programCounter immediate .ADVICE firstSource secondSource destination with mode }
      base parts) ↔
      base.nextPc = programCounter + 4 ∧ (destination = 0 → base.rdWriteValue = 0) := by
  rw [laneWords_relation _ _ _ _ _ hPosition]
  have hAdvice : Variant.ADVICE.lineFor config = Variant.ADVICE.line := by
    unfold Variant.lineFor
    cases config.zicclsm <;> cases config.ap <;> rfl
  have hNoop : Variant.NOOP.lineFor config = Variant.NOOP.line := lineFor_noop config
  by_cases hDiscard : destination = 0 <;>
    simp only [DecodedRelation, sourceRow, hDiscard, withRdX0, stores, BytecodeRow.outputs,
      RailRelation, shiftOutput, loadOutput, storeInc, branchOutput, straddleOutput_eq_zero,
      exitOutput, hAdvice, hNoop, Variant.line, Form.eval, Term.eval, Sources.fromParts,
      ↓reduceIte] <;> simp [and_comm]

/-- A checked cycle of an M instruction gives the result of executing it; see `ExecOfCycleM`. -/
theorem exec_of_cycle_m : ExecOfCycleM := by
  intro memorySize config program window state instr hInteger row hLower base parts
    authenticated hLane hRecord
  unfold lower at hLower
  split at hLower
  · contradiction
  rename_i hAdmitted
  cases instr <;> try contradiction
  all_goals
    rename_i operation destination firstSource secondSource
    dsimp only [rowOf] at hLower
    cases hLower
    have hNext := ((cycleRelation_m_iff _ _ _ _ _ _ _ _ _ _ authenticated.pos).mp hLane).1
    have hFirst := authenticated.rs1
    have hSecond := authenticated.rs2
    simp [sourceRow] at hFirst hSecond
    by_cases hDiscard : destination = 0#5
    · simp [exec, State.next, post, sourceRow, stores, withRdX0, hDiscard, hNext]
    · simp [IntegerRecord, hDiscard, hFirst, hSecond] at hRecord
      simp [exec, State.next, post, sourceRow, stores, hDiscard, write_set_pc, hNext, hRecord]

/-- A checked cycle of any RV64IM instruction gives the machine step; see `CycleSoundRv64im`. -/
theorem cycle_sound_rv64im : CycleSoundRv64im := by
  intro memorySize config hBaseLines program hAligned window state instr hFetch row hLower
    base parts authenticated hLane hRecord
  cases hInteger : instr.inM with
  | false =>
    rw [(lower_of_base_instruction _ _ _ _ hInteger).1] at hLower
    cases hLower
    exact Configured.cycle_sound_all config hBaseLines program hAligned window state instr
      hFetch hInteger base parts authenticated hLane
  | true =>
    have hExec := exec_of_cycle_m config program window state instr hInteger row
      hLower base parts authenticated hLane hRecord
    apply (step_eq_some_iff program window state _).mpr
    refine ⟨(hAligned _ _ hFetch).1, instr, hFetch, hExec, ?_⟩
    rw [post_pc]
    obtain ⟨nextInstr, hNextFetch⟩ := Option.isSome_iff_exists.mp authenticated.succ
    exact ⟨(hAligned _ nextInstr hNextFetch).1, authenticated.succ⟩

/-- Every execution of an M instruction has a checked cycle; see `CycleOfExecM`. -/
theorem cycle_of_exec_m : CycleOfExecM := by
  intro memorySize config hEnabled program window hNonempty state successor instr hInteger
    hExec hListed
  cases instr <;> try contradiction
  all_goals
    rename_i operation destination firstSource secondSource
    simp only [exec, Option.some.injEq] at hExec
    subst successor
    let result := operation.eval (state.read firstSource) (state.read secondSource)
    let base := shiftBase state (state.next destination result) firstSource secondSource
      destination hNonempty
    let parts := shiftParts base 0
    have hPosition : parts.pos.toNat < 64 := by change 0 < 64; decide
    simp only [lower, hEnabled, Bool.not_true, Bool.and_false, Bool.false_eq_true, ↓reduceIte, rowOf]
    refine ⟨_, base, parts, rfl, ?_⟩
    refine ⟨⟨?_, ?_, ?_, ?_, hNonempty, rfl, hListed, hPosition⟩, ?_, ?_, ?_⟩
    · simp [base, shiftBase, sourceRow]
    · simp [base, shiftBase, sourceRow]
    · simp [base, shiftBase, sourceRow]
    · by_cases hDiscard : destination = 0#5 <;>
        simp [parts, shiftParts, stores, sourceRow, hDiscard, withRdX0]
    · apply (cycleRelation_m_iff _ _ _ _ _ _ _ _ _ _ hPosition).mpr
      exact ⟨rfl, fun hDiscard => by simp [base, shiftBase, hDiscard]⟩
    · by_cases hDiscard : destination = 0#5 <;>
        simp [IntegerRecord, base, shiftBase, read_next, read_write, hDiscard, result]
    · by_cases hDiscard : destination = 0#5 <;>
        simp [post, sourceRow, stores, withRdX0, base, shiftBase, State.next, State.write,
          State.read, hDiscard, result]

/-- Every machine step of an admitted RV64IM instruction in a window that requires aligned data
accesses has a checked cycle; see `CycleCompleteRv64im`. -/
theorem cycle_complete_rv64im : CycleCompleteRv64im := by
  intro memorySize config hBaseLines program window hRequiresAlignment hNonempty state successor
    instr hFetch hAdmitted hStep
  cases hInteger : instr.inM with
  | false =>
    obtain ⟨hLower, hMode⟩ := lower_of_base_instruction config window.lowestAddress state.pc
      instr hInteger
    obtain ⟨base, parts, authenticated, hLane, hPost⟩ :=
      Configured.cycle_complete_all config hBaseLines program window hRequiresAlignment hNonempty
        state successor instr hFetch hInteger hStep
    exact ⟨_, base, parts, hLower, authenticated, hLane, by simp [IntegerRecord, hMode], hPost⟩
  | true =>
    obtain ⟨_, fetched, hFetched, hExec, _, hListed⟩ :=
      (step_eq_some_iff program window state successor).mp hStep
    cases Option.some.inj (hFetched.symm.trans hFetch)
    exact cycle_of_exec_m config (hAdmitted hInteger) program window hNonempty
      state successor instr hInteger hExec hListed

end BinaryJoltQed.Rv64i.Configured
