import BinaryJoltQed.Piop.Composition.Configured.Defs.Cross

/-!
# Statements across configurations

The pinned Sail model enables M and permits misaligned accesses. The configuration enters an
admissible run only through `FetchesListed` and `WithinWindow`. Runs therefore transfer between
configurations under the matching public conditions. Three tempting stronger claims fail.

## Main results

* `runState_eq` and `haltPc_eq` compare raw Sail executions from the same start.
* `admissibleRun_across_m` transfers a run between configurations that differ in M.
* `admissibleRun_across_zicclsm` transfers a run with aligned accesses across Zicclsm.
* `m_instruction_without_record`, `m_listing_blocks_lowering`, `misaligned_without_crossing`
  and `terminal_depends_on_zicclsm` refute the stronger claims.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Spec Rv64i Integer.Bridge Verifier.Transcript

variable {shape shape' : Shape} {inst : Instance shape} {inst' : Instance shape'}

/-- Runs from the same Sail state reach the same state after every number of steps. -/
theorem runState_eq (init : sailInit inst = sailInit inst') (steps : ℕ) :
    runState inst steps = runState inst' steps := by
  unfold runState
  rw [init]

/-- Runs from the same Sail state report the same PC after every number of steps. -/
theorem haltPc_eq (init : sailInit inst = sailInit inst') (steps : ℕ) :
    haltPc inst steps = haltPc inst' steps := by
  unfold haltPc
  rw [runState_eq init]

/-- A successful RAM lookup checks the public bounds, positive width and alignment policy. -/
private theorem ramWindow_locates (inst : Instance shape) (access : Access) :
    ((ramWindow shape.configuration inst.base).locate access.address access.width).isSome ↔
      (access.address - inst.base.lowestAddress.toBitVec).toNat + access.width ≤
        8 * 2 ^ inst.base.logKRam ∧ 0 < access.width ∧
      (shape.configuration.zicclsm = true ∨ access.address.toNat % access.width = 0) := by
  dsimp only [Window.locate, ramWindow, BaseAdmitted.window, Run.windowOf]
  split
  · rename_i allowed
    exact iff_of_true rfl allowed
  · rename_i rejected
    exact iff_of_false (by simp) rejected

/-- The public agreements transfer every run condition except fetch and access permissions. -/
private theorem SamePublicRun.transfer (same : SamePublicRun inst inst')
    {n : ℕ} {states : Fin (n + 1) → SailState} (run : AdmissibleRun inst n states)
    (fetches : ∀ step : Fin n, FetchesListed inst' (states step.castSucc))
    (within : ∀ step : Fin n, WithinWindow inst' (states step.castSucc)) :
    AdmissibleRun inst' n states where
  initial := run.initial.trans same.init
  fetches := fetches
  retires := run.retires
  withinWindow := within
  keepsProtected step := (same.keeps _ _).mp (run.keepsProtected step)
  halts := by simpa only [HaltsAs, same.source, same.panic] using run.halts
  outputs := (same.outputs _).mp run.outputs

-- CHECK: crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::source_row
/-- An admissible run transfers to a configuration with the same Zicclsm bit when the target
accepts every M instruction of the program. Capacities are a separate condition.
`crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::source_row` -/
theorem admissibleRun_across_m (same : SamePublicRun inst inst')
    (zicclsm : shape.configuration.zicclsm = shape'.configuration.zicclsm)
    (accepted : ∀ pc instruction, inst'.source pc = some instruction →
      instruction.inM = true → shape'.configuration.m = true)
    {n : ℕ} {states : Fin (n + 1) → SailState} (run : AdmissibleRun inst n states) :
    AdmissibleRun inst' n states := by
  apply same.transfer run
  · intro step
    obtain ⟨pc, instruction, fetched, aligned, listed, ordinary, running, _⟩ := run.fetches step
    rw [same.source] at listed
    exact ⟨pc, instruction, fetched, aligned, listed, ordinary, running,
      accepted pc instruction listed⟩
  · intro step instruction access fetched accessed
    rw [← same.source] at fetched
    simpa only [ramWindow_locates, same.lowestAddress, same.ramSize, zicclsm] using
      run.withinWindow step instruction access fetched accessed

-- CHECK: crates/binary-jolt-tracer/src/source_trace/memory.rs::RamAccessBounds
/-- An admissible run whose accesses are naturally aligned transfers to a configuration with
the same M bit. The alignment rule is the only difference between the two RAM windows.
`crates/binary-jolt-tracer/src/source_trace/memory.rs::RamAccessBounds` -/
theorem admissibleRun_across_zicclsm (same : SamePublicRun inst inst')
    (m : shape.configuration.m = shape'.configuration.m)
    {n : ℕ} {states : Fin (n + 1) → SailState} (run : AdmissibleRun inst n states)
    (aligned : ∀ step : Fin n, ∀ instruction access,
      fetchedInstruction inst.source (states step.castSucc) = some instruction →
      accessOf (states step.castSucc) instruction = some access →
      access.address.toNat % access.width = 0) :
    AdmissibleRun inst' n states := by
  apply same.transfer run
  · intro step
    simpa only [FetchesListed, same.source, m] using run.fetches step
  · intro step instruction access fetched accessed
    rw [← same.source] at fetched
    have natural := aligned step instruction access fetched accessed
    simpa only [ramWindow_locates, same.lowestAddress, same.ramSize, natural, or_true] using
      run.withinWindow step instruction access fetched accessed

/-- Refutes "a run with zero M records executes no M instruction": `mul x0` needs no record. -/
theorem m_instruction_without_record :
    ∃ instruction : Instr, instruction.inM = true ∧ Spec.Instr.mClass instruction = none ∧
      Constraints.Run.activeMOp instruction = none :=
  ⟨.mulDiv .mul 0 1 2, rfl, by simp [Spec.Instr.mClass], by simp [Constraints.Run.activeMOp]⟩

/-- Refutes "a program with zero M records lowers under RV64I": any listed M instruction fails. -/
theorem m_listing_blocks_lowering :
    ∃ instruction : Instr, instruction.inM = true ∧ ∀ lowestAddress programCounter,
      Configured.lower Bytecode.Configuration.rv64i lowestAddress programCounter instruction =
        none :=
  ⟨.mulDiv .mul 1 2 3, rfl, fun _ _ => by
    simp [Configured.lower, Instr.inM, Bytecode.Configuration.rv64i]⟩

/-- Refutes "zero crossing records imply aligned accesses": a halfword at offset 1 is inside one word. -/
theorem misaligned_without_crossing :
    ∃ width offset : ℕ, offset % width ≠ 0 ∧ Bytecode.straddles width offset = false :=
  ⟨2, 1, by decide, by decide⟩

-- CHECK: crates/binary-jolt-verifier/src/public/routes.rs::RouterSlots::word_bits
/-- Refutes "the same execution gives interchangeable proofs": the Memory terminal differs.
`crates/binary-jolt-verifier/src/public/routes.rs::RouterSlots::word_bits` -/
theorem terminal_depends_on_zicclsm :
    ∃ (slot : Fin 17 → F128) (values : CycleValues false false false),
      routerTerm false slot values 2 ≠ routerTerm true slot values 2 := by
  let slot : Fin 17 → F128 := fun i => if i = 10 then 1 else 0
  let zeroes := Verifier.Stages.Router.Cycles.Values.ofVector (Vector.replicate 18 0)
  let values : CycleValues false false false :=
    ⟨{ zeroes with ramRead := 1, rdPre := 0, pos0 := 1, accessKind := 1 },
      fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0⟩
  have narrow : Protocol.EvalContext.slice slot 9 1 = Protocol.bits (n := 1) 0 := by
    funext i
    fin_cases i
    rfl
  have wide : Protocol.EvalContext.slice slot 9 2 = Protocol.bits (n := 2) 2 := by
    funext i
    fin_cases i <;> rfl
  refine ⟨slot, values, ?_⟩
  simp [routerTerm, Composition.routerTerm, Router.Cycles.memberOutput,
    Router.Cycles.memoryWordWeight, values, CycleValues.incrementValue,
    Protocol.EvalContext.eqAt, narrow, wide, Protocol.eq_bits, Fin.ext_iff]

end BinaryJoltQed.Piop.Composition.Configured
