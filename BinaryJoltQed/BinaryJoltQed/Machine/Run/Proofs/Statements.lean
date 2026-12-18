import BinaryJoltQed.Machine.Run.Statements
import BinaryJoltQed.Machine.Run.Proofs.Complete
import BinaryJoltQed.Machine.Run.Proofs.Sound

/-!
# Whole runs of a configured proof: proofs

Proofs of the statements in `Machine/Run/Statements.lean`.

## Main statements

* `sailStep_of_exec`: `SailStepOfExec`.
* `sailNextPc_holds`: `SailNextPc`.
* `staysInside_of_sailRetires`: `StaysInsideOfSailRetires`.
* `machineRun_of_sailRun`: `MachineRunOfSailRun`.
* `honestPremises_of_sailRun`: `HonestPremisesOfSailRun`.
* `configured_extract_sound`: `ConfiguredExtractSound`.
* `configured_runKeeps_of_protection`: `ConfiguredRunKeepsOfProtection`.
* `configured_honest_complete`: `ConfiguredHonestComplete`.
* `configured_storesRefine_of_protection`: `ConfiguredStoresRefineOfProtection`.
* `configured_sail_extract_sound`: `ConfiguredSailExtractSound`.
-/

namespace BinaryJoltQed.Machine.Run

open BinaryJoltQed.Constraints.Run
open BinaryJoltQed.Rv64i
open BinaryJoltQed.Protocol.Tables (logKRam)

/-- A machine step that keeps the code words is one retiring Sail step. -/
theorem sailStep_of_exec : SailStepOfExec := by
  intro K prog image w σ τ s i _ rep pc fetch ne nh he _ keep
  exact retire_with_code rep rep pc fetch ⟨ne, nh⟩ he keep

/-- A retiring Sail step lands at the PC of the machine step. -/
theorem sailNextPc_holds : SailNextPc := by
  intro K prog image w σ s t i rep pc fetch ne nh access ret
  obtain ⟨τ, he, post⟩ := retired_state rep pc fetch ⟨ne, nh⟩ access ret
  exact ⟨τ, he, post.pc⟩

/-- A retiring Sail step to a listed PC stays inside the program. -/
theorem staysInside_of_sailRetires : StaysInsideOfSailRetires := by
  intro K prog image w σ s t i target rep pc fetch ne nh access ret next listed
  obtain ⟨τ, he, post⟩ := sailNextPc_holds K prog image w σ s t i rep pc fetch ne nh access ret
  have eq := Option.some.inj (post.symm.trans next)
  exact ⟨τ, he, eq.symm ▸ listed⟩

/-- An admissible Sail run is a machine run. -/
theorem machineRun_of_sailRun : MachineRunOfSailRun := by
  intro a b prog image w pub panic keep n s aligned cover run
  obtain ⟨σ, trace, reps, kept⟩ := machine_trace aligned cover run
  exact ⟨σ, trace.initial, trace.steps, reps, trace.halts, trace.outputs, kept⟩

/-- Padding an admissible Sail run gives the completeness premises. -/
theorem honestPremises_of_sailRun : HonestPremisesOfSailRun := by
  intro cfg logT widths pub low prog h image panic ws n s w bound code sail
  have cover := covers_code (w := w) h.rows code
  obtain ⟨σ, trace, reps, kept⟩ := machine_trace h.programAligned cover sail
  have pc := Option.some.inj ((reps (Fin.last n)).pc.symm.trans sail.halts.1)
  obtain ⟨runs, padded⟩ := pad_trace trace (by rw [pc]; exact sail.halts.2.1) kept bound
  exact ⟨_, honestPremises_of_validInstance cfg logT widths pub low prog h panic _ runs
    trace.halts pc.symm trace.outputs, padded⟩

/-- Configured extraction soundness for mask 3. -/
theorem configured_extract_sound : ConfiguredExtractSound := by
  intro F _ _ _ cfg mask logT widths bits records pub low routes panic prog ha hf sound
  exact extract_trace (w := windowOf cfg (logKRam widths) low ha hf) mask rfl sound

/-- Protection makes the configured extracted run keep the protected words. -/
theorem configured_runKeeps_of_protection : ConfiguredRunKeepsOfProtection := by
  intro F _ _ _ cfg mask logT widths bits records pub low routes panic prog ha hf ws sound protect
  let w := windowOf cfg (logKRam widths) low ha hf
  have trace := (extract_trace (w := w) mask rfl sound).1
  exact extract_keeps trace sound protect.keep

/-- Configured completeness for mask 3. -/
theorem configured_honest_complete : ConfiguredHonestComplete := by
  intro F _ _ _ cfg mask logT widths pub prog w panic final arg routes prem realize absent
  have lines := lines_of_three mask
  refine ⟨witness_exists lines arg.encode prem, ?_⟩
  intro B records integer enc bits
  refine ⟨Replay.equations lines prem enc F realize absent, Replay.integer_holds prem arg enc,
    ?_, Replay.protection lines prem enc F⟩
  intro j
  unfold extract bits
  rw [Run.Sound.boolOf_embed]
  exact (Replay.history lines prem enc j.val (Nat.le_of_lt_succ j.isLt)).1

/-- Protection makes the stores of the configured extracted run refine. -/
theorem configured_storesRefine_of_protection : ConfiguredStoresRefineOfProtection := by
  intro F _ _ _ cfg mask logT widths bits records pub low routes panic prog ha hf ws image sound protect
  let w := windowOf cfg (logKRam widths) low ha hf
  have trace := (extract_trace (w := w) mask rfl sound).1
  exact stores_refine trace (covers_code (w := w) protect.rows protect.code)
    (extract_keeps trace sound protect.keep)

/-- The Sail lift of configured soundness for mask 3. -/
theorem configured_sail_extract_sound : ConfiguredSailExtractSound := by
  intro F _ _ _ cfg mask logT widths bits records pub low routes panic prog ha hf ws image s₀
    sound protect w σ rep
  obtain ⟨trace, last⟩ := extract_trace (w := w) mask rfl sound
  exact lift_trace trace (Nat.two_pow_pos _) last (covers_code (w := w) protect.rows protect.code)
    (extract_keeps trace sound protect.keep) rep

end BinaryJoltQed.Machine.Run
