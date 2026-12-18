import BinaryJoltQed.Run.Sail.Trace
import BinaryJoltQed.Run.Sound.Sound
import BinaryJoltQed.Refinement.Load
import BinaryJoltQed.Refinement.NonAccess
import BinaryJoltQed.Cycle.Ecall

/-!
# The Sail lift of soundness

The proof of `SailExtractSound` (`sailExtractSound`) from `Run/Statements.lean`. Under
`SoundPremises` and a RAM window aligned to 8 bytes that does not wrap, for every Sail state that
`Represents` the extracted initial state and every run whose stores refine (`StoresRefine`), the
extracted trace has a first halt that fetches the selected halt and matches the public outputs, and
`WholeRun.sailRun` (up to `m` calls of Sail's `try_step 0 false`, stopping on error) follows the
trace up to it. Stores need the `StoresRefine`
hypothesis because no entry of `Protocol.ConstraintEquations`, the constraint entries that
`SoundPremises` states, protects the code words. Loads and every other instruction before the first
halt need no premise beyond those of the theorem.

`extract_sound` makes the extracted trace run-accepting (`TraceRuns`). Up to its first halt
(`firstHalt`), every cycle refines to one Sail `try_step` (`cycle_refines`):

* the cycle does not fetch a halt, since its state is not `Halted` and the step checked its PC;
* it does not fetch `ECALL`, since a run from an `ECALL` never reaches a `Halted` state
  (`run_ecall_not_halted`), yet the trace reaches one at the first halt;
* a store refines by `StoresRefine`, applied to the run prefix that reaches it (`run_prefix`);
* a load refines by `step_refines_load`, and every other instruction by
  `step_refines_of_not_access`.

`sailRun_snoc` appends each Sail step to the loop, and `sail_prefix` composes the steps up to the
first halt. The first halt fetches the selected halt and matches the outputs because a halt
stutters to the last state (`firstHalt_halts`, `firstHalt_outputs`).
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

namespace BinaryJoltQed.Run.Sail

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Protocol.Tables (PublicRows)

/-- A successful Sail step after `m` iterations of the loop gives `m + 1` iterations. -/
theorem sailRun_snoc :
    ∀ (m : ℕ) (s₀ s s' : SailState) (v : Bool), WholeRun.sailRun m s₀ = .ok () s →
      try_step 0 false s = .ok v s' → WholeRun.sailRun (m + 1) s₀ = .ok () s'
  | 0, s₀, s, s', v, h0, hs => by
    simp only [WholeRun.sailRun] at h0
    cases h0
    simp only [WholeRun.sailRun, hs]
  | m + 1, s₀, s, s', v, h0, hs => by
    cases h1 : try_step 0 false s₀ with
    | ok v₁ s₁ =>
      simp only [WholeRun.sailRun, h1] at h0 ⊢
      exact sailRun_snoc m s₁ s s' v h0 hs
    | error e s₁ =>
      simp [WholeRun.sailRun, h1] at h0

section Lift

variable {a b T : ℕ} {prog : Program} {w : Window (2 ^ a)} {pub : PublicRows a b} {panic : Bool}
  {σ : Fin (T + 1) → State (2 ^ a)} {image : ℕ → Option (BitVec 8)}

/-- **One cycle before the first halt refines to one Sail step.** -/
theorem cycle_refines (h : TraceRuns prog w pub panic σ) (hT : 0 < T)
    (hstores : StoresRefine prog image w (σ 0)) (m : ℕ) (hm : m < (firstHalt h hT).val)
    (s : SailState) (hrep : Represents prog image w (σ ⟨m, by omega⟩) s) :
    ∃ s', try_step 0 false s = .ok false s' ∧
      Represents prog image w (σ ⟨m + 1, by omega⟩) s' := by
  have hn := (firstHalt h hT).isLt
  have hstep := step_at h m (by omega)
  obtain ⟨hpc, i, hi, -⟩ := (step_eq_some_iff prog w _ _).mp hstep
  have hnh := not_halted_of_lt h hT ⟨m, by omega⟩ hm
  have hhalt : i.isHalt = false := by
    cases hh : i.isHalt
    · rfl
    · exact absurd ⟨hpc, i, hi, hh⟩ hnh
  have hec : i ≠ .ecall := by
    rintro rfl
    have hr := run_segment h ((firstHalt h hT).val - m) m (by omega)
    obtain ⟨-, hnot⟩ := run_ecall_not_halted prog w _ _ hi _ hr
    have e : (⟨m + ((firstHalt h hT).val - m), by omega⟩ : Fin (T + 1)) = firstHalt h hT :=
      Fin.ext (by simp only; omega)
    rw [e] at hnot
    exact hnot (firstHalt_halted h hT)
  cases hacc : i.isAccess
  · exact step_refines_of_not_access hrep hi hacc ⟨hec, hhalt⟩ hstep
  · cases hst : i.isStore
    · exact step_refines_load hrep hi hacc hst hstep
    · exact hstores m _ _ i (run_prefix h ⟨m, by omega⟩) hi hst hstep s hrep

/-- **The Sail prefix.** From a Sail state representing the first state, `WholeRun.sailRun` (up to
`m` calls of Sail's `try_step 0 false`, stopping on error) reaches a state representing state `m`,
for every `m` up to the first halt. -/
theorem sail_prefix (h : TraceRuns prog w pub panic σ) (hT : 0 < T)
    (hstores : StoresRefine prog image w (σ 0)) {s₀ : SailState}
    (hrep : Represents prog image w (σ 0) s₀) :
    ∀ (m : ℕ) (hm : m ≤ (firstHalt h hT).val),
      ∃ s, WholeRun.sailRun m s₀ = .ok () s ∧
        Represents prog image w (σ ⟨m, by have := (firstHalt h hT).isLt; omega⟩) s
  | 0, _ => by
    refine ⟨s₀, rfl, ?_⟩
    have e : (⟨0, by omega⟩ : Fin (T + 1)) = 0 := Fin.ext (by simp)
    rw [e]
    exact hrep
  | m + 1, hm => by
    obtain ⟨s, hrun, hr⟩ := sail_prefix h hT hstores hrep m (by omega)
    obtain ⟨s', hs, hr'⟩ := cycle_refines h hT hstores m (by omega) s hr
    exact ⟨s', sailRun_snoc m s₀ s s' false hrun hs, hr'⟩

end Lift

/-- **The Sail lift of soundness.** -/
theorem sailExtractSound : SailExtractSound := by
  intro F _ _ _ logT widths bits pub lowestAddress panic prog haligned hfits image s₀ hsound w σ
    hrep hstores
  have h := Sound.extract_sound F logT widths bits pub lowestAddress panic prog haligned hfits
    hsound
  have hT : 0 < 2 ^ logT := Nat.two_pow_pos logT
  refine ⟨firstHalt h hT, fun m hm => not_halted_of_lt h hT m hm, firstHalt_halts h hT,
    firstHalt_outputs h hT, fun m hm => ?_⟩
  exact sail_prefix h hT hstores hrep m.val hm

end BinaryJoltQed.Run.Sail
