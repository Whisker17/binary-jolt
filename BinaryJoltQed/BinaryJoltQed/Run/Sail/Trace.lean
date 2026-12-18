import BinaryJoltQed.Run.Statements

/-!
# Run-accepting traces: segments, stuttering and the first halt

Facts about a trace `σ : Fin (T + 1) → State K` that satisfies `TraceRuns`, used to lift it to
Sail up to its first halt: its segments compose into runs (`run_segment`, `run_prefix`), it
stays at a halt once it fetches one (`step_halt`, `stutter`), and its first `Halted` position
(`firstHalt`) fetches the selected halt and matches the outputs (`firstHalt_halts`,
`firstHalt_outputs`).

* `run_segment` and `run_prefix`: the steps between two positions of the trace compose into a
  `run`.
* `step_halt`: a step at a halt returns the same state, so a trace stays at a halt once it
  fetches one (`stutter`).
* `firstHalt`: the last state is `Halted`, so there is a first `Halted` position `n`. The state
  there is the last state, so it fetches the selected halt and matches the outputs
  (`firstHalt_halts`, `firstHalt_outputs`).
-/

namespace BinaryJoltQed.Run.Sail

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Protocol.Tables (PublicRows)

variable {K : ℕ}

/-- A step at a halt (`EBREAK` or `jolt.success`) returns the same state. -/
theorem step_halt {prog : Program} {w : Window K} {σ σ' : State K} {i : Instr}
    (hf : prog σ.pc = some i) (hi : i.isHalt = true) (hs : step prog w σ = some σ') :
    σ' = σ := by
  obtain ⟨-, j, hj, he, -⟩ := (step_eq_some_iff prog w σ σ').mp hs
  rw [hf, Option.some.injEq] at hj
  subst hj
  cases i <;> simp_all [Instr.isHalt, exec]

section Trace

variable {a b T : ℕ} {prog : Program} {w : Window (2 ^ a)} {pub : PublicRows a b} {panic : Bool}
  {σ : Fin (T + 1) → State (2 ^ a)}

/-- The steps from position `p` compose into a `run` of `k` steps to position `p + k`. -/
theorem run_segment (h : TraceRuns prog w pub panic σ) :
    ∀ (k p : ℕ) (hk : p + k ≤ T),
      run prog w k (σ ⟨p, by omega⟩) = some (σ ⟨p + k, by omega⟩)
  | 0, _, _ => rfl
  | k + 1, p, hk => by
    have hstep := h.steps ⟨p, by omega⟩
    have e₁ : (⟨p, by omega⟩ : Fin T).castSucc = ⟨p, by omega⟩ := rfl
    have e₂ : (⟨p, by omega⟩ : Fin T).succ = ⟨p + 1, by omega⟩ := rfl
    rw [e₁, e₂] at hstep
    rw [run, hstep, Option.bind_eq_bind, Option.bind_some, run_segment h k (p + 1) (by omega)]
    congr 2
    exact Fin.ext (by simp only; omega)

/-- The steps from the start compose into a `run` of `m` steps to position `m`. -/
theorem run_prefix (h : TraceRuns prog w pub panic σ) (m : Fin (T + 1)) :
    run prog w m.val (σ 0) = some (σ m) := by
  have := run_segment h m.val 0 (by omega)
  simpa using this

/-- One trace step from position `m < T`. -/
theorem step_at (h : TraceRuns prog w pub panic σ) (m : ℕ) (hm : m < T) :
    step prog w (σ ⟨m, by omega⟩) = some (σ ⟨m + 1, by omega⟩) :=
  h.steps ⟨m, hm⟩

/-- Once the trace fetches a halt, it stays at that state. -/
theorem stutter (h : TraceRuns prog w pub panic σ) (n : ℕ) (hn : n ≤ T) (i : Instr)
    (hf : prog (σ ⟨n, by omega⟩).pc = some i) (hi : i.isHalt = true) :
    ∀ k (hk : n + k ≤ T), σ ⟨n + k, by omega⟩ = σ ⟨n, by omega⟩
  | 0, _ => rfl
  | k + 1, hk => by
    have ih := stutter h n hn i hf hi k (by omega)
    have hs := step_at h (n + k) (by omega)
    rw [ih] at hs
    rw [← step_halt hf hi hs]
    exact congrArg σ (Fin.ext (by simp only; omega))

/-- With a cycle, the last state is `Halted`: it fetches the selected halt, and the step into
it checked that its PC is a multiple of 4. -/
theorem halted_last (h : TraceRuns prog w pub panic σ) (hT : 0 < T) :
    Halted prog (σ (Fin.last T)) := by
  have hs := step_at h (T - 1) (by omega)
  have e : (⟨T - 1 + 1, by omega⟩ : Fin (T + 1)) = Fin.last T := Fin.ext (by simp; omega)
  rw [e] at hs
  obtain ⟨-, -, -, -, hpc, -⟩ := (step_eq_some_iff prog w _ _).mp hs
  refine ⟨hpc, haltInstr panic, h.halts, ?_⟩
  cases panic <;> rfl

open Classical in
/-- The first `Halted` position of the trace. -/
noncomputable def firstHalt (h : TraceRuns prog w pub panic σ) (hT : 0 < T) : Fin (T + 1) :=
  have ex : ∃ m, ∃ hm : m < T + 1, Halted prog (σ ⟨m, hm⟩) :=
    ⟨T, by omega, halted_last h hT⟩
  ⟨Nat.find ex, (Nat.find_spec ex).1⟩

/-- The state at `firstHalt` is `Halted`. -/
theorem firstHalt_halted (h : TraceRuns prog w pub panic σ) (hT : 0 < T) :
    Halted prog (σ (firstHalt h hT)) := by
  classical
  unfold firstHalt
  exact (Nat.find_spec (⟨T, by omega, halted_last h hT⟩ :
    ∃ m, ∃ hm : m < T + 1, Halted prog (σ ⟨m, hm⟩))).2

/-- No state before `firstHalt` is `Halted`. -/
theorem not_halted_of_lt (h : TraceRuns prog w pub panic σ) (hT : 0 < T) (m : Fin (T + 1))
    (hm : m < firstHalt h hT) : ¬ Halted prog (σ m) := by
  classical
  intro hh
  have hlt : m.val < (firstHalt h hT).val := hm
  unfold firstHalt at hlt
  exact Nat.find_min _ hlt ⟨m.isLt, hh⟩

/-- The state at `firstHalt` is the last state. -/
theorem firstHalt_eq_last (h : TraceRuns prog w pub panic σ) (hT : 0 < T) :
    σ (firstHalt h hT) = σ (Fin.last T) := by
  obtain ⟨-, i, hf, hi⟩ := firstHalt_halted h hT
  set n := firstHalt h hT
  have := stutter h n.val (by omega) i hf hi (T - n.val) (by omega)
  have e : (⟨n.val + (T - n.val), by omega⟩ : Fin (T + 1)) = Fin.last T :=
    Fin.ext (by simp; omega)
  rw [e] at this
  exact this.symm

/-- The state at `firstHalt` fetches the selected halt. -/
theorem firstHalt_halts (h : TraceRuns prog w pub panic σ) (hT : 0 < T) :
    prog (σ (firstHalt h hT)).pc = some (haltInstr panic) := by
  rw [firstHalt_eq_last h hT]
  exact h.halts

/-- The state at `firstHalt` matches the public outputs. -/
theorem firstHalt_outputs (h : TraceRuns prog w pub panic σ) (hT : 0 < T) :
    OutputsMatch pub (σ (firstHalt h hT)) := by
  rw [firstHalt_eq_last h hT]
  exact h.outputs

end Trace

end BinaryJoltQed.Run.Sail
