import BinaryJoltQed.Machine

/-!
# Machine runs that reach ECALL

The machine leaves the state unchanged on `ECALL` (`exec_ecall`), and its successor check
passes because the PC still fetches `ECALL`. A step at a four-byte-aligned `ECALL` therefore
returns the same state, and every run from that state succeeds and returns it. Every
successful run from any state that fetches `ECALL` returns that state, which is never
`Halted`. A run that reaches a four-byte-aligned `ECALL` stays there and never halts.
-/

namespace BinaryJoltQed.Rv64i

variable {K : Nat}

/-- A step that fetches `ECALL` at a four-aligned PC succeeds and returns the same state. -/
theorem step_ecall (prog : Program) (w : Window K) (σ : State K)
    (hpc : σ.pc.toNat % 4 = 0) (hf : prog σ.pc = some .ecall) :
    step prog w σ = some σ :=
  (step_eq_some_iff prog w σ σ).mpr ⟨hpc, .ecall, hf, exec_ecall w σ, hpc, by simp [hf]⟩

/-- From a four-aligned `ECALL`, every run of every length succeeds and returns the same
state. -/
theorem run_ecall (prog : Program) (w : Window K) (σ : State K)
    (hpc : σ.pc.toNat % 4 = 0) (hf : prog σ.pc = some .ecall) (n : Nat) :
    run prog w n σ = some σ := by
  induction n with
  | zero => rfl
  | succ n ih => simp [run, step_ecall prog w σ hpc hf, ih]

/-- A state that fetches `ECALL` is not `Halted`, whatever its PC alignment. -/
theorem not_halted_ecall (prog : Program) (σ : State K) (hf : prog σ.pc = some .ecall) :
    ¬ Halted prog σ := by
  rintro ⟨-, i, hi, hh⟩
  rw [hf, Option.some.injEq] at hi
  subst hi
  simp [Instr.isHalt] at hh

/-- Every successful run from a state that fetches `ECALL` ends in that state, which is not
`Halted`. No alignment hypothesis is needed: a run of length zero returns the state, and a
successful run of positive length starts with a successful step, which requires a four-aligned
PC. -/
theorem run_ecall_not_halted (prog : Program) (w : Window K) (σ τ : State K)
    (hf : prog σ.pc = some .ecall) (n : Nat)
    (hrun : run prog w n σ = some τ) : τ = σ ∧ ¬ Halted prog τ := by
  have hτ : τ = σ := by
    cases n with
    | zero => simpa [run] using hrun.symm
    | succ m =>
      have hpc : σ.pc.toNat % 4 = 0 := by
        simp only [run] at hrun
        cases hs : step prog w σ with
        | none => simp [hs] at hrun
        | some σ₁ => exact ((step_eq_some_iff prog w σ σ₁).mp hs).1
      rw [run_ecall prog w σ hpc hf, Option.some.injEq] at hrun
      exact hrun.symm
  subst hτ
  exact ⟨rfl, not_halted_ecall prog _ hf⟩

/-- Running `m + n` cycles runs `m` cycles and then `n` more. -/
theorem run_add_cycles (prog : Program) (w : Window K) (m n : Nat) (σ : State K) :
    run prog w (m + n) σ = run prog w m σ >>= run prog w n := by
  induction m generalizing σ with
  | zero => simp [run]
  | succ m ih =>
    rw [Nat.add_right_comm, run, run]
    cases step prog w σ with
    | none => rfl
    | some σ₁ => exact ih σ₁

/-- A run that reaches a four-aligned `ECALL` after `m` cycles returns that state at every
later length, and the state is not `Halted`. A run that reaches `ECALL` never halts. -/
theorem run_reaches_ecall (prog : Program) (w : Window K) (σ₀ σ : State K) (m : Nat)
    (hreach : run prog w m σ₀ = some σ) (hpc : σ.pc.toNat % 4 = 0)
    (hf : prog σ.pc = some .ecall) (n : Nat) :
    run prog w (m + n) σ₀ = some σ ∧ ¬ Halted prog σ := by
  refine ⟨?_, not_halted_ecall prog σ hf⟩
  rw [run_add_cycles, hreach]
  exact run_ecall prog w σ hpc hf n

end BinaryJoltQed.Rv64i
