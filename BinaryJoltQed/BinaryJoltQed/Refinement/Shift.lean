import BinaryJoltQed.Refinement.Simulation
import BinaryJoltQed.Refinement.Shift.Execute

/-!
# `step_refines_shift` and `step_of_sail_shift` relate machine and Sail steps for the twelve shifts

`Instr.inS2` selects SLL, SRL, SRA, SLLW, SRLW, SRAW and their immediate forms.
`execute_simulates_shift` proves `ExecuteSimulates` for every shift. Given matching states
and a listed shift, `step_refines_shift` maps a machine step to a Sail `try_step` that returns
`false` and preserves `Represents`. The converse also assumes `Program.Aligned` and `StaysInside`.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Rv64i

variable {K : Nat} {prog : Program} {image : Nat → Option (BitVec 8)}
  {w : Window K} {σ τ : State K}

/-- Sail's `execute` simulates every shift instruction. Sail's step prelude sets nextPC to the
fall-through PC `σ.pc + 4`. `execute` then retires, writes the machine's destination value and
leaves nextPC unchanged, which is the machine's successor PC. Retirement in
`try_step_simulates_of` (`Refinement/Simulation.lean:382`) later installs nextPC in PC. -/
theorem execute_simulates_shift (i : Instr) (hi : i.inS2 = true)
    (he : exec w i σ = some τ) : ExecuteSimulates prog image w σ τ i := by
  intro ast s h ha hn
  cases i with
  | shiftImm op rd rs1 shamt =>
    cases op with
    | slli =>
      simp only [exec, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_slli_run s rs1 rd shamt (σ.read rs1) (h.read rs1),
        writeback_simulates h rd (ShiftImmOp.eval .slli (σ.read rs1) shamt.toNat) hn⟩
    | srli =>
      simp only [exec, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_srli_run s rs1 rd shamt (σ.read rs1) (h.read rs1),
        writeback_simulates h rd (ShiftImmOp.eval .srli (σ.read rs1) shamt.toNat) hn⟩
    | srai =>
      simp only [exec, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_srai_run s rs1 rd shamt (σ.read rs1) (h.read rs1),
        writeback_simulates h rd (ShiftImmOp.eval .srai (σ.read rs1) shamt.toNat) hn⟩
  | shiftImmW op rd rs1 shamt =>
    cases op with
    | slliw =>
      simp only [exec, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_slliw_run s rs1 rd shamt (σ.read rs1) (h.read rs1),
        writeback_simulates h rd (ShiftImmWOp.eval .slliw (σ.read rs1) shamt.toNat) hn⟩
    | srliw =>
      simp only [exec, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_srliw_run s rs1 rd shamt (σ.read rs1) (h.read rs1),
        writeback_simulates h rd (ShiftImmWOp.eval .srliw (σ.read rs1) shamt.toNat) hn⟩
    | sraiw =>
      simp only [exec, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_sraiw_run s rs1 rd shamt (σ.read rs1) (h.read rs1),
        writeback_simulates h rd (ShiftImmWOp.eval .sraiw (σ.read rs1) shamt.toNat) hn⟩
  | op op rd rs1 rs2 =>
    cases op with
    | sll =>
      simp only [exec, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_sll_run s rs1 rs2 rd (σ.read rs1) (σ.read rs2) (h.read rs1) (h.read rs2),
        writeback_simulates h rd (RegOp.eval .sll (σ.read rs1) (σ.read rs2)) hn⟩
    | srl =>
      simp only [exec, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_srl_run s rs1 rs2 rd (σ.read rs1) (σ.read rs2) (h.read rs1) (h.read rs2),
        writeback_simulates h rd (RegOp.eval .srl (σ.read rs1) (σ.read rs2)) hn⟩
    | sra =>
      simp only [exec, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_sra_run s rs1 rs2 rd (σ.read rs1) (σ.read rs2) (h.read rs1) (h.read rs2),
        writeback_simulates h rd (RegOp.eval .sra (σ.read rs1) (σ.read rs2)) hn⟩
    | _ => simp [Instr.inS2] at hi
  | opW op rd rs1 rs2 =>
    cases op with
    | sllw =>
      simp only [exec, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_sllw_run s rs1 rs2 rd (σ.read rs1) (σ.read rs2) (h.read rs1) (h.read rs2),
        writeback_simulates h rd (RegWOp.eval .sllw (σ.read rs1) (σ.read rs2)) hn⟩
    | srlw =>
      simp only [exec, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_srlw_run s rs1 rs2 rd (σ.read rs1) (σ.read rs2) (h.read rs1) (h.read rs2),
        writeback_simulates h rd (RegWOp.eval .srlw (σ.read rs1) (σ.read rs2)) hn⟩
    | sraw =>
      simp only [exec, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_sraw_run s rs1 rs2 rd (σ.read rs1) (σ.read rs2) (h.read rs1) (h.read rs2),
        writeback_simulates h rd (RegWOp.eval .sraw (σ.read rs1) (σ.read rs2)) hn⟩
    | _ => simp [Instr.inS2] at hi
  | _ => simp [Instr.inS2] at hi

/-- No shift instruction is the success halt. -/
theorem ne_success_of_inS2 {i : Instr} (hi : i.inS2 = true) : i ≠ .success := by
  rintro rfl
  simp [Instr.inS2] at hi

/-- A machine step of a shift gives a Sail `try_step` that returns `false` and preserves
`Represents`. -/
theorem step_refines_shift {prog : Program} {image : Nat → Option (BitVec 8)}
    {w : Window K} {σ σ' : State K} {s : SailState} {i : Instr}
    (hrep : Represents prog image w σ s)
    (hfetch : prog σ.pc = some i) (hi : i.inS2 = true)
    (hstep : step prog w σ = some σ') :
    ∃ s', try_step 0 false s = .ok false s' ∧ Represents prog image w σ' s' := by
  obtain ⟨hpc, j, hj, he, -, -⟩ := (step_eq_some_iff prog w σ σ').mp hstep
  have hij := Option.some.inj (hfetch.symm.trans hj)
  subst j
  exact try_step_simulates_of hpc hrep i hfetch (ne_success_of_inS2 hi)
    (execute_simulates_shift i hi he)

/-- A Sail step of a shift instruction whose machine successor stays inside the program is a
machine step: `Program.Aligned` supplies both PC alignments, and the Sail state represents the
machine's successor with the hart still active. -/
theorem step_of_sail_shift {prog : Program} {image : Nat → Option (BitVec 8)}
    {w : Window K} {σ : State K} {s s' : SailState} {i : Instr} {r : Bool}
    (hprog : prog.Aligned) (hrep : Represents prog image w σ s)
    (hfetch : prog σ.pc = some i) (hi : i.inS2 = true)
    (hsail : try_step 0 false s = .ok r s') (hin : StaysInside prog w σ i) :
    ∃ σ', step prog w σ = some σ' ∧ Represents prog image w σ' s' ∧ r = false := by
  obtain ⟨τ, he, hsucc⟩ := hin
  obtain ⟨j, hj⟩ := Option.isSome_iff_exists.mp hsucc
  have hpc := (hprog σ.pc i hfetch).1
  have halign := (hprog τ.pc j hj).1
  obtain ⟨t, ht, hrt⟩ := try_step_simulates_of hpc hrep i hfetch (ne_success_of_inS2 hi)
    (execute_simulates_shift i hi he)
  obtain ⟨hr, rfl⟩ := eStateM_deterministic hsail ht
  exact ⟨τ, (step_eq_some_iff prog w σ τ).mpr ⟨hpc, i, hfetch, he, halign, hsucc⟩, hrt, hr⟩

end BinaryJoltQed.Rv64i
