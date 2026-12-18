import BinaryJoltQed.Refinement.Load.Execute

/-!
`step_refines_load` and `step_of_sail_load`, for the loads LB, LH, LW, LD, LBU, LHU and LWU
(`Instr.load`).
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Rv64i

variable {K : Nat}

theorem step_refines_load {prog : Program} {image : Nat → Option (BitVec 8)}
    {w : Window K} {σ σ' : State K} {s : SailState} {i : Instr}
    (hrep : Represents prog image w σ s)
    (hfetch : prog σ.pc = some i) (hi : i.isAccess = true) (hload : i.isStore = false)
    (hstep : step prog w σ = some σ') :
    ∃ s', try_step 0 false s = .ok false s' ∧ Represents prog image w σ' s' := by
  obtain ⟨hpc, j, hj, he, -, -⟩ := (step_eq_some_iff prog w σ σ').mp hstep
  have hij := Option.some.inj (hfetch.symm.trans hj)
  subst j
  cases i with
  | load op rd rs1 imm =>
    exact try_step_simulates_of hpc hrep _ hfetch (by simp)
      (execute_simulates_load op rd rs1 imm he)
  | store => simp [Instr.isStore] at hload
  | _ => simp [Instr.isAccess] at hi

theorem step_of_sail_load {prog : Program} {image : Nat → Option (BitVec 8)}
    {w : Window K} {σ : State K} {s s' : SailState} {i : Instr} {r : Bool}
    (hprog : prog.Aligned) (hrep : Represents prog image w σ s)
    (hfetch : prog σ.pc = some i) (hi : i.isAccess = true) (hload : i.isStore = false)
    (hsail : try_step 0 false s = .ok r s') (hin : StaysInside prog w σ i) :
    ∃ σ', step prog w σ = some σ' ∧ Represents prog image w σ' s' ∧ r = false := by
  obtain ⟨τ, he, hsucc⟩ := hin
  obtain ⟨j, hj⟩ := Option.isSome_iff_exists.mp hsucc
  have hpc := (hprog σ.pc i hfetch).1
  have halign := (hprog τ.pc j hj).1
  cases i with
  | load op rd rs1 imm =>
    obtain ⟨t, ht, hrt⟩ := try_step_simulates_of hpc hrep _ hfetch (by simp)
      (execute_simulates_load op rd rs1 imm he)
    obtain ⟨hr, rfl⟩ := eStateM_deterministic hsail ht
    exact ⟨τ, (step_eq_some_iff prog w σ τ).mpr ⟨hpc, _, hfetch, he, halign, hsucc⟩, hrt, hr⟩
  | store => simp [Instr.isStore] at hload
  | _ => simp [Instr.isAccess] at hi

end BinaryJoltQed.Rv64i
