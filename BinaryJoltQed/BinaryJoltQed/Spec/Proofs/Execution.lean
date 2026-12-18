import BinaryJoltQed.Run.State
import BinaryJoltQed.Refinement.Store.Execute
import BinaryJoltQed.Refinement.NonAccess

/-!
# Reconstructing a machine step from the observed Sail successor

The Sail model enables two-byte targets. We first simulate execution using only the
encoded low bit of a branch or jump. The next listed PC then supplies four-byte alignment.
Code preservation is checked separately against the observed memory after the step.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Spec

open Rv64i
open private execute_simulates fetch_decode Represents.finish
  from BinaryJoltQed.Refinement.Simulation

variable {K : ℕ} {prog : Program} {image : ℕ → Option (BitVec 8)}
  {w : Window K} {σ τ : State K} {s t : SailState}

/-- An encoded PC-relative offset preserves the low zero bit. -/
private theorem targetEven {n : ℕ} {pc : Word} {imm : BitVec n}
    (hpc : pc.toNat % 4 = 0) (hn : 0 < n) (hoff : imm.getLsbD 0 = false) :
    (pc + sext imm).getLsbD 0 = false := by
  have he : (sext imm).getLsbD 0 = false := by
    rw [sext, BitVec.getLsbD_signExtend]
    simp only [hn, ↓reduceIte, hoff, show 0 < 64 by decide, Bool.and_false]
  simp [BitVec.getLsbD, Nat.testBit_zero, BitVec.toNat_add] at he ⊢
  omega

/-- Control transfers need only halfword alignment until the successor is fetched. -/
private theorem baseExecution (i : Instr) (hi : i.inS1 = true)
    (hsys : i ≠ .ecall ∧ i.isHalt = false) (he : exec w i σ = some τ)
    (hpc : σ.pc.toNat % 4 = 0) (hoff : Run.evenOffset i = true) :
    ExecuteSimulates prog image w σ τ i := by
  intro ast s h ha hn
  by_cases halign : τ.pc.toNat % 4 = 0
  · exact execute_simulates i ast h ha hi hsys hn he halign
  have fall : τ.pc ≠ σ.pc + 4 := by
    intro same
    rw [same, BitVec.toNat_add] at halign
    change ¬(σ.pc.toNat + 4) % 2 ^ 64 % 4 = 0 at halign
    omega
  cases i with
  | jal rd imm =>
    simp only [exec, Option.some.injEq] at he
    subst τ
    have hoff := (Bool.not_eq_true' _).mp hoff
    simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
    subst ast
    refine ⟨_, execute_jal_run s h.inv rd imm σ.pc (σ.pc + 4) h.pc hn (targetEven hpc (by decide) hoff), ?_, ?_⟩
    · simpa only [write_restore_pc] using
        (h.setAux Register.nextPC (σ.pc + sext imm) (Or.inl rfl)).write rd (σ.pc + 4)
    · exact (write_get _ rd (σ.pc + 4) Register.nextPC (by simp [Gpr, Step.JoltWritable])).trans
        Std.ExtDHashMap.get?_insert_self
  | jalr rd rs1 imm =>
    simp only [exec, Option.some.injEq] at he
    subst τ
    simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
    subst ast
    refine ⟨_, execute_jalr_run s h.inv rs1 rd imm (σ.read rs1) (σ.pc + 4) (h.read rs1) hn, ?_, ?_⟩
    · simpa only [write_restore_pc] using
        (h.setAux Register.nextPC ((σ.read rs1 + sext imm) &&& ~~~1#64) (Or.inl rfl)).write rd (σ.pc + 4)
    · exact (write_get _ rd (σ.pc + 4) Register.nextPC (by simp [Gpr, Step.JoltWritable])).trans
        Std.ExtDHashMap.get?_insert_self
  | branch op rs1 rs2 imm =>
    simp only [exec, Option.some.injEq] at he
    subst τ
    have hoff := (Bool.not_eq_true' _).mp hoff
    have ht : op.taken (σ.read rs1) (σ.read rs2) = true →
        (σ.pc + sext imm).getLsbD 0 = false := by
      exact fun _ => targetEven hpc (by decide) hoff
    cases op with
    | beq =>
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      refine ⟨_, execute_beq_run s h.inv rs1 rs2 imm (σ.read rs1) (σ.read rs2) σ.pc
        (h.read rs1) (h.read rs2) h.pc ht, ?_, ?_⟩
      · split
        · exact h.setAux Register.nextPC _ (Or.inl rfl)
        · exact h
      · split
        · exact Std.ExtDHashMap.get?_insert_self
        · exact hn
    | bne =>
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      refine ⟨_, execute_bne_run s h.inv rs1 rs2 imm (σ.read rs1) (σ.read rs2) σ.pc
        (h.read rs1) (h.read rs2) h.pc ht, ?_, ?_⟩
      · split
        · exact h.setAux Register.nextPC _ (Or.inl rfl)
        · exact h
      · split
        · exact Std.ExtDHashMap.get?_insert_self
        · exact hn
    | blt =>
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      refine ⟨_, execute_blt_run s h.inv rs1 rs2 imm (σ.read rs1) (σ.read rs2) σ.pc
        (h.read rs1) (h.read rs2) h.pc ht, ?_, ?_⟩
      · split
        · exact h.setAux Register.nextPC _ (Or.inl rfl)
        · exact h
      · split
        · exact Std.ExtDHashMap.get?_insert_self
        · exact hn
    | bge =>
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      refine ⟨_, execute_bge_run s h.inv rs1 rs2 imm (σ.read rs1) (σ.read rs2) σ.pc
        (h.read rs1) (h.read rs2) h.pc ht, ?_, ?_⟩
      · split
        · exact h.setAux Register.nextPC _ (Or.inl rfl)
        · exact h
      · split
        · exact Std.ExtDHashMap.get?_insert_self
        · exact hn
    | bltu =>
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      refine ⟨_, execute_bltu_run s h.inv rs1 rs2 imm (σ.read rs1) (σ.read rs2) σ.pc
        (h.read rs1) (h.read rs2) h.pc ht, ?_, ?_⟩
      · split
        · exact h.setAux Register.nextPC _ (Or.inl rfl)
        · exact h
      · split
        · exact Std.ExtDHashMap.get?_insert_self
        · exact hn
    | bgeu =>
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      refine ⟨_, execute_bgeu_run s h.inv rs1 rs2 imm (σ.read rs1) (σ.read rs2) σ.pc
        (h.read rs1) (h.read rs2) h.pc ht, ?_, ?_⟩
      · split
        · exact h.setAux Register.nextPC _ (Or.inl rfl)
        · exact h
      · split
        · exact Std.ExtDHashMap.get?_insert_self
        · exact hn
  | op _ _ _ _ | opW _ _ _ _ | lui _ _ | auipc _ _ | opImm _ _ _ _ | addiw _ _ _ | fence =>
    cases he
    exact (fall rfl).elim
  | _ => simp [Instr.inS1, Instr.isHalt] at hi hsys

/-- Ignore the code invariant while executing a store, before checking its final memory. -/
private theorem withoutCode (h : Represents prog image w σ s) :
    Represents (fun _ => none) image w σ s :=
  ⟨h.pc, h.regs, h.ram, by simp, by simp [CodeIntact], h.inv, h.misa, h.htif, h.pma,
    h.window, h.mprv⟩

/-- The four instruction classes all simulate once the access is known to fit. -/
private theorem executeWithoutCode (i : Instr) (hsys : i ≠ .ecall ∧ i.isHalt = false)
    (he : exec w i σ = some τ) (hpc : σ.pc.toNat % 4 = 0) (hoff : Run.evenOffset i = true) :
    ExecuteSimulates (fun _ => none) image w σ τ i := by
  rcases Instr.inS1_or_inS2_or_isAccess_or_inM i with hi | hi | hi | hi
  · exact baseExecution i hi hsys he hpc hoff
  · exact execute_simulates_shift i hi he
  · cases i with
    | load op rd rs1 imm => exact execute_simulates_load op rd rs1 imm he
    | store op rs2 rs1 imm =>
      exact execute_simulates_store op rs2 rs1 imm he (by simp [KeepsWords, CodeWord])
    | _ => simp [Instr.isAccess] at hi
  · exact execute_simulates_m i hi he

/-- Determinism identifies the observed Sail successor, including every RAM byte. -/
theorem observedSuccessor (h : Represents prog image w σ s) (i : Instr)
    (hf : prog σ.pc = some i) (hsys : i ≠ .ecall ∧ i.isHalt = false)
    (he : exec w i σ = some τ) (hpc : σ.pc.toNat % 4 = 0) (hoff : Run.evenOffset i = true)
    (hs : try_step 0 false s = .ok false t) (intact : CodeIntact prog image t) :
    Represents prog image w τ t := by
  have ne : i ≠ .success := by rintro rfl; cases hsys.2
  obtain ⟨inc, hinc⟩ := WholeRun.exists_should_inc s h.inv
  obtain ⟨bits, ast, ha, hfetch, hdecode⟩ := fetch_decode hpc h i hf ne inc
  have hn : (Step.preludeState s inc σ.pc 4).regs.get? Register.nextPC = some (σ.pc + 4) :=
    Std.ExtDHashMap.get?_insert_self
  obtain ⟨u, hu, hru, hnu⟩ := executeWithoutCode i hsys he hpc hoff ast _
    (withoutCode (h.prelude inc)) ha hn
  obtain ⟨v, hv, hr⟩ := Represents.finish hru (zero_extend (m := 32) bits) τ.pc hnu
  rw [Step.try_step_base 0 s h.inv inc hinc σ.pc h.pc bits ast hfetch hdecode] at hs
  unfold Step.executeAndFinish Step.executeFull at hs
  simp only [bind, EStateM.bind, hu, RETIRE_SUCCESS, pure, EStateM.pure] at hs
  obtain ⟨_, rfl⟩ := eStateM_deterministic hs hv
  exact ⟨hr.pc, hr.regs, hr.ram, h.code, intact, hr.inv, hr.misa, hr.htif, hr.pma,
    hr.window, hr.mprv⟩

end BinaryJoltQed.Spec
