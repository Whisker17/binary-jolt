import BinaryJoltQed.Machine.Run.Statements
import BinaryJoltQed.Run.Sail.Offset
import BinaryJoltQed.Run.Sail.Protected

/-!
# Retirement at a represented PC, independently of the next fetch

A successful Sail retirement gives the machine's next program counter and RAM even when a
store changes the code.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

namespace BinaryJoltQed.Machine.Run

open BinaryJoltQed.Rv64i
open private fetch_decode Represents.finish execute_simulates aligned_even
  from BinaryJoltQed.Refinement.Simulation

variable {K : ℕ} {prog : Program} {image : ℕ → Option (BitVec 8)} {w : Window K}
  {σ τ : State K} {s t : SailState} {i : Instr}

/-- The active hart returns the retirement event before the counter and PC updates. -/
private theorem active_retired (inv : Step.StepInvariant s) (pc : Word)
    (hpc : s.regs.get? Register.PC = some pc) (bits : BitVec 32) (ast : instruction)
    (hf : fetch () s = .ok (.F_Base bits) s) (hd : ext_decode bits s = .ok ast s)
    (he : execute ast (Step.setReg s Register.nextPC (BitVec.addInt pc 4)) =
      .ok RETIRE_SUCCESS t) :
    run_hart_active 0 s =
      .ok (.Step_Execute (.Retire_Success (), zero_extend (m := 32) bits)) t := by
  unfold run_hart_active SailME.run Sail.ConcurrencyInterfaceV1.PreSail.PreSailME.run
  simp only [bind, EStateM.bind, Step.writeReg_run, ExceptT.run, ExceptT.mk, ExceptT.bind,
    ExceptT.bindCont, ExceptT.pure, ExceptT.lift, liftM, monadLift, MonadLift.monadLift,
    EStateM.map, Functor.map, pure, readReg_eq_of_get? Register.cur_privilege s _ inv.machine,
    Step.dispatchInterrupt_run _ inv, hf, ext_fetch_hook, hd, Step.is_landing_pad_expected_run _ inv,
    get_config_print_instr, readReg_eq_of_get? Register.PC s pc hpc, is_lpad_instruction,
    Bool.false_eq_true, ↓reduceIte, Bool.false_and, he, RETIRE_SUCCESS]
  rfl

/-- Sail's compressed-instruction support only requires an even jump target. -/
private theorem control_simulation (hpc : σ.pc.toNat % 4 = 0)
    (offset : BinaryJoltQed.Run.evenOffset i = true)
    (control : match i with | .jal .. | .jalr .. | .branch .. => True | _ => False)
    (he : exec w i σ = some τ) : ExecuteSimulates prog image w σ τ i := by
  intro ast s h ha hn
  have even := aligned_even _ hpc
  cases i with
  | jal rd imm =>
    simp only [exec, Option.some.injEq] at he
    subst τ
    simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
    subst ast
    have target : (σ.pc + sext imm).getLsbD 0 = false := by
      simp [BinaryJoltQed.Run.evenOffset] at offset
      rw [BitVec.getLsbD_add (by decide), even]
      simp [sext, BitVec.getElem_signExtend, offset]
    refine ⟨_, execute_jal_run s h.inv rd imm σ.pc (σ.pc + 4) h.pc hn target, ?_, ?_⟩
    · simpa only [write_restore_pc] using
        (h.setAux Register.nextPC (σ.pc + sext imm) (Or.inl rfl)).write rd (σ.pc + 4)
    · exact (write_get _ rd (σ.pc + 4) Register.nextPC (by simp [Gpr, Step.JoltWritable])).trans
        Std.ExtDHashMap.get?_insert_self
  | jalr rd rs1 imm =>
    simp only [exec, Option.some.injEq] at he
    subst τ
    simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
    subst ast
    refine ⟨_, execute_jalr_run s h.inv rs1 rd imm _ _ (h.read rs1) hn, ?_, ?_⟩
    · simpa only [write_restore_pc] using
        (h.setAux Register.nextPC ((σ.read rs1 + sext imm) &&& ~~~1#64) (Or.inl rfl)).write rd
          (σ.pc + 4)
    · exact (write_get _ rd (σ.pc + 4) Register.nextPC (by simp [Gpr, Step.JoltWritable])).trans
        Std.ExtDHashMap.get?_insert_self
  | branch op rs1 rs2 imm =>
    simp only [exec, Option.some.injEq] at he
    subst τ
    have target : (σ.pc + sext imm).getLsbD 0 = false := by
      simp [BinaryJoltQed.Run.evenOffset] at offset
      rw [BitVec.getLsbD_add (by decide), even]
      simp [sext, BitVec.getElem_signExtend, offset]
    have result (e : execute ast s = .ok RETIRE_SUCCESS
        (if op.taken (σ.read rs1) (σ.read rs2)
          then Step.setReg s Register.nextPC (σ.pc + sext imm) else s)) :
        ∃ u, execute ast s = .ok RETIRE_SUCCESS u ∧ Represents prog image w σ u ∧
          u.regs.get? Register.nextPC = some
            (if op.taken (σ.read rs1) (σ.read rs2) then σ.pc + sext imm else σ.pc + 4) := by
      refine ⟨_, e, ?_⟩
      split
      · exact ⟨h.setAux _ _ (Or.inl rfl), Std.ExtDHashMap.get?_insert_self⟩
      · exact ⟨h, hn⟩
    apply result
    cases op <;> simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha <;> subst ast
    · exact execute_beq_run s h.inv rs1 rs2 imm _ _ _ (h.read rs1) (h.read rs2) h.pc (fun _ => target)
    · exact execute_bne_run s h.inv rs1 rs2 imm _ _ _ (h.read rs1) (h.read rs2) h.pc (fun _ => target)
    · exact execute_blt_run s h.inv rs1 rs2 imm _ _ _ (h.read rs1) (h.read rs2) h.pc (fun _ => target)
    · exact execute_bge_run s h.inv rs1 rs2 imm _ _ _ (h.read rs1) (h.read rs2) h.pc (fun _ => target)
    · exact execute_bltu_run s h.inv rs1 rs2 imm _ _ _ (h.read rs1) (h.read rs2) h.pc (fun _ => target)
    · exact execute_bgeu_run s h.inv rs1 rs2 imm _ _ _ (h.read rs1) (h.read rs2) h.pc (fun _ => target)
  | _ => contradiction

/-- Execute uses the decoded offset for jumps and the aligned fall-through for ordinary rows. -/
private theorem simulate_exec (pc : σ.pc.toNat % 4 = 0)
    (offset : BinaryJoltQed.Run.evenOffset i = true) (sys : i ≠ .ecall ∧ i.isHalt = false)
    (he : exec w i σ = some τ) (keep : KeepsWords (CodeWord prog w) σ τ) :
    ExecuteSimulates prog image w σ τ i := by
  cases hm : i.inM with
  | true => exact execute_simulates_m i hm he
  | false =>
    rcases i.inS1_or_inS2_or_isAccess hm with hi | hi | hi
    · by_cases align : τ.pc.toNat % 4 = 0
      · exact fun ast _ h ha hn => execute_simulates i ast h ha hi sys hn he align
      apply control_simulation pc offset _ he
      have next : (σ.pc + 4).toNat % 4 = 0 := by
        rw [BitVec.toNat_add, show (4 : Word).toNat = 4 from rfl]
        omega
      cases i <;> first | trivial |
        (simp only [exec, Option.some.injEq] at he; subst τ; exact align next)
    · exact execute_simulates_shift i hi he
    · cases i with
      | load op rd rs1 imm => exact execute_simulates_load op rd rs1 imm he
      | store op rs2 rs1 imm => exact execute_simulates_store op rs2 rs1 imm he keep
      | _ => contradiction

/-- Fetch with the full image, then retain just the code invariant needed after execution. -/
theorem retire_with_code {retained : Program} (rep : Represents prog image w σ s)
    (sub : Represents retained image w σ s) (pc : σ.pc.toNat % 4 = 0)
    (fetch : prog σ.pc = some i) (sys : i ≠ .ecall ∧ i.isHalt = false)
    (he : exec w i σ = some τ) (keep : KeepsWords (CodeWord retained w) σ τ) :
    ∃ t, SailRetires s t ∧ Represents retained image w τ t := by
  have hs : i ≠ .success := by rintro rfl; contradiction
  obtain ⟨_, _, _, _, _, _, _, _, _, dec, _⟩ := rep.code _ _ fetch
  obtain ⟨inc, hinc⟩ := WholeRun.exists_should_inc s rep.inv
  obtain ⟨bits, ast, ha, hf, hd⟩ := fetch_decode pc rep i fetch hs inc
  have pre := sub.prelude inc
  obtain ⟨u, hu, ru, nu⟩ := simulate_exec pc (BinaryJoltQed.Run.evenOffset_of_sourceDecodes dec)
    sys he keep ast _ pre ha Std.ExtDHashMap.get?_insert_self
  obtain ⟨t, ht, rt⟩ := Represents.finish ru (zero_extend (m := 32) bits) τ.pc nu
  refine ⟨t, ⟨?_, .Machine, inc, zero_extend (m := 32) bits, u, rep.inv.machine, rep.inv.active, hinc, ?_⟩, rt⟩
  · rw [Step.try_step_base 0 s rep.inv inc hinc σ.pc rep.pc bits ast hf hd]
    unfold Step.executeAndFinish Step.executeFull
    simp only [bind, EStateM.bind, hu, RETIRE_SUCCESS, pure, EStateM.pure]
    exact ht
  · have flag := rep.setAux Register.minstret_increment inc (Or.inr (Or.inl rfl))
    exact active_retired flag.inv _ flag.pc bits ast hf hd hu

/-- For a represented base register, window admission is equivalent to successful execution. -/
theorem access_iff_exec (rep : Represents prog image w σ s) (i : Instr) :
    AccessInWindow w s i ↔ ∃ τ, exec w i σ = some τ := by
  cases i <;> try exact ⟨fun _ => ⟨_, rfl⟩, fun _ => trivial⟩
  case load op rd rs imm =>
    simp [AccessInWindow, rep.read, exec, Option.isSome_iff_exists, Option.bind_eq_some_iff]
  case store op src rs imm =>
    simp only [AccessInWindow, rep.read, EStateM.Result.ok.injEq, and_true, exists_eq_left',
      exec, Option.bind_eq_bind]
    cases w.locate (σ.read rs + sext imm) op.width with
    | none => simp
    | some p => obtain ⟨k, off⟩ := p; simp; split <;> simp

/-- Ignoring code after fetch gives the successor PC and RAM even for a self-modifying store. -/
theorem retired_state (rep : Represents prog image w σ s) (pc : σ.pc.toNat % 4 = 0)
    (fetch : prog σ.pc = some i) (sys : i ≠ .ecall ∧ i.isHalt = false)
    (access : AccessInWindow w s i) (ret : SailRetires s t) :
    ∃ τ, exec w i σ = some τ ∧ Represents (fun _ => none) image w τ t := by
  obtain ⟨τ, he⟩ := (access_iff_exec rep i).mp access
  have sub : Represents (fun _ => none) image w σ s :=
    { rep with code := by simp, intact := by simp [CodeIntact] }
  obtain ⟨u, hu, ru⟩ := retire_with_code rep sub pc fetch sys he (by simp [KeepsWords, CodeWord])
  obtain ⟨_, rfl⟩ := eStateM_deterministic ret.1 hu.1
  exact ⟨τ, he, ru⟩

end BinaryJoltQed.Machine.Run
