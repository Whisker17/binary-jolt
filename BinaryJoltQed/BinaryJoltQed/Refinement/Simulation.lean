import BinaryJoltQed.Refinement.Execute
import BinaryJoltQed.Refinement.Preservation
import BinaryJoltQed.Hart.Run

/-!
The instruction-level simulation and the fetch, prelude, and finish that turn it
into one Sail step. The instruction result determines all post-state registers.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Rv64i

variable {K : Nat} {prog : Program} {image : Nat → Option (BitVec 8)}
  {w : Window K} {σ τ : State K} {s : SailState}

/-- Fetch and jump alignment checks use the low bit of a four-byte-aligned PC. -/
private theorem aligned_even (pc : Word) (h : pc.toNat % 4 = 0) : pc.getLsbD 0 = false := by
  have h2 : pc.toNat % 2 = 0 := by omega
  simp [BitVec.getLsbD, Nat.testBit_zero, h2]

/-- A writeback instruction preserves the relation and the prelude's fall-through nextPC. -/
theorem writeback_simulates (h : Represents prog image w σ s) (rd : Reg) (v : Word)
    (hn : s.regs.get? Register.nextPC = some (σ.pc + 4)) :
    Represents prog image w { σ.next rd v with pc := σ.pc } (stateAfterWrite s (.Regidx rd) v) ∧
      (stateAfterWrite s (.Regidx rd) v).regs.get? Register.nextPC = some (σ.next rd v).pc := by
  constructor
  · simpa only [State.next, write_restore_pc] using h.write rd v
  · simpa only [State.next] using
      (write_get s rd v Register.nextPC (by simp [Gpr, Step.JoltWritable])).trans hn

/-- Executing the AST of a non-system instruction in `Instr.inS1` produces the machine's
registers and RAM, leaves its old architectural PC, and places the machine's successor in
nextPC. -/
private theorem execute_simulates (i : Instr) (ast : instruction)
    (h : Represents prog image w σ s) (ha : Matches i ast) (hi : i.inS1 = true)
    (hsys : i ≠ .ecall ∧ i.isHalt = false)
    (hn : s.regs.get? Register.nextPC = some (σ.pc + 4))
    (he : exec w i σ = some τ) (halign : τ.pc.toNat % 4 = 0) :
    ∃ t, execute ast s = .ok RETIRE_SUCCESS t ∧
      Represents prog image w { τ with pc := σ.pc } t ∧
      t.regs.get? Register.nextPC = some τ.pc := by
  cases i with
  | lui rd imm =>
    simp only [exec, Option.some.injEq] at he
    subst τ
    simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
    subst ast
    exact ⟨_, execute_lui_run s rd imm, writeback_simulates h rd (upper imm) hn⟩
  | auipc rd imm =>
    simp only [exec, Option.some.injEq] at he
    subst τ
    simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
    subst ast
    exact ⟨_, execute_auipc_run s rd imm σ.pc h.pc, writeback_simulates h rd (σ.pc + upper imm) hn⟩
  | addiw rd rs1 imm =>
    simp only [exec, Option.some.injEq] at he
    subst τ
    simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
    subst ast
    exact ⟨_, execute_addiw_run s rs1 rd imm (σ.read rs1) (h.read rs1), writeback_simulates h rd (word32 (σ.read rs1 + sext imm)) hn⟩
  | opImm op rd rs1 imm =>
    cases op with
    | addi =>
      simp only [exec, ImmOp.eval, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_addi_run s rs1 rd imm (σ.read rs1) (h.read rs1), writeback_simulates h rd (σ.read rs1 + sext imm) hn⟩
    | slti =>
      simp only [exec, ImmOp.eval, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_slti_run s rs1 rd imm (σ.read rs1) (h.read rs1), writeback_simulates h rd (ofBool ((σ.read rs1).slt (sext imm))) hn⟩
    | sltiu =>
      simp only [exec, ImmOp.eval, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_sltiu_run s rs1 rd imm (σ.read rs1) (h.read rs1), writeback_simulates h rd (ofBool ((σ.read rs1).ult (sext imm))) hn⟩
    | xori =>
      simp only [exec, ImmOp.eval, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_xori_run s rs1 rd imm (σ.read rs1) (h.read rs1), writeback_simulates h rd (σ.read rs1 ^^^ sext imm) hn⟩
    | ori =>
      simp only [exec, ImmOp.eval, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_ori_run s rs1 rd imm (σ.read rs1) (h.read rs1), writeback_simulates h rd (σ.read rs1 ||| sext imm) hn⟩
    | andi =>
      simp only [exec, ImmOp.eval, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_andi_run s rs1 rd imm (σ.read rs1) (h.read rs1), writeback_simulates h rd (σ.read rs1 &&& sext imm) hn⟩
  | op op rd rs1 rs2 =>
    cases op with
    | add =>
      simp only [exec, RegOp.eval, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_add_run s rs1 rs2 rd (σ.read rs1) (σ.read rs2) (h.read rs1) (h.read rs2), writeback_simulates h rd (σ.read rs1 + σ.read rs2) hn⟩
    | sub =>
      simp only [exec, RegOp.eval, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_sub_run s rs1 rs2 rd (σ.read rs1) (σ.read rs2) (h.read rs1) (h.read rs2), writeback_simulates h rd (σ.read rs1 - σ.read rs2) hn⟩
    | sll =>
      simp [Instr.inS1] at hi
    | slt =>
      simp only [exec, RegOp.eval, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_slt_run s rs1 rs2 rd (σ.read rs1) (σ.read rs2) (h.read rs1) (h.read rs2), writeback_simulates h rd (ofBool ((σ.read rs1).slt (σ.read rs2))) hn⟩
    | sltu =>
      simp only [exec, RegOp.eval, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_sltu_run s rs1 rs2 rd (σ.read rs1) (σ.read rs2) (h.read rs1) (h.read rs2), writeback_simulates h rd (ofBool ((σ.read rs1).ult (σ.read rs2))) hn⟩
    | xor =>
      simp only [exec, RegOp.eval, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_xor_run s rs1 rs2 rd (σ.read rs1) (σ.read rs2) (h.read rs1) (h.read rs2), writeback_simulates h rd (σ.read rs1 ^^^ σ.read rs2) hn⟩
    | srl =>
      simp [Instr.inS1] at hi
    | sra =>
      simp [Instr.inS1] at hi
    | or =>
      simp only [exec, RegOp.eval, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_or_run s rs1 rs2 rd (σ.read rs1) (σ.read rs2) (h.read rs1) (h.read rs2), writeback_simulates h rd (σ.read rs1 ||| σ.read rs2) hn⟩
    | and =>
      simp only [exec, RegOp.eval, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_and_run s rs1 rs2 rd (σ.read rs1) (σ.read rs2) (h.read rs1) (h.read rs2), writeback_simulates h rd (σ.read rs1 &&& σ.read rs2) hn⟩
  | opW op rd rs1 rs2 =>
    cases op with
    | addw =>
      simp only [exec, RegWOp.eval, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_addw_run s rs1 rs2 rd (σ.read rs1) (σ.read rs2) (h.read rs1) (h.read rs2), writeback_simulates h rd (word32 (σ.read rs1 + σ.read rs2)) hn⟩
    | subw =>
      simp only [exec, RegWOp.eval, Option.some.injEq] at he
      subst τ
      simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
      subst ast
      exact ⟨_, execute_subw_run s rs1 rs2 rd (σ.read rs1) (σ.read rs2) (h.read rs1) (h.read rs2), writeback_simulates h rd (word32 (σ.read rs1 - σ.read rs2)) hn⟩
    | sllw =>
      simp [Instr.inS1] at hi
    | srlw =>
      simp [Instr.inS1] at hi
    | sraw =>
      simp [Instr.inS1] at hi
  | jal rd imm =>
    simp only [exec, Option.some.injEq] at he
    subst τ
    simp only [Matches, toRiscv, RiscvInstruction.Matches] at ha
    subst ast
    refine ⟨_, execute_jal_run s h.inv rd imm σ.pc (σ.pc + 4) h.pc hn (aligned_even _ halign), ?_, ?_⟩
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
    have ht : op.taken (σ.read rs1) (σ.read rs2) = true →
        (σ.pc + sext imm).getLsbD 0 = false := by
      intro ht
      exact aligned_even _ (by simpa only [ht, ↓reduceIte] using halign)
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
  | fence =>
    simp only [exec, Option.some.injEq] at he
    subst τ
    exact ⟨s, execute_fence_run s h.inv ast ha, h, hn⟩
  | ecall => exact (hsys.1 rfl).elim
  | ebreak => simp [Instr.isHalt] at hsys
  | success => simp [Instr.isHalt] at hsys
  | load => simp [Instr.inS1] at hi
  | store => simp [Instr.inS1] at hi
  | shiftImm => simp [Instr.inS1] at hi
  | shiftImmW => simp [Instr.inS1] at hi
  | mulDiv | mulDivW => simp [Instr.inS1] at hi

/-- Follow the image through both instruction parcels and decode on the state that
Sail uses after updating the counter flag. -/
private theorem fetch_decode (hpc : σ.pc.toNat % 4 = 0) (h : Represents prog image w σ s)
    (i : Instr) (hf : prog σ.pc = some i) (hi : i ≠ .success) (inc : Bool) :
    ∃ bits : BitVec 32, ∃ ast : instruction, Matches i ast ∧
      fetch () (Step.setReg s Register.minstret_increment inc) =
        .ok (.F_Base bits) (Step.setReg s Register.minstret_increment inc) ∧
      ext_decode bits (Step.setReg s Register.minstret_increment inc) =
        .ok ast (Step.setReg s Register.minstret_increment inc) := by
  let t := Step.setReg s Register.minstret_increment inc
  have ht : Represents prog image w σ t :=
    h.setAux Register.minstret_increment inc (Or.inr (Or.inl rfl))
  obtain ⟨b0, b1, b2, b3, hb0, hb1, hb2, hb3, htag, hsource, hlo, hhi⟩ :=
    ht.code σ.pc i hf
  have keep := ht.intact σ.pc i hf
  have m0 : t.mem.get? σ.pc.toNat = some b0 := keep 0 (by decide) _ hb0
  have m1 := keep 1 (by decide) _ hb1
  have m2 := keep 2 (by decide) _ hb2
  have m3 := keep 3 (by decide) _ hb3
  have hp0 := WholeRun.memParcel_eq_of_bytes t σ.pc.toNat b0 b1 m0 m1
  have hp2 := WholeRun.memParcel_eq_of_bytes t (σ.pc.toNat + 2) b2 b3 m2 m3
  have hpc2 : (σ.pc + 2#64).toNat = σ.pc.toNat + 2 := by
    apply BitVec.toNat_add_of_lt
    change σ.pc.toNat + 2 < 2 ^ 64
    omega
  have matchParcel (pc : Word) (hl : JoltISA.RAM_START_ADDRESS ≤ pc.toNat)
      (hu : pc.toNat + 2 ≤ 2 ^ 64) :=
    WholeRun.matching_platform_ram pc 2 hl (by decide) (by decide) hu
  have hfetch := WholeRun.fetch_regions t ht.inv σ.pc ht.pc
    (aligned_even _ hpc) WholeRun.platformPma WholeRun.ramRegion ht.pma
    rfl rfl hlo (by omega) (matchParcel _ hlo (by omega)) ht.htif
    (by
      intro b hb
      interval_cases b
      · exact ⟨b0, m0⟩
      · exact ⟨b1, m1⟩)
    (by
      intro _
      refine ⟨matchParcel _ (by rw [hpc2]; omega) (by rw [hpc2]; omega), hhi, ?_⟩
      intro b hb
      interval_cases b
      · exact ⟨b2, m2⟩
      · exact ⟨b3, m3⟩)
  obtain ⟨ast, hd, ha⟩ := hsource.sail hi t ht.inv ht.misa
  refine ⟨_, ast, ha, ?_, hd⟩
  simpa only [WholeRun.fetchedAt, hp0, hp2, htag, ↓reduceIte] using hfetch

/-- A retiring Sail instruction advances the PC and optionally increments minstret while
preserving the relation at the target PC. -/
private theorem Represents.finish (h : Represents prog image w σ s) (bits : BitVec 32) (target : Word)
    (hn : s.regs.get? Register.nextPC = some target) :
    ∃ t, Step.stepFinish (.Step_Execute (RETIRE_SUCCESS, bits)) s = .ok false t ∧
      Represents prog image w { σ with pc := target } t := by
  let u := Step.setReg s Register.PC target
  have hu : Represents prog image w { σ with pc := target } u := h.setPC target
  obtain ⟨inc, hinc⟩ := Step.readReg_present Register.minstret_increment u (hu.inv.present _)
  obtain ⟨m, hm⟩ := Step.readReg_present Register.minstret u (hu.inv.present _)
  refine ⟨if inc then Step.setReg u Register.minstret (BitVec.addInt m 1) else u, ?_, ?_⟩
  · have htick : tick_pc () s = .ok () u := by
      have hpc := readReg_eq_of_get? Register.PC u target Std.ExtDHashMap.get?_insert_self
      unfold tick_pc
      simp only [bind, EStateM.bind, readReg_eq_of_get? Register.nextPC s target hn,
        Step.writeReg_run, show Step.setReg s Register.PC target = u from rfl,
        hpc, pc_write_callback, pure, EStateM.pure]
    unfold Step.stepFinish
    simp only [RETIRE_SUCCESS, readReg_eq_of_get? Register.hart_state s _ h.inv.active,
      hart_is_active, LeanRV64D.sail_assert, Sail.ConcurrencyInterfaceV1.PreSail.sail_assert,
      bind, EStateM.bind, pure, EStateM.pure, ↓reduceIte]
    rw [htick]
    simp only [andM, toBool, bind, EStateM.bind, EStateM.pure, hinc]
    cases inc
    · simp only [Bool.false_eq_true, ↓reduceIte, get_config_rvfi, EStateM.pure]
    · simp only [↓reduceIte, get_config_rvfi, Bool.false_eq_true]
      simp only [EStateM.bind, hm]
      rw [Step.writeReg_run]
      rfl
  · cases inc
    · exact hu
    · exact hu.setAux Register.minstret (BitVec.addInt m 1) (Or.inr (Or.inr rfl))

/-- What Sail's `execute` must do for one instruction `i` taking the machine from `σ` to `τ`:
from every Sail state that represents `σ` and holds the fall-through `σ.pc + 4` in nextPC,
executing an AST that matches `i` retires, represents `τ` with the old PC `σ.pc`, and holds
`τ.pc` in nextPC. `try_step_simulates_of` turns this into one Sail step. -/
def ExecuteSimulates (prog : Program) (image : Nat → Option (BitVec 8)) (w : Window K)
    (σ τ : State K) (i : Instr) : Prop :=
  ∀ (ast : instruction) (s : SailState), Represents prog image w σ s → Matches i ast →
    s.regs.get? Register.nextPC = some (σ.pc + 4) →
    ∃ t, execute ast s = .ok RETIRE_SUCCESS t ∧
      Represents prog image w { τ with pc := σ.pc } t ∧
      t.regs.get? Register.nextPC = some τ.pc

/-- One Sail step from an instruction's execute simulation: fetch and decode follow from the
represented code image, and the finish installs `τ.pc` and keeps the hart active. -/
theorem try_step_simulates_of (hpc : σ.pc.toNat % 4 = 0) (h : Represents prog image w σ s)
    (i : Instr) (hf : prog σ.pc = some i) (hsuccess : i ≠ .success)
    (hexec : ExecuteSimulates prog image w σ τ i) :
    ∃ t, try_step 0 false s = .ok false t ∧ Represents prog image w τ t := by
  obtain ⟨inc, hinc⟩ := WholeRun.exists_should_inc s h.inv
  obtain ⟨bits, ast, ha, hfetch, hdecode⟩ := fetch_decode hpc h i hf hsuccess inc
  have hpre := h.prelude inc
  have hn : (Step.preludeState s inc σ.pc 4).regs.get? Register.nextPC = some (σ.pc + 4) := by
    exact Std.ExtDHashMap.get?_insert_self
  obtain ⟨u, hu, hru, hnu⟩ := hexec ast _ hpre ha hn
  obtain ⟨t, ht, hrt⟩ := hru.finish (zero_extend (m := 32) bits) τ.pc hnu
  refine ⟨t, ?_, hrt⟩
  rw [Step.try_step_base 0 s h.inv inc hinc σ.pc h.pc bits ast hfetch hdecode]
  unfold Step.executeAndFinish Step.executeFull
  simp only [bind, EStateM.bind, hu, RETIRE_SUCCESS, pure, EStateM.pure]
  exact ht

/-- Given a successful machine execution at an aligned PC with an aligned successor,
construct the Sail post-state. Fetch and decode follow from the represented code image. -/
theorem try_step_simulates (hpc : σ.pc.toNat % 4 = 0) (h : Represents prog image w σ s)
    (i : Instr) (hf : prog σ.pc = some i) (hi : i.inS1 = true)
    (hsys : i ≠ .ecall ∧ i.isHalt = false)
    (he : exec w i σ = some τ) (halign : τ.pc.toNat % 4 = 0) :
    ∃ t, try_step 0 false s = .ok false t ∧ Represents prog image w τ t := by
  have hsuccess : i ≠ .success := by
    intro heq
    subst i
    simp [Instr.isHalt] at hsys
  exact try_step_simulates_of hpc h i hf hsuccess
    (fun ast _ h0 ha hn => execute_simulates i ast h0 ha hi hsys hn he halign)

end BinaryJoltQed.Rv64i
