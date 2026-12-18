import BinaryJoltQed.Lane.Compare
import BinaryJoltQed.Refinement.Relation
import Mathlib.Tactic.FinCases

/-!
Sail execution of the non-system instructions of `Instr.inS1` (no shift, no memory access),
with the source reads explicit. The ALU equations use Sail's generated bodies directly.
Register reads take place before writeback, including when the destination aliases a source.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Rv64i

/-- Sail and the machine sign-extend the same immediate bits. -/
private theorem sail_sext {n : Nat} (imm : BitVec n) : sign_extend (m := 64) imm = sext imm := rfl

/-- Sail's Boolean result becomes the machine's zero-or-one word. -/
private theorem sail_ofBool (b : Bool) :
    zero_extend (m := 64) (bool_to_bit b) = ofBool b := by
  cases b <;> rfl

/-- Truncation commutes with subtraction modulo the word width. -/
private theorem low32_sub (a b : Word) : (a - b).setWidth 32 = a.setWidth 32 - b.setWidth 32 := by
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_setWidth, BitVec.toNat_sub]
  omega

/-- The bit Sail clears in JALR is the machine's low-bit mask. -/
private theorem sail_clear_low (a : Word) : Sail.BitVec.update a 0 0#1 = a &&& ~~~1#64 := by
  simp only [Sail.BitVec.update, Sail.BitVec.updateSubrange', BitVec.shiftLeft_zero,
    BitVec.zeroExtend_eq_setWidth, BitVec.setWidth_zero, BitVec.or_zero]
  exact BitVec.and_comm _ _

theorem execute_add_run (s : SailState) (rs1 rs2 rd : Reg) (a b : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s) :
    execute (.RTYPE (.Regidx rs2, .Regidx rs1, .Regidx rd, .ADD)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (a + b)) := by
  simp only [execute, execute_RTYPE, bind, EStateM.bind, pure, EStateM.pure,
    h1, h2, wX_bits_stateAfterWrite]

theorem execute_sub_run (s : SailState) (rs1 rs2 rd : Reg) (a b : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s) :
    execute (.RTYPE (.Regidx rs2, .Regidx rs1, .Regidx rd, .SUB)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (a - b)) := by
  simp only [execute, execute_RTYPE, bind, EStateM.bind, pure, EStateM.pure,
    h1, h2, wX_bits_stateAfterWrite]

theorem execute_slt_run (s : SailState) (rs1 rs2 rd : Reg) (a b : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s) :
    execute (.RTYPE (.Regidx rs2, .Regidx rs1, .Regidx rd, .SLT)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (ofBool (a.slt b))) := by
  have hlt : a.slt b = _ := Compare.zopz0zI_s_eq_ult_signedKey a b
  simp only [execute, execute_RTYPE, bind, EStateM.bind, pure, EStateM.pure,
    h1, h2, Compare.zopz0zI_s_eq_ult_signedKey, hlt, sail_ofBool, wX_bits_stateAfterWrite]

theorem execute_sltu_run (s : SailState) (rs1 rs2 rd : Reg) (a b : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s) :
    execute (.RTYPE (.Regidx rs2, .Regidx rs1, .Regidx rd, .SLTU)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (ofBool (a.ult b))) := by
  simp only [execute, execute_RTYPE, bind, EStateM.bind, pure, EStateM.pure,
    h1, h2, Compare.zopz0zI_u_eq_ult, sail_ofBool, wX_bits_stateAfterWrite]

theorem execute_xor_run (s : SailState) (rs1 rs2 rd : Reg) (a b : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s) :
    execute (.RTYPE (.Regidx rs2, .Regidx rs1, .Regidx rd, .XOR)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (a ^^^ b)) := by
  simp only [execute, execute_RTYPE, bind, EStateM.bind, pure, EStateM.pure,
    h1, h2, wX_bits_stateAfterWrite]

theorem execute_or_run (s : SailState) (rs1 rs2 rd : Reg) (a b : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s) :
    execute (.RTYPE (.Regidx rs2, .Regidx rs1, .Regidx rd, .OR)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (a ||| b)) := by
  simp only [execute, execute_RTYPE, bind, EStateM.bind, pure, EStateM.pure,
    h1, h2, wX_bits_stateAfterWrite]

theorem execute_and_run (s : SailState) (rs1 rs2 rd : Reg) (a b : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s) :
    execute (.RTYPE (.Regidx rs2, .Regidx rs1, .Regidx rd, .AND)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (a &&& b)) := by
  simp only [execute, execute_RTYPE, bind, EStateM.bind, pure, EStateM.pure,
    h1, h2, wX_bits_stateAfterWrite]

theorem execute_addi_run (s : SailState) (rs1 rd : Reg) (imm : BitVec 12) (a : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s) :
    execute (.ITYPE (imm, .Regidx rs1, .Regidx rd, .ADDI)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (a + sext imm)) := by
  simp only [execute, execute_ITYPE, bind, EStateM.bind, pure, EStateM.pure,
    h1, wX_bits_stateAfterWrite]
  rfl

theorem execute_slti_run (s : SailState) (rs1 rd : Reg) (imm : BitVec 12) (a : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s) :
    execute (.ITYPE (imm, .Regidx rs1, .Regidx rd, .SLTI)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (ofBool (a.slt (sext imm)))) := by
  have hlt : a.slt (sext imm) = _ := Compare.zopz0zI_s_eq_ult_signedKey a (sext imm)
  simp only [execute, execute_ITYPE, bind, EStateM.bind, pure, EStateM.pure,
    h1, Compare.zopz0zI_s_eq_ult_signedKey, hlt, sail_ofBool, wX_bits_stateAfterWrite]
  rfl

theorem execute_sltiu_run (s : SailState) (rs1 rd : Reg) (imm : BitVec 12) (a : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s) :
    execute (.ITYPE (imm, .Regidx rs1, .Regidx rd, .SLTIU)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (ofBool (a.ult (sext imm)))) := by
  simp only [execute, execute_ITYPE, bind, EStateM.bind, pure, EStateM.pure,
    h1, Compare.zopz0zI_u_eq_ult, sail_ofBool, wX_bits_stateAfterWrite]
  rfl

theorem execute_xori_run (s : SailState) (rs1 rd : Reg) (imm : BitVec 12) (a : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s) :
    execute (.ITYPE (imm, .Regidx rs1, .Regidx rd, .XORI)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (a ^^^ sext imm)) := by
  simp only [execute, execute_ITYPE, bind, EStateM.bind, pure, EStateM.pure,
    h1, wX_bits_stateAfterWrite]
  rfl

theorem execute_ori_run (s : SailState) (rs1 rd : Reg) (imm : BitVec 12) (a : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s) :
    execute (.ITYPE (imm, .Regidx rs1, .Regidx rd, .ORI)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (a ||| sext imm)) := by
  simp only [execute, execute_ITYPE, bind, EStateM.bind, pure, EStateM.pure,
    h1, wX_bits_stateAfterWrite]
  rfl

theorem execute_andi_run (s : SailState) (rs1 rd : Reg) (imm : BitVec 12) (a : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s) :
    execute (.ITYPE (imm, .Regidx rs1, .Regidx rd, .ANDI)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (a &&& sext imm)) := by
  simp only [execute, execute_ITYPE, bind, EStateM.bind, pure, EStateM.pure,
    h1, wX_bits_stateAfterWrite]
  rfl

theorem execute_addw_run (s : SailState) (rs1 rs2 rd : Reg) (a b : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s) :
    execute (.RTYPEW (.Regidx rs2, .Regidx rs1, .Regidx rd, .ADDW)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (word32 (a + b))) := by
  simp only [execute, execute_RTYPEW, bind, EStateM.bind, pure, EStateM.pure,
    h1, h2, sail_low_word, word32, BitVec.setWidth_add (i := 32) a b (by decide),
    wX_bits_stateAfterWrite]
  rfl

theorem execute_subw_run (s : SailState) (rs1 rs2 rd : Reg) (a b : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s) :
    execute (.RTYPEW (.Regidx rs2, .Regidx rs1, .Regidx rd, .SUBW)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (word32 (a - b))) := by
  simp only [execute, execute_RTYPEW, bind, EStateM.bind, pure, EStateM.pure,
    h1, h2, sail_low_word, word32, low32_sub a b, wX_bits_stateAfterWrite]
  rfl

theorem execute_addiw_run (s : SailState) (rs1 rd : Reg) (imm : BitVec 12) (a : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s) :
    execute (.ADDIW (imm, .Regidx rs1, .Regidx rd)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (word32 (a + sext imm))) := by
  simp only [execute, execute_ADDIW, bind, EStateM.bind, pure, EStateM.pure,
    h1, sail_low_word, wX_bits_stateAfterWrite]
  rfl

theorem execute_lui_run (s : SailState) (rd : Reg) (imm : BitVec 20) :
    execute (.UTYPE (imm, .Regidx rd, .LUI)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (upper imm)) := by
  simp only [execute, execute_UTYPE, bind, EStateM.bind, pure, EStateM.pure,
    wX_bits_stateAfterWrite]
  rfl

theorem execute_auipc_run (s : SailState) (rd : Reg) (imm : BitVec 20) (pc : Word)
    (hpc : s.regs.get? Register.PC = some pc) :
    execute (.UTYPE (imm, .Regidx rd, .AUIPC)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (pc + upper imm)) := by
  simp only [execute, execute_UTYPE, get_arch_pc, bind, EStateM.bind, pure, EStateM.pure,
    readReg_eq_of_get? Register.PC s pc hpc, wX_bits_stateAfterWrite]
  rfl

/-- On a 2-aligned target Sail's jump hook only writes nextPC on Jolt's hart. -/
private theorem jump_to_run (s : SailState) (hinv : Step.StepInvariant s) (target : Word)
    (heven : target.getLsbD 0 = false) :
    jump_to target s = .ok RETIRE_SUCCESS (Step.setReg s Register.nextPC target) := by
  have hlow : target &&& 1#64 = 0 := by
    apply BitVec.eq_of_getLsbD_eq
    intro j hj
    by_cases hz : j = 0
    · subst j
      simp only [BitVec.getLsbD_and, BitVec.getLsbD_one, decide_true, Bool.and_true, heven]
      rfl
    · simp [hz]
  have hclear : Sail.BitVec.update target 0 0#1 = target := by
    rw [sail_clear_low]
    exact BitVec.and_not_eq_self_of_and_eq_zero target 1 hlow
  have halign : align_pc target s = .ok target s := by
    simp [align_pc, Step.currentlyEnabled_Zca_run s hinv, hclear, bind, EStateM.bind,
      pure, EStateM.pure]
  exact Projection.jump_to_of_aligned target s ⟨halign⟩

/-- Sail JAL preserves the fall-through link while setting its target. -/
theorem execute_jal_run (s : SailState) (hinv : Step.StepInvariant s)
    (rd : Reg) (imm : BitVec 21) (pc link : Word)
    (hpc : s.regs.get? Register.PC = some pc)
    (hlink : s.regs.get? Register.nextPC = some link)
    (heven : (pc + sext imm).getLsbD 0 = false) :
    execute (.JAL (imm, .Regidx rd)) s = .ok RETIRE_SUCCESS
      (stateAfterWrite (Step.setReg s Register.nextPC (pc + sext imm)) (.Regidx rd) link) := by
  simp only [execute, execute_JAL, get_next_pc, bind, EStateM.bind, pure,
    readReg_eq_of_get? Register.PC s pc hpc,
    readReg_eq_of_get? Register.nextPC s link hlink, sail_sext]
  rw [jump_to_run s hinv _ heven]
  simp only [RETIRE_SUCCESS, EStateM.bind, wX_bits_stateAfterWrite, EStateM.pure]

/-- Sail JALR reads the old base register before writing its link destination. -/
theorem execute_jalr_run (s : SailState) (hinv : Step.StepInvariant s)
    (rs1 rd : Reg) (imm : BitVec 12) (a link : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (hlink : s.regs.get? Register.nextPC = some link) :
    execute (.JALR (imm, .Regidx rs1, .Regidx rd)) s = .ok RETIRE_SUCCESS
      (stateAfterWrite (Step.setReg s Register.nextPC ((a + sext imm) &&& ~~~1#64))
        (.Regidx rd) link) := by
  have heven : ((a + sext imm) &&& ~~~1#64).getLsbD 0 = false := by
    rw [BitVec.getLsbD_and, BitVec.getLsbD_not, BitVec.getLsbD_one]
    exact Bool.and_false _
  have hu : update_elp_state (.Regidx rs1) s = .ok () s := by
    simp only [update_elp_state, HartConfig.currentlyEnabled_Zicfilp_run, bind, EStateM.bind,
      Bool.false_eq_true, ite_false, pure, EStateM.pure]
  simp only [execute, execute_JALR, bind, EStateM.bind, hu, get_next_pc,
    readReg_eq_of_get? Register.nextPC s link hlink, pure, EStateM.pure, h1,
    sail_clear_low, sail_sext]
  rw [jump_to_run s hinv _ heven]
  simp only [RETIRE_SUCCESS, EStateM.bind, wX_bits_stateAfterWrite, EStateM.pure]

/-- The sequential Sail backend's barrier is pure for every effective fence mask. -/
theorem execute_fence_run (s : SailState) (hinv : Step.StepInvariant s)
    (ast : instruction) (ha : RiscvInstruction.Matches .FENCE ast) :
    execute ast s = .ok RETIRE_SUCCESS s := by
  rcases ha with ⟨fm, pred, succ, rs1, rd, rfl⟩ | rfl
  · simp only [execute, execute_FENCE, is_fiom_active,
      readReg_eq_of_get? Register.cur_privilege s _ hinv.machine,
      bind, EStateM.bind, pure, EStateM.pure, effective_fence_set, Bool.false_eq_true, ↓reduceIte]
    generalize Sail.BitVec.extractLsb pred 1 0 = p
    generalize Sail.BitVec.extractLsb succ 1 0 = q
    obtain ⟨p⟩ := p
    obtain ⟨q⟩ := q
    fin_cases p <;> fin_cases q <;> rfl
  · rfl

theorem execute_beq_run (s : SailState) (hinv : Step.StepInvariant s)
    (rs1 rs2 : Reg) (imm : BitVec 13) (a b pc : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s)
    (hpc : s.regs.get? Register.PC = some pc)
    (heven : BranchOp.taken .beq a b = true → (pc + sext imm).getLsbD 0 = false) :
    execute (.BTYPE (imm, .Regidx rs2, .Regidx rs1, .BEQ)) s =
      .ok RETIRE_SUCCESS
        (if BranchOp.taken .beq a b then Step.setReg s Register.nextPC (pc + sext imm) else s) := by
  simp only [execute, execute_BTYPE, bind, EStateM.bind, pure, EStateM.pure, h1, h2,
    sail_sext, BranchOp.taken] at heven ⊢
  split
  · rename_i ht
    simpa only [ht, ↓reduceIte, EStateM.bind,
      readReg_eq_of_get? Register.PC s pc hpc] using jump_to_run s hinv _ (heven ht)
  · rename_i ht
    simp [ht, EStateM.pure]

theorem execute_bne_run (s : SailState) (hinv : Step.StepInvariant s)
    (rs1 rs2 : Reg) (imm : BitVec 13) (a b pc : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s)
    (hpc : s.regs.get? Register.PC = some pc)
    (heven : BranchOp.taken .bne a b = true → (pc + sext imm).getLsbD 0 = false) :
    execute (.BTYPE (imm, .Regidx rs2, .Regidx rs1, .BNE)) s =
      .ok RETIRE_SUCCESS
        (if BranchOp.taken .bne a b then Step.setReg s Register.nextPC (pc + sext imm) else s) := by
  simp only [execute, execute_BTYPE, bind, EStateM.bind, pure, EStateM.pure, h1, h2,
    sail_sext, BranchOp.taken] at heven ⊢
  split
  · rename_i ht
    simpa only [ht, ↓reduceIte, EStateM.bind,
      readReg_eq_of_get? Register.PC s pc hpc] using jump_to_run s hinv _ (heven ht)
  · rename_i ht
    simp [ht, EStateM.pure]

theorem execute_blt_run (s : SailState) (hinv : Step.StepInvariant s)
    (rs1 rs2 : Reg) (imm : BitVec 13) (a b pc : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s)
    (hpc : s.regs.get? Register.PC = some pc)
    (heven : BranchOp.taken .blt a b = true → (pc + sext imm).getLsbD 0 = false) :
    execute (.BTYPE (imm, .Regidx rs2, .Regidx rs1, .BLT)) s =
      .ok RETIRE_SUCCESS
        (if BranchOp.taken .blt a b then Step.setReg s Register.nextPC (pc + sext imm) else s) := by
  have hlt : a.slt b = _ := Compare.zopz0zI_s_eq_ult_signedKey a b
  simp only [execute, execute_BTYPE, bind, EStateM.bind, pure, EStateM.pure, h1, h2,
    Compare.zopz0zI_s_eq_ult_signedKey, hlt, sail_sext, BranchOp.taken] at heven ⊢
  split
  · rename_i ht
    simpa only [ht, ↓reduceIte, EStateM.bind,
      readReg_eq_of_get? Register.PC s pc hpc] using jump_to_run s hinv _ (heven ht)
  · simp [EStateM.pure]

theorem execute_bge_run (s : SailState) (hinv : Step.StepInvariant s)
    (rs1 rs2 : Reg) (imm : BitVec 13) (a b pc : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s)
    (hpc : s.regs.get? Register.PC = some pc)
    (heven : BranchOp.taken .bge a b = true → (pc + sext imm).getLsbD 0 = false) :
    execute (.BTYPE (imm, .Regidx rs2, .Regidx rs1, .BGE)) s =
      .ok RETIRE_SUCCESS
        (if BranchOp.taken .bge a b then Step.setReg s Register.nextPC (pc + sext imm) else s) := by
  have hlt : a.slt b = _ := Compare.zopz0zI_s_eq_ult_signedKey a b
  simp only [execute, execute_BTYPE, bind, EStateM.bind, pure, EStateM.pure, h1, h2,
    Compare.zopz0zKzJ_s_eq, Compare.zopz0zI_s_eq_ult_signedKey, hlt, sail_sext,
    BranchOp.taken] at heven ⊢
  split
  · rename_i ht
    simpa only [ht, ↓reduceIte, EStateM.bind,
      readReg_eq_of_get? Register.PC s pc hpc] using jump_to_run s hinv _ (heven ht)
  · simp [EStateM.pure]

theorem execute_bltu_run (s : SailState) (hinv : Step.StepInvariant s)
    (rs1 rs2 : Reg) (imm : BitVec 13) (a b pc : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s)
    (hpc : s.regs.get? Register.PC = some pc)
    (heven : BranchOp.taken .bltu a b = true → (pc + sext imm).getLsbD 0 = false) :
    execute (.BTYPE (imm, .Regidx rs2, .Regidx rs1, .BLTU)) s =
      .ok RETIRE_SUCCESS
        (if BranchOp.taken .bltu a b then Step.setReg s Register.nextPC (pc + sext imm) else s) := by
  simp only [execute, execute_BTYPE, bind, EStateM.bind, pure, EStateM.pure, h1, h2,
    Compare.zopz0zI_u_eq_ult, sail_sext, BranchOp.taken] at heven ⊢
  split
  · rename_i ht
    simpa only [ht, ↓reduceIte, EStateM.bind,
      readReg_eq_of_get? Register.PC s pc hpc] using jump_to_run s hinv _ (heven ht)
  · rename_i ht
    simp [ht, EStateM.pure]

theorem execute_bgeu_run (s : SailState) (hinv : Step.StepInvariant s)
    (rs1 rs2 : Reg) (imm : BitVec 13) (a b pc : Word)
    (h1 : rX_bits (.Regidx rs1) s = .ok a s)
    (h2 : rX_bits (.Regidx rs2) s = .ok b s)
    (hpc : s.regs.get? Register.PC = some pc)
    (heven : BranchOp.taken .bgeu a b = true → (pc + sext imm).getLsbD 0 = false) :
    execute (.BTYPE (imm, .Regidx rs2, .Regidx rs1, .BGEU)) s =
      .ok RETIRE_SUCCESS
        (if BranchOp.taken .bgeu a b then Step.setReg s Register.nextPC (pc + sext imm) else s) := by
  simp only [execute, execute_BTYPE, bind, EStateM.bind, pure, EStateM.pure, h1, h2,
    Compare.zopz0zKzJ_u_eq, Compare.zopz0zI_u_eq_ult, sail_sext, BranchOp.taken] at heven ⊢
  split
  · rename_i ht
    simpa only [ht, ↓reduceIte, EStateM.bind,
      readReg_eq_of_get? Register.PC s pc hpc] using jump_to_run s hinv _ (heven ht)
  · rename_i ht
    simp [ht, EStateM.pure]

end BinaryJoltQed.Rv64i
