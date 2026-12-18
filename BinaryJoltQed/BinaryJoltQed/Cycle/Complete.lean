import BinaryJoltQed.Cycle.Obligations

/-!
# Completeness of one cycle

In a nonempty RAM window, `cycle_complete` gives each successful RV64I step of an instruction
that neither shifts nor accesses memory (`Instr.inS1`) an honest witness (`honestBase`, `honestParts`)
that satisfies the obligations and the lane relation. The proof goes through one lemma per constructor.
-/

namespace BinaryJoltQed.Rv64i

open BinaryJoltQed.Bytecode

variable {K : Nat}

attribute [local simp] Variant.lineFor_rails Variant.lineFor_rdExpected
  Variant.lineFor_nextPcExpected Variant.lineFor_branch straddleOutput_of_no_access

/-- Witness reads and the resulting destination value for a successful execution. -/
def honestBase (σ σ' : State K) (row : BytecodeRow) (hK : 0 < K) : BaseWords :=
  { rs1Value := σ.read (row.rs1.setWidth 5)
    rs2Value := σ.read (row.rs2.setWidth 5)
    rdPreValue := σ.read (row.rd.setWidth 5)
    rdWriteValue := σ'.read (row.rd.setWidth 5)
    ramReadValue := σ.ram ⟨0, hK⟩
    nextPc := σ'.pc, prevAddress := 0, prevFT2 := 0 }

/-- Branch and JALR flags, followed by the decoded comparison's honest position. -/
def honestParts (lowestAddress : Word) (i : Instr) (σ : State K) (row : BytecodeRow)
    (base : BaseWords) : SourceParts :=
  let initial : SourceParts :=
    { inc := base.rdPreValue ^^^ base.rdWriteValue, ramIndex := 0, pos := 0
      keysDiffer := false
      shouldBranch := match i with
        | .branch op rs1 rs2 _ => op.taken (σ.read rs1) (σ.read rs2)
        | _ => false
      jalrLowBit := match i with
        | .jalr _ rs1 imm => (σ.read rs1 + sext imm).getLsbD 0
        | _ => false }
  match row.variant with
  | none => initial
  | some v => match (v.lineFor Configuration.rv64i).rails with
    | .compare keys _ =>
      let s := Sources.fromParts row base initial lowestAddress
      let a := keys.keys.1.eval s
      let b := keys.keys.2.eval s
      { initial with pos := (Compare.honestPos a b).setWidth 8, keysDiffer := a != b }
    | _ => initial

/-- The increment of `honestParts` is the XOR of the base words' destination values. -/
theorem honestParts_inc (lowestAddress : Word) (i : Instr) (σ : State K) (row : BytecodeRow)
    (base : BaseWords) :
    (honestParts lowestAddress i σ row base).inc = base.rdPreValue ^^^ base.rdWriteValue := by
  unfold honestParts
  cases row.variant with
  | none => rfl
  | some v =>
    dsimp only
    generalize (v.lineFor Configuration.rv64i).rails = r
    cases r <;> rfl

/-- Truncating the honest position to its stored byte preserves it. -/
private theorem honest_position_width (a b : Word) :
    ((Compare.honestPos a b).setWidth 8).setWidth 64 = Compare.honestPos a b := by
  apply BitVec.eq_of_toNat_eq
  have hp : (Compare.honestPos a b).toNat < 64 := Compare.honestPos_lt a b
  simp only [BitVec.toNat_setWidth, Nat.reducePow]
  omega

/-- Every honest position fits the mirror-test bound. -/
private theorem honest_parts_pos (lowestAddress : Word) (i : Instr) (σ : State K)
    (row : BytecodeRow) (base : BaseWords) :
    (honestParts lowestAddress i σ row base).pos.toNat < 64 := by
  cases hv : row.variant with
  | none => simp [honestParts, hv]
  | some v =>
    cases hr : (v.lineFor Configuration.rv64i).rails with
    | compare keys lt =>
      simp only [honestParts, hv, hr]
      have hp := Compare.honestPos_lt
        (keys.keys.1.eval (Sources.fromParts row base
          { inc := base.rdPreValue ^^^ base.rdWriteValue, ramIndex := 0, pos := 0
            keysDiffer := false
            shouldBranch := match i with | .branch op r1 r2 _ => op.taken (σ.read r1) (σ.read r2) | _ => false
            jalrLowBit := match i with | .jalr _ r1 imm => (σ.read r1 + sext imm).getLsbD 0 | _ => false } lowestAddress))
        (keys.keys.2.eval (Sources.fromParts row base
          { inc := base.rdPreValue ^^^ base.rdWriteValue, ramIndex := 0, pos := 0
            keysDiffer := false
            shouldBranch := match i with | .branch op r1 r2 _ => op.taken (σ.read r1) (σ.read r2) | _ => false
            jalrLowBit := match i with | .jalr _ r1 imm => (σ.read r1 + sext imm).getLsbD 0 | _ => false } lowestAddress))
      change (Compare.honestPos _ _).toNat < 64 at hp
      rw [BitVec.toNat_setWidth]
      omega
    | _ => simp only [honestParts, hv, hr]; decide

/-- Executing an instruction in `Instr.inS1` changes only PC and the row's selected destination.
-/
private theorem exec_frame (w : Window K) (σ σ' : State K) (i : Instr)
    (hi : i.inS1 = true) (he : exec w i σ = some σ') :
    { σ.write ((rowOf w.lowestAddress σ.pc i).rd.setWidth 5)
        (σ'.read ((rowOf w.lowestAddress σ.pc i).rd.setWidth 5)) with pc := σ'.pc } = σ' := by
  have written (rd : Reg) (value target : Word) :
      { σ.write rd (({ σ.write rd value with pc := target } : State K).read rd)
        with pc := target } = { σ.write rd value with pc := target } := by
    by_cases zero : rd = 0#5 <;> simp [State.write, State.read, zero]
  have destination (imm : Word) (variant : Variant) (first second rd : Reg) :
      (sourceRow σ.pc imm variant first second rd).rd.setWidth 5 = rd := by
    simp [sourceRow]
  cases i <;> try cases (show False from Bool.false_ne_true hi)
  case' op operation _ _ _ => cases operation
  case' opW operation _ _ _ => cases operation
  all_goals
    simp only [exec, Option.some.injEq] at he
    subst σ'
    simp only [rowOf, destination, State.next]
    first | exact written _ _ _ | rfl

/-- The honest base and parts authenticate all state inputs and the successor. -/
private theorem honest_obligations (prog : Program) (w : Window K) (hK : 0 < K)
    (σ σ' : State K) (i : Instr) (hi : i.inS1 = true) (hs : (prog σ'.pc).isSome) :
    Obligations prog w σ (rowOf w.lowestAddress σ.pc i)
      (honestBase σ σ' (rowOf w.lowestAddress σ.pc i) hK)
      (honestParts w.lowestAddress i σ (rowOf w.lowestAddress σ.pc i)
        (honestBase σ σ' (rowOf w.lowestAddress σ.pc i) hK)) := by
  let row := rowOf w.lowestAddress σ.pc i
  let base := honestBase σ σ' row hK
  let parts := honestParts w.lowestAddress i σ row base
  have hinc : parts.inc = base.rdPreValue ^^^ base.rdWriteValue := honestParts_inc _ _ _ _ _
  have hidx : parts.ramIndex = 0#64 := by
    dsimp only [parts]
    cases hv : row.variant with
    | none => simp [honestParts, hv]
    | some v => cases hr : (v.lineFor Configuration.rv64i).rails <;> simp only [honestParts, hv, hr] <;> rfl
  refine ⟨rfl, rfl, rfl, ?_, ?_, ?_, hs, honest_parts_pos _ _ _ _ _⟩
  · change base.rdWriteValue = base.rdPreValue ^^^ (if stores row then 0 else parts.inc)
    rw [show stores row = false from stores_s1 _ _ _ hi, if_neg Bool.false_ne_true, hinc]
    simp
  · change parts.ramIndex.toNat < K
    rw [hidx]
    exact hK
  · change base.ramReadValue = σ.ram ⟨parts.ramIndex.toNat, _⟩
    simp [base, honestBase, hidx]

/-- A destination read after a write depends only on the new register value. -/
@[simp] private theorem read_write_record (σ : State K) (rd : Reg) (value pc : Word) :
    ({ pc := pc, regs := (σ.write rd value).regs, ram := σ.ram } : State K).read rd =
      if rd = 0#5 then 0#64 else value := by
  by_cases hd : rd = 0#5 <;> simp [State.read, State.write, hd]

/-- The Boolean word's low bit is its Boolean value. -/
@[simp] private theorem boolean_low (b : Bool) :
    (if b then 1#64 else 0#64).getLsbD 0 = b := by cases b <;> decide

/-- The Boolean word's indexed low bit is its Boolean value. -/
@[simp] private theorem boolean_low_index (b : Bool) :
    (if b then 1#64 else 0#64)[0] = b := by cases b <;> decide

/-- XOR applies exactly the selected branch correction. -/
@[simp] private theorem branch_correction (ft target : Word) (taken : Bool) :
    ft ^^^ (if taken then ft ^^^ target else 0#64) = if taken then target else ft := by
  cases taken <;> simp

/-- Masking a Boolean result leaves it unchanged. -/
private theorem boolean_mask (b : Bool) : ofBool b = ofBool b &&& 1#64 := by cases b <;> decide

/-- Honest comparison outputs satisfy the gate and the destination residual. -/
private theorem compare_complete_word (a b : Word) :
    Compare.Rows a b (Compare.honestPos a b) (a != b) ((ofBool (a.ult b)).getLsbD 0) ∧
      ofBool (a.ult b) = ofBool (a.ult b) &&& 1#64 := by
  constructor
  · simpa only [ofBool, boolean_low] using Compare.rows_complete a b
  · exact boolean_mask _

/-- Honest signed outputs use the sign-flipped keys. -/
private theorem signed_complete_word (a b : Word) :
    Compare.Rows (Compare.signedKey a) (Compare.signedKey b)
      (Compare.honestPos (Compare.signedKey a) (Compare.signedKey b))
      (Compare.signedKey a != Compare.signedKey b) ((ofBool (a.slt b)).getLsbD 0) ∧
      ofBool (a.slt b) = ofBool (a.slt b) &&& 1#64 := by
  have h := compare_complete_word (Compare.signedKey a) (Compare.signedKey b)
  simpa only [signed_ult] using h

/-- The honest OR result satisfies its XOR-encoded rail. -/
private theorem or_rail_complete (a b : Word) : a &&& b = (a ||| b) ^^^ a ^^^ b := by
  apply BitVec.eq_of_getLsbD_eq
  intro j hj
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_or, BitVec.getLsbD_xor]
  cases a.getLsbD j <;> cases b.getLsbD j <;> decide

/-- Recombining the cleared target and its discarded bit recovers the JALR sum. -/
private theorem clear_split (x : Word) :
    (x &&& ~~~1#64) ^^^ (ofBool (x.getLsbD 0) &&& 1#64) = x := by
  rw [← low_bit_word x, BitVec.and_assoc]
  change (x &&& ~~~1#64) ^^^ (x &&& 1#64) = x
  apply BitVec.eq_of_getLsbD_eq
  intro j hj
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_xor, BitVec.getLsbD_not,
    BitVec.getLsbD_one]
  by_cases hz : j = 0 <;> simp only [hz, hj, Nat.reduceLT, decide_true, decide_false, Bool.and_true,
    Bool.true_and, Bool.and_false, Bool.not_false, Bool.not_true, Bool.xor_false, Bool.false_xor]

/-- Completeness of the decoded equations for one constructor. -/
private def CompleteCase (i : Instr) : Prop :=
  ∀ (w : Window K) (hK : 0 < K) (σ σ' : State K), i.inS1 = true → exec w i σ = some σ' →
    DecodedRelation w.lowestAddress (rowOf w.lowestAddress σ.pc i)
      (honestBase σ σ' (rowOf w.lowestAddress σ.pc i) hK)
      (honestParts w.lowestAddress i σ (rowOf w.lowestAddress σ.pc i)
        (honestBase σ σ' (rowOf w.lowestAddress σ.pc i) hK))

/-- Reduce the shared decoded forms of an honest witness. -/
local macro "decode_complete" extra:term : tactic =>
  `(tactic| (
    all_goals simp [rowOf, sourceRow, withRdX0, DecodedRelation, Configured.DecodedRelation, honestBase, honestParts,
    Configuration.rv64i, Configuration.ap, Configuration.hid, Configuration.mask, Configuration.memoryCalls, Variant.lineFor, Variant.line, RailRelation,
    KeyKind.keys,
    BytecodeRow.outputs, shiftOutput, loadOutput, storeInc, branchOutput, branchForm,
    straddleOutput, exitOutput, Form.eval, Term.eval, List.foldl, Sources.fromParts,
    State.next, ImmOp.eval, RegOp.eval, RegWOp.eval, BranchOp.taken,
    stores, honest_position_width, $extra:term]
  ))

/-- The honest `lui` witness satisfies the decoded equations. -/
private theorem lui_complete (rd : Reg) (imm : BitVec 20) : CompleteCase (K := K) (.lui rd imm) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  by_cases hd : rd = 0#5
  decode_complete hd

  all_goals simpa [Adder.rows_iff]

/-- The honest `auipc` witness satisfies the decoded equations. -/
private theorem auipc_complete (rd : Reg) (imm : BitVec 20) : CompleteCase (K := K) (.auipc rd imm) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  by_cases hd : rd = 0#5
  decode_complete hd

/-- The honest `jal` witness satisfies the decoded equations. -/
private theorem jal_complete (rd : Reg) (imm : BitVec 21) : CompleteCase (K := K) (.jal rd imm) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  by_cases hd : rd = 0#5
  decode_complete hd

/-- The honest `jalr` witness satisfies the decoded equations. -/
private theorem jalr_complete (rd rs1 : Reg) (imm : BitVec 12) : CompleteCase (K := K) (.jalr rd rs1 imm) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  by_cases hd : rd = 0#5
  decode_complete hd

  all_goals rw [Adder.rows_iff]
  all_goals exact clear_split _

/-- The honest `addiw` witness satisfies the decoded equations. -/
private theorem addiw_complete (rd rs1 : Reg) (imm : BitVec 12) : CompleteCase (K := K) (.addiw rd rs1 imm) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  by_cases hd : rd = 0#5
  decode_complete hd

  exact Adder.addw_complete (σ.read rs1) (sext imm)

/-- The honest `opImm_addi` witness satisfies the decoded equations. -/
private theorem opImm_addi_complete (rd rs1 : Reg) (imm : BitVec 12) : CompleteCase (K := K) (.opImm .addi rd rs1 imm) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  by_cases hd : rd = 0#5
  decode_complete hd

  all_goals simpa [Adder.rows_iff]

/-- The honest `opImm_slti` witness satisfies the decoded equations. -/
private theorem opImm_slti_complete (rd rs1 : Reg) (imm : BitVec 12) : CompleteCase (K := K) (.opImm .slti rd rs1 imm) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  by_cases hd : rd = 0#5
  decode_complete hd

  exact signed_complete_word (σ.read rs1) (sext imm)

/-- The honest `opImm_sltiu` witness satisfies the decoded equations. -/
private theorem opImm_sltiu_complete (rd rs1 : Reg) (imm : BitVec 12) : CompleteCase (K := K) (.opImm .sltiu rd rs1 imm) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  by_cases hd : rd = 0#5
  decode_complete hd

  exact compare_complete_word (σ.read rs1) (sext imm)

/-- The honest `opImm_xori` witness satisfies the decoded equations. -/
private theorem opImm_xori_complete (rd rs1 : Reg) (imm : BitVec 12) : CompleteCase (K := K) (.opImm .xori rd rs1 imm) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  by_cases hd : rd = 0#5
  decode_complete hd

/-- The honest `opImm_ori` witness satisfies the decoded equations. -/
private theorem opImm_ori_complete (rd rs1 : Reg) (imm : BitVec 12) : CompleteCase (K := K) (.opImm .ori rd rs1 imm) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  by_cases hd : rd = 0#5
  decode_complete hd

  calc
    σ.read rs1 &&& sext imm = (σ.read rs1 ||| sext imm) ^^^ σ.read rs1 ^^^ sext imm := or_rail_complete _ _
    _ = sext imm ^^^ (σ.read rs1 ||| sext imm) ^^^ σ.read rs1 := by ac_rfl

/-- The honest `opImm_andi` witness satisfies the decoded equations. -/
private theorem opImm_andi_complete (rd rs1 : Reg) (imm : BitVec 12) : CompleteCase (K := K) (.opImm .andi rd rs1 imm) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  by_cases hd : rd = 0#5
  decode_complete hd

/-- The honest `op_add` witness satisfies the decoded equations. -/
private theorem op_add_complete (rd rs1 rs2 : Reg) : CompleteCase (K := K) (.op .add rd rs1 rs2) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  by_cases hd : rd = 0#5
  decode_complete hd

  all_goals simpa [Adder.rows_iff]

/-- The honest `op_sub` witness satisfies the decoded equations. -/
private theorem op_sub_complete (rd rs1 rs2 : Reg) : CompleteCase (K := K) (.op .sub rd rs1 rs2) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  by_cases hd : rd = 0#5
  decode_complete hd

  rw [Adder.rows_iff, BitVec.add_comm, BitVec.sub_add_cancel]

/-- The honest `op_slt` witness satisfies the decoded equations. -/
private theorem op_slt_complete (rd rs1 rs2 : Reg) : CompleteCase (K := K) (.op .slt rd rs1 rs2) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  by_cases hd : rd = 0#5
  decode_complete hd

  exact signed_complete_word (σ.read rs1) (σ.read rs2)

/-- The honest `op_sltu` witness satisfies the decoded equations. -/
private theorem op_sltu_complete (rd rs1 rs2 : Reg) : CompleteCase (K := K) (.op .sltu rd rs1 rs2) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  by_cases hd : rd = 0#5
  decode_complete hd

  exact compare_complete_word (σ.read rs1) (σ.read rs2)

/-- The honest `op_xor` witness satisfies the decoded equations. -/
private theorem op_xor_complete (rd rs1 rs2 : Reg) : CompleteCase (K := K) (.op .xor rd rs1 rs2) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  by_cases hd : rd = 0#5
  decode_complete hd

/-- The honest `op_or` witness satisfies the decoded equations. -/
private theorem op_or_complete (rd rs1 rs2 : Reg) : CompleteCase (K := K) (.op .or rd rs1 rs2) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  by_cases hd : rd = 0#5
  decode_complete hd

  exact or_rail_complete _ _

/-- The honest `op_and` witness satisfies the decoded equations. -/
private theorem op_and_complete (rd rs1 rs2 : Reg) : CompleteCase (K := K) (.op .and rd rs1 rs2) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  by_cases hd : rd = 0#5
  decode_complete hd

/-- The honest `opW_addw` witness satisfies the decoded equations. -/
private theorem opW_addw_complete (rd rs1 rs2 : Reg) : CompleteCase (K := K) (.opW .addw rd rs1 rs2) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  by_cases hd : rd = 0#5
  decode_complete hd

  exact Adder.addw_complete (σ.read rs1) (σ.read rs2)

/-- The honest `opW_subw` witness satisfies the decoded equations. -/
private theorem opW_subw_complete (rd rs1 rs2 : Reg) : CompleteCase (K := K) (.opW .subw rd rs1 rs2) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  by_cases hd : rd = 0#5
  decode_complete hd

  exact Adder.subw_complete (σ.read rs1) (σ.read rs2)

/-- The honest `branch_beq` witness satisfies the decoded equations. -/
private theorem branch_beq_complete (rs1 rs2 : Reg) (imm : BitVec 13) : CompleteCase (K := K) (.branch .beq rs1 rs2 imm) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  decode_complete (True.intro)

  have hr := Compare.rows_complete (σ.read rs1 ^^^ σ.read rs2) 0#64
  have hg : Compare.Rows (σ.read rs1 ^^^ σ.read rs2) 0#64
      (Compare.honestPos (σ.read rs1 ^^^ σ.read rs2) 0#64) (σ.read rs1 ^^^ σ.read rs2 != 0#64) false := by
    simpa [BitVec.ult] using hr
  refine ⟨hg, ?_⟩
  by_cases heq : σ.read rs1 = σ.read rs2 <;> simp [heq]

/-- The honest `branch_bne` witness satisfies the decoded equations. -/
private theorem branch_bne_complete (rs1 rs2 : Reg) (imm : BitVec 13) : CompleteCase (K := K) (.branch .bne rs1 rs2 imm) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  decode_complete (True.intro)

  have hr := Compare.rows_complete (σ.read rs1 ^^^ σ.read rs2) 0#64
  have hg : Compare.Rows (σ.read rs1 ^^^ σ.read rs2) 0#64
      (Compare.honestPos (σ.read rs1 ^^^ σ.read rs2) 0#64) (σ.read rs1 ^^^ σ.read rs2 != 0#64) false := by
    simpa [BitVec.ult] using hr
  refine ⟨hg, ?_⟩
  by_cases heq : σ.read rs1 = σ.read rs2 <;> simp [heq]

/-- The honest `branch_blt` witness satisfies the decoded equations. -/
private theorem branch_blt_complete (rs1 rs2 : Reg) (imm : BitVec 13) : CompleteCase (K := K) (.branch .blt rs1 rs2 imm) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  decode_complete (True.intro)

  have hr := (signed_complete_word (σ.read rs1) (σ.read rs2)).1
  by_cases hb : (σ.read rs1).slt (σ.read rs2) = true <;>
    simp [ofBool, hb] at hr ⊢ <;> exact hr

/-- The honest `branch_bge` witness satisfies the decoded equations. -/
private theorem branch_bge_complete (rs1 rs2 : Reg) (imm : BitVec 13) : CompleteCase (K := K) (.branch .bge rs1 rs2 imm) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  decode_complete (True.intro)

  have hr := (signed_complete_word (σ.read rs1) (σ.read rs2)).1
  by_cases hb : (σ.read rs1).slt (σ.read rs2) = true <;>
    simp [ofBool, hb] at hr ⊢ <;> exact hr

/-- The honest `branch_bltu` witness satisfies the decoded equations. -/
private theorem branch_bltu_complete (rs1 rs2 : Reg) (imm : BitVec 13) : CompleteCase (K := K) (.branch .bltu rs1 rs2 imm) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  decode_complete (True.intro)

  have hr := Compare.rows_complete (σ.read rs1) (σ.read rs2)
  by_cases hb : (σ.read rs1).ult (σ.read rs2) = true <;>
    simp [ofBool, hb] at hr ⊢ <;> exact hr

/-- The honest `branch_bgeu` witness satisfies the decoded equations. -/
private theorem branch_bgeu_complete (rs1 rs2 : Reg) (imm : BitVec 13) : CompleteCase (K := K) (.branch .bgeu rs1 rs2 imm) := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  decode_complete (True.intro)

  have hr := Compare.rows_complete (σ.read rs1) (σ.read rs2)
  by_cases hb : (σ.read rs1).ult (σ.read rs2) = true <;>
    simp [ofBool, hb] at hr ⊢ <;> exact hr

/-- The honest `fence` witness satisfies the decoded equations. -/
private theorem fence_complete  : CompleteCase (K := K) .fence := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  decode_complete (True.intro)

/-- The honest `ecall` witness satisfies the decoded equations. -/
private theorem ecall_complete  : CompleteCase (K := K) .ecall := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  decode_complete (True.intro)

/-- The honest `ebreak` witness satisfies the decoded equations. -/
private theorem ebreak_complete  : CompleteCase (K := K) .ebreak := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  decode_complete (True.intro)

/-- The honest `success` witness satisfies the decoded equations. -/
private theorem success_complete  : CompleteCase (K := K) .success := by
  intro w hK σ σ' hi he
  simp only [exec, Option.some.injEq] at he
  subst σ'
  decode_complete (True.intro)

/-- The honest witness satisfies every decoded rail and residual of an instruction in
`Instr.inS1`. -/
private theorem exec_complete (w : Window K) (hK : 0 < K) (σ σ' : State K)
    (i : Instr) (hi : i.inS1 = true) (he : exec w i σ = some σ') :
    DecodedRelation w.lowestAddress (rowOf w.lowestAddress σ.pc i)
      (honestBase σ σ' (rowOf w.lowestAddress σ.pc i) hK)
      (honestParts w.lowestAddress i σ (rowOf w.lowestAddress σ.pc i)
        (honestBase σ σ' (rowOf w.lowestAddress σ.pc i) hK)) := by
  have apply_case (h : CompleteCase (K := K) i) := h w hK σ σ' hi he
  apply apply_case
  cases i with
  | lui rd imm => exact lui_complete rd imm
  | auipc rd imm => exact auipc_complete rd imm
  | jal rd imm => exact jal_complete rd imm
  | jalr rd rs1 imm => exact jalr_complete rd rs1 imm
  | branch op rs1 rs2 imm => cases op with
    | beq => exact branch_beq_complete rs1 rs2 imm
    | bne => exact branch_bne_complete rs1 rs2 imm
    | blt => exact branch_blt_complete rs1 rs2 imm
    | bge => exact branch_bge_complete rs1 rs2 imm
    | bltu => exact branch_bltu_complete rs1 rs2 imm
    | bgeu => exact branch_bgeu_complete rs1 rs2 imm
  | addiw rd rs1 imm => exact addiw_complete rd rs1 imm
  | opImm op rd rs1 imm => cases op with
    | addi => exact opImm_addi_complete rd rs1 imm
    | slti => exact opImm_slti_complete rd rs1 imm
    | sltiu => exact opImm_sltiu_complete rd rs1 imm
    | xori => exact opImm_xori_complete rd rs1 imm
    | ori => exact opImm_ori_complete rd rs1 imm
    | andi => exact opImm_andi_complete rd rs1 imm
  | op op rd rs1 rs2 => cases op with
    | add => exact op_add_complete rd rs1 rs2
    | sub => exact op_sub_complete rd rs1 rs2
    | slt => exact op_slt_complete rd rs1 rs2
    | sltu => exact op_sltu_complete rd rs1 rs2
    | xor => exact op_xor_complete rd rs1 rs2
    | or => exact op_or_complete rd rs1 rs2
    | and => exact op_and_complete rd rs1 rs2
    | sll | srl | sra => simp [Instr.inS1] at hi
  | opW op rd rs1 rs2 => cases op with
    | addw => exact opW_addw_complete rd rs1 rs2
    | subw => exact opW_subw_complete rd rs1 rs2
    | sllw | srlw | sraw => simp [Instr.inS1] at hi
  | fence => exact fence_complete
  | ecall => exact ecall_complete
  | ebreak => exact ebreak_complete
  | success => exact success_complete
  | load | store | shiftImm | shiftImmW | mulDiv | mulDivW => simp [Instr.inS1] at hi

/-- The honest witness of a successful step of an instruction in `Instr.inS1`: `honestBase` and
`honestParts` satisfy the obligations and the lane relation, and their update `post` is the
step's result. `cycle_complete` forgets the witness. -/
theorem cycle_complete_honest (prog : Program) (w : Window K) (hK : 0 < K) (σ σ' : State K)
    (i : Instr) (hi : i.inS1 = true) (hfetch : prog σ.pc = some i)
    (hstep : step prog w σ = some σ') :
    ∃ hob : Obligations prog w σ (rowOf w.lowestAddress σ.pc i)
        (honestBase σ σ' (rowOf w.lowestAddress σ.pc i) hK)
        (honestParts w.lowestAddress i σ (rowOf w.lowestAddress σ.pc i)
          (honestBase σ σ' (rowOf w.lowestAddress σ.pc i) hK)),
      Lane.CycleRelation (laneWords w.lowestAddress (rowOf w.lowestAddress σ.pc i)
        (honestBase σ σ' (rowOf w.lowestAddress σ.pc i) hK)
        (honestParts w.lowestAddress i σ (rowOf w.lowestAddress σ.pc i)
          (honestBase σ σ' (rowOf w.lowestAddress σ.pc i) hK))) ∧
      post σ (rowOf w.lowestAddress σ.pc i) (honestBase σ σ' (rowOf w.lowestAddress σ.pc i) hK)
        (honestParts w.lowestAddress i σ (rowOf w.lowestAddress σ.pc i)
          (honestBase σ σ' (rowOf w.lowestAddress σ.pc i) hK)) hob.ramIndex = σ' := by
  obtain ⟨_, j, hj, he, _, hsucc⟩ := (step_eq_some_iff prog w σ σ').mp hstep
  have hji : j = i := Option.some.inj (hj.symm.trans hfetch)
  subst j
  have hob := honest_obligations prog w hK σ σ' i hi hsucc
  refine ⟨hob, ?_, ?_⟩
  · exact (laneWords_relation _ _ _ _ hob.pos).mpr (exec_complete w hK σ σ' i hi he)
  · rw [post_s1 _ _ _ hi]
    exact exec_frame w σ σ' i hi he

/-- Every successful step of an instruction in `Instr.inS1` has an authenticated lane witness. -/
theorem cycle_complete (prog : Program) (w : Window K) (hK : 0 < K) (σ σ' : State K)
    (i : Instr) (hi : i.inS1 = true) (hfetch : prog σ.pc = some i)
    (hstep : step prog w σ = some σ') :
    ∃ base parts, ∃ hob : Obligations prog w σ (rowOf w.lowestAddress σ.pc i) base parts,
      Lane.CycleRelation (laneWords w.lowestAddress (rowOf w.lowestAddress σ.pc i) base parts) ∧
      post σ (rowOf w.lowestAddress σ.pc i) base parts hob.ramIndex = σ' :=
  ⟨_, _, cycle_complete_honest prog w hK σ σ' i hi hfetch hstep⟩

end BinaryJoltQed.Rv64i
