import BinaryJoltQed.Cycle.Obligations

/-!
# Soundness of one cycle

For a listed RV64I instruction other than a shift or memory access (`Instr.inS1`),
`cycle_sound` assumes an aligned program, the cycle obligations and the lane relation.
It proves that `post` is the machine's next state. The proof goes through one lemma per
constructor of an instruction that neither shifts nor accesses memory (`Instr.inS1`).
-/

namespace BinaryJoltQed.Rv64i

open BinaryJoltQed.Bytecode

variable {K : Nat}

attribute [local simp] Variant.lineFor_rails Variant.lineFor_rdExpected
  Variant.lineFor_nextPcExpected Variant.lineFor_branch straddleOutput_of_no_access

/-- RV64I has no extra address or control rails. -/
private theorem lineFor_rv64i (v : Variant) : v.lineFor .rv64i = v.line := by
  cases v <;> rfl

/-- Without a shift or a memory access the line gives the register and control words
directly. Only the branch correction can change the next PC. -/
private theorem decoded_equations {row : BytecodeRow} {base : BaseWords} {parts : SourceParts}
    {lowestAddress : Word} {variant : Variant}
    (decoded : DecodedRelation lowestAddress row base parts)
    (selected : row.variant = some variant) (noShift : variant.line.shift = none)
    (noAccess : variant.line.access = none) :
    let sources := Sources.fromParts row base parts lowestAddress
    RailRelation variant.line.rails sources parts ∧
    base.rdWriteValue = variant.line.rdExpected.eval sources ∧
    base.nextPc = variant.line.nextPcExpected.eval sources ^^^ branchOutput .rv64i variant sources ∧
    (variant.line.control.eval sources).setWidth 11 = 0 := by
  unfold DecodedRelation Configured.DecodedRelation at decoded
  rw [selected] at decoded
  obtain ⟨rails, register, _, next, control⟩ := decoded
  have hidden : Configuration.rv64i.hid = false := rfl
  have address : Configuration.rv64i.ap = false := rfl
  simp only [BytecodeRow.outputs, selected, shiftOutput, loadOutput, lineFor_rv64i,
    noShift, noAccess, Option.map_none, Option.bind_none, Option.getD_none,
    straddleOutput, exitOutput, hidden, address, Bool.false_and, Bool.false_eq_true,
    ↓reduceIte, BitVec.xor_zero] at rails register next control
  exact ⟨rails, register, next, control⟩

/-- The W adder rail and sign-extension residual determine the architectural sum. -/
private theorem add_word_result (a b c : Word)
    (h : Adder.wordHigh c = Adder.wordHigh a + Adder.wordHigh b)
    (r : c = Adder.rdSext c) : c = word32 (a + b) := by
  have hh := Adder.addw_result ((Adder.rows_iff _ _ _).mpr h) r
  change c = ((a.setWidth 32) + (b.setWidth 32)).signExtend 64 at hh
  simpa only [word32, BitVec.setWidth_add (i := 32) a b (by decide)] using hh

/-- The W subtraction rail and sign-extension residual determine the difference. -/
private theorem sub_word_result (a b c : Word)
    (h : Adder.wordHigh a = Adder.wordHigh b + Adder.wordHigh c)
    (r : c = Adder.rdSext c) : c = word32 (a - b) := by
  have hh := Adder.subw_result ((Adder.rows_iff _ _ _).mpr h) r
  change c = ((a.setWidth 32) - (b.setWidth 32)).signExtend 64 at hh
  have hs : (a - b).setWidth 32 = a.setWidth 32 - b.setWidth 32 := by
    apply BitVec.eq_sub_iff_add_eq.mpr
    rw [← BitVec.setWidth_add (a - b) b (by decide), BitVec.sub_add_cancel]
  simpa only [word32, hs] using hh

/-- The compare gate and the destination-bit residual determine the comparison word. -/
private theorem compare_word_result (a b p c : Word) (kd : Bool)
    (h : Compare.Rows a b p kd (c.getLsbD 0)) (r : c = c &&& 1#64) :
    c = ofBool (a.ult b) := by
  calc
    c = c &&& 1#64 := r
    _ = ofBool (c.getLsbD 0) := low_bit_word c
    _ = ofBool (a.ult b) := congrArg ofBool (Compare.rows_sound h)

/-- Clearing bit zero removes either possible JALR low-bit split. -/
private theorem jalr_target (next sum low : Word) (even : next.getLsbD 0 = false)
    (h : next ^^^ (low &&& 1#64) = sum) : next = sum &&& ~~~1#64 := by
  rw [← h]
  apply BitVec.eq_of_getLsbD_eq
  intro j hj
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_xor, BitVec.getLsbD_not,
    BitVec.getLsbD_one]
  by_cases hz : j = 0
  · subst j; simp only [even, Nat.reduceLT, decide_true, Bool.and_true, Bool.not_true, Bool.and_false]
  · simp only [hz, decide_false, Bool.and_false, Bool.xor_false,
      hj, decide_true, Bool.not_false, Bool.and_true]

/-- The OR rail's XOR output is equivalent to the architectural bitwise OR. -/
private theorem or_rail (a b c : Word) (h : a &&& b = c ^^^ a ^^^ b) : c = a ||| b := by
  apply BitVec.eq_of_getLsbD_eq
  intro j hj
  have hb := congrArg (fun x : Word => x.getLsbD j) h
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_xor] at hb
  simp only [BitVec.getLsbD_or]
  cases ha : a.getLsbD j <;> cases hbb : b.getLsbD j <;> cases hc : c.getLsbD j <;>
    simp only [ha, hbb, hc] at hb ⊢ <;> simp_all

/-- Soundness of the decoded update for one instruction constructor. -/
private def SoundCase (i : Instr) : Prop :=
  ∀ (prog : Program) (w : Window K) (σ : State K) (base : BaseWords) (parts : SourceParts)
    (hi : i.inS1 = true) (hob : Obligations prog w σ (rowOf w.lowestAddress σ.pc i) base parts),
    base.nextPc.getLsbD 0 = false →
    DecodedRelation w.lowestAddress (rowOf w.lowestAddress σ.pc i) base parts →
    exec w i σ = some (post σ (rowOf w.lowestAddress σ.pc i) base parts hob.ramIndex)

/-- Reduce the shared decoded forms before instruction-specific soundness reasoning. -/
local macro "decode_sound" h1:ident h2:ident hrel:ident hrail:ident hrd:ident hnpc:ident
    hctrl:ident extra:term : tactic =>
  `(tactic| (
    all_goals simp [rowOf, sourceRow, *] at $h1:ident $h2:ident
    all_goals simp only [rowOf, sourceRow, withRdX0, BitVec.ofNat_eq_ofNat, *, ↓reduceIte] at $hrel:ident
    all_goals obtain ⟨$hrail, $hrd, $hnpc, $hctrl⟩ := decoded_equations $hrel rfl rfl rfl
    all_goals simp [RailRelation, KeyKind.keys, branchForm, Variant.line, Form.eval,
      Term.eval, List.foldl, Sources.fromParts, branchOutput, Adder.rows_iff,
      $h1:term, $h2:term, $extra:term] at $hrail:ident $hrd:ident $hnpc:ident $hctrl:ident
    all_goals simp only [exec, State.next, rowOf, sourceRow, withRdX0, ImmOp.eval, RegOp.eval, RegWOp.eval]
  ))

/-- The decoded equations give the machine's `lui` update. -/
private theorem lui_sound (rd : Reg) (imm : BitVec 20) : SoundCase (K := K) (.lui rd imm) := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  by_cases hd : rd = 0#5
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl hd
  all_goals simp [hnpc, hrd, hrail, hd, State.write]

/-- The decoded equations give the machine's `auipc` update. -/
private theorem auipc_sound (rd : Reg) (imm : BitVec 20) : SoundCase (K := K) (.auipc rd imm) := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  by_cases hd : rd = 0#5
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl hd
  all_goals simp [hnpc, hrd, hrail, hd, State.write]

/-- The decoded equations give the machine's `jal` update. -/
private theorem jal_sound (rd : Reg) (imm : BitVec 21) : SoundCase (K := K) (.jal rd imm) := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  by_cases hd : rd = 0#5
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl hd
  all_goals simp [hnpc, hrd, hrail, hd, State.write]

/-- The decoded equations give the machine's `jalr` update. -/
private theorem jalr_sound (rd rs1 : Reg) (imm : BitVec 12) : SoundCase (K := K) (.jalr rd rs1 imm) := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  by_cases hd : rd = 0#5
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl hd
  all_goals simp only [write_ram]
  all_goals have ht := jalr_target _ _ _ heven hrail
  all_goals simp [ht, hrd, hd, State.write]

/-- The decoded equations give the machine's `addiw` update. -/
private theorem addiw_sound (rd rs1 : Reg) (imm : BitVec 12) : SoundCase (K := K) (.addiw rd rs1 imm) := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  by_cases hd : rd = 0#5
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl hd
  all_goals simp only [write_ram]
  · simp [hd, hnpc]

  have hv := add_word_result (σ.read rs1) (sext imm) base.rdWriteValue hrail hrd
  simp [hv, hnpc]

/-- The decoded equations give the machine's `addi` update. -/
private theorem opImm_addi_sound (rd rs1 : Reg) (imm : BitVec 12) : SoundCase (K := K) (.opImm .addi rd rs1 imm) := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  by_cases hd : rd = 0#5
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl hd
  all_goals simp only [write_ram]
  · simp [hd, hnpc]

  simp [hrail, hnpc]

/-- The decoded equations give the machine's `slti` update. -/
private theorem opImm_slti_sound (rd rs1 : Reg) (imm : BitVec 12) : SoundCase (K := K) (.opImm .slti rd rs1 imm) := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  by_cases hd : rd = 0#5
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl hd
  all_goals simp only [write_ram]
  · simp [hd, hnpc]

  change Compare.Rows (Compare.signedKey (σ.read rs1)) (Compare.signedKey (sext imm))
    (parts.pos.setWidth 64) parts.keysDiffer (base.rdWriteValue.getLsbD 0) at hrail
  have hv := compare_word_result _ _ _ _ _ hrail hrd
  rw [signed_ult] at hv
  simp [hv, hnpc]

/-- The decoded equations give the machine's `sltiu` update. -/
private theorem opImm_sltiu_sound (rd rs1 : Reg) (imm : BitVec 12) : SoundCase (K := K) (.opImm .sltiu rd rs1 imm) := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  by_cases hd : rd = 0#5
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl hd
  all_goals simp only [write_ram]
  · simp [hd, hnpc]

  have hv := compare_word_result _ _ _ _ _ hrail hrd
  simp [hv, hnpc]

/-- The decoded equations give the machine's `xori` update. -/
private theorem opImm_xori_sound (rd rs1 : Reg) (imm : BitVec 12) : SoundCase (K := K) (.opImm .xori rd rs1 imm) := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  by_cases hd : rd = 0#5
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl hd
  all_goals simp only [write_ram]
  · simp [hd, hnpc]

  simp [hrd, hnpc]

/-- The decoded equations give the machine's `ori` update. -/
private theorem opImm_ori_sound (rd rs1 : Reg) (imm : BitVec 12) : SoundCase (K := K) (.opImm .ori rd rs1 imm) := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  by_cases hd : rd = 0#5
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl hd
  all_goals simp only [write_ram]
  · simp [hd, hnpc]

  have hp : sext imm ^^^ base.rdWriteValue ^^^ σ.read rs1 =
      base.rdWriteValue ^^^ σ.read rs1 ^^^ sext imm := by ac_rfl
  rw [hp] at hrail
  have hv := or_rail _ _ _ hrail
  simp [hv, hnpc]

/-- The decoded equations give the machine's `andi` update. -/
private theorem opImm_andi_sound (rd rs1 : Reg) (imm : BitVec 12) : SoundCase (K := K) (.opImm .andi rd rs1 imm) := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  by_cases hd : rd = 0#5
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl hd
  all_goals simp only [write_ram]
  · simp [hd, hnpc]

  simp [hrail, hnpc]

/-- The decoded equations give the machine's `add` update. -/
private theorem op_add_sound (rd rs1 rs2 : Reg) : SoundCase (K := K) (.op .add rd rs1 rs2) := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  by_cases hd : rd = 0#5
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl hd
  all_goals simp only [write_ram]
  · simp [hd, hnpc]

  simp [hrail, hnpc]

/-- The decoded equations give the machine's `sub` update. -/
private theorem op_sub_sound (rd rs1 rs2 : Reg) : SoundCase (K := K) (.op .sub rd rs1 rs2) := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  by_cases hd : rd = 0#5
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl hd
  all_goals simp only [write_ram]
  · simp [hd, hnpc]

  have hv := Adder.sub_result ((Adder.rows_iff _ _ _).mpr hrail)
  simp [hv, hnpc]

/-- The decoded equations give the machine's `slt` update. -/
private theorem op_slt_sound (rd rs1 rs2 : Reg) : SoundCase (K := K) (.op .slt rd rs1 rs2) := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  by_cases hd : rd = 0#5
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl hd
  all_goals simp only [write_ram]
  · simp [hd, hnpc]

  change Compare.Rows (Compare.signedKey (σ.read rs1)) (Compare.signedKey (σ.read rs2))
    (parts.pos.setWidth 64) parts.keysDiffer (base.rdWriteValue.getLsbD 0) at hrail
  have hv := compare_word_result _ _ _ _ _ hrail hrd
  rw [signed_ult] at hv
  simp [hv, hnpc]

/-- The decoded equations give the machine's `sltu` update. -/
private theorem op_sltu_sound (rd rs1 rs2 : Reg) : SoundCase (K := K) (.op .sltu rd rs1 rs2) := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  by_cases hd : rd = 0#5
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl hd
  all_goals simp only [write_ram]
  · simp [hd, hnpc]

  have hv := compare_word_result _ _ _ _ _ hrail hrd
  simp [hv, hnpc]

/-- The decoded equations give the machine's `xor` update. -/
private theorem op_xor_sound (rd rs1 rs2 : Reg) : SoundCase (K := K) (.op .xor rd rs1 rs2) := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  by_cases hd : rd = 0#5
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl hd
  all_goals simp only [write_ram]
  · simp [hd, hnpc]

  simp [hrd, hnpc]

/-- The decoded equations give the machine's `or` update. -/
private theorem op_or_sound (rd rs1 rs2 : Reg) : SoundCase (K := K) (.op .or rd rs1 rs2) := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  by_cases hd : rd = 0#5
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl hd
  all_goals simp only [write_ram]
  · simp [hd, hnpc]

  have hv := or_rail _ _ _ hrail
  simp [hv, hnpc]

/-- The decoded equations give the machine's `and` update. -/
private theorem op_and_sound (rd rs1 rs2 : Reg) : SoundCase (K := K) (.op .and rd rs1 rs2) := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  by_cases hd : rd = 0#5
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl hd
  all_goals simp only [write_ram]
  · simp [hd, hnpc]

  simp [hrail, hnpc]

/-- The decoded equations give the machine's `addw` update. -/
private theorem opW_addw_sound (rd rs1 rs2 : Reg) : SoundCase (K := K) (.opW .addw rd rs1 rs2) := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  by_cases hd : rd = 0#5
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl hd
  all_goals simp only [write_ram]
  · simp [hd, hnpc]

  have hv := add_word_result (σ.read rs1) (σ.read rs2) base.rdWriteValue hrail hrd
  simp [hv, hnpc]

/-- The decoded equations give the machine's `subw` update. -/
private theorem opW_subw_sound (rd rs1 rs2 : Reg) : SoundCase (K := K) (.opW .subw rd rs1 rs2) := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  by_cases hd : rd = 0#5
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl hd
  all_goals simp only [write_ram]
  · simp [hd, hnpc]

  have hv := sub_word_result (σ.read rs1) (σ.read rs2) base.rdWriteValue hrail hrd
  simp [hv, hnpc]

/-- The decoded equations give the machine's `branch` update. -/
private theorem branch_sound (op : BranchOp) (rs1 rs2 : Reg) (imm : BitVec 13) : SoundCase (K := K) (.branch op rs1 rs2 imm) := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  cases op
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl (True.intro)
  all_goals simp only [write_ram]
  case beq =>
    have hk := Compare.equality_keysDiffer hrail
    have hs : parts.shouldBranch = !parts.keysDiffer := by
      cases hb : parts.shouldBranch <;> cases hk : parts.keysDiffer <;> simp [hb, hk] at hctrl ⊢
    have hn : base.nextPc = if σ.read rs1 == σ.read rs2 then σ.pc + sext imm else σ.pc + 4#64 := by
      rw [hs, hk] at hnpc
      cases he : σ.read rs1 == σ.read rs2 <;> simpa [bne, he] using hnpc
    simp [BranchOp.taken, hn]
  case bne =>
    have hk := Compare.equality_keysDiffer hrail
    have hs : parts.shouldBranch = parts.keysDiffer := by
      cases hb : parts.shouldBranch <;> cases hk : parts.keysDiffer <;> simp [hb, hk] at hctrl ⊢
    have hn : base.nextPc = if σ.read rs1 != σ.read rs2 then σ.pc + sext imm else σ.pc + 4#64 := by
      rw [hs, hk] at hnpc
      cases he : σ.read rs1 != σ.read rs2 <;> simpa [he] using hnpc
    simp [BranchOp.taken, hn]
  case blt =>
    change Compare.Rows (Compare.signedKey (σ.read rs1)) (Compare.signedKey (σ.read rs2))
      (parts.pos.setWidth 64) parts.keysDiffer ((ofBool parts.shouldBranch).getLsbD 0) at hrail
    have ht := Compare.rows_sound hrail
    rw [signed_ult] at ht
    cases hb : parts.shouldBranch <;> simp [ofBool, hb] at ht hnpc <;> simp [BranchOp.taken, ht, hnpc]
  case bge =>
    change Compare.Rows (Compare.signedKey (σ.read rs1)) (Compare.signedKey (σ.read rs2))
      (parts.pos.setWidth 64) parts.keysDiffer (!(ofBool parts.shouldBranch).getLsbD 0) at hrail
    have ht := Compare.rows_sound hrail
    rw [signed_ult] at ht
    cases hb : parts.shouldBranch <;> simp [ofBool, hb] at ht hnpc <;> simp [BranchOp.taken, ht, hnpc]
  case bltu =>
    have ht := Compare.rows_sound hrail
    cases hb : parts.shouldBranch <;> simp [hb] at ht hnpc <;> simp [BranchOp.taken, ht, hnpc]
  case bgeu =>
    have ht := Compare.rows_sound hrail
    cases hb : parts.shouldBranch <;> simp [hb] at ht hnpc <;> simp [BranchOp.taken, ht, hnpc]

/-- The decoded equations give the machine's `fence` update. -/
private theorem fence_sound  : SoundCase (K := K) .fence := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl (True.intro)
  simp [hnpc, State.write]

/-- The decoded equations give the machine's `ecall` update. -/
private theorem ecall_sound  : SoundCase (K := K) .ecall := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl (True.intro)
  simp [hnpc, State.write]

/-- The decoded equations give the machine's `ebreak` update. -/
private theorem ebreak_sound  : SoundCase (K := K) .ebreak := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl (True.intro)
  simp [hnpc, State.write]

/-- The decoded equations give the machine's `success` update. -/
private theorem success_sound  : SoundCase (K := K) .success := by
  intro prog w σ base parts hi hob heven hrel
  rw [post_s1 w.lowestAddress σ _ hi base parts hob.ramIndex]
  have h1 := hob.rs1
  have h2 := hob.rs2
  decode_sound h1 h2 hrel hrail hrd hnpc hctrl (True.intro)
  simp [hnpc, State.write]

/-- The decoded equations of an instruction in `Instr.inS1` execute the architectural update. -/
private theorem cycle_exec (prog : Program) (w : Window K) (σ : State K)
    (i : Instr) (hi : i.inS1 = true) (base : BaseWords) (parts : SourceParts)
    (hob : Obligations prog w σ (rowOf w.lowestAddress σ.pc i) base parts)
    (heven : base.nextPc.getLsbD 0 = false)
    (hrel : DecodedRelation w.lowestAddress (rowOf w.lowestAddress σ.pc i) base parts) :
    exec w i σ = some (post σ (rowOf w.lowestAddress σ.pc i) base parts hob.ramIndex) := by
  have apply_case (h : SoundCase (K := K) i) := h prog w σ base parts hi hob heven hrel
  apply apply_case
  cases i with
  | lui rd imm => exact lui_sound rd imm
  | auipc rd imm => exact auipc_sound rd imm
  | jal rd imm => exact jal_sound rd imm
  | jalr rd rs1 imm => exact jalr_sound rd rs1 imm
  | branch op rs1 rs2 imm => exact branch_sound op rs1 rs2 imm
  | addiw rd rs1 imm => exact addiw_sound rd rs1 imm
  | opImm op rd rs1 imm => cases op with
    | addi => exact opImm_addi_sound rd rs1 imm
    | slti => exact opImm_slti_sound rd rs1 imm
    | sltiu => exact opImm_sltiu_sound rd rs1 imm
    | xori => exact opImm_xori_sound rd rs1 imm
    | ori => exact opImm_ori_sound rd rs1 imm
    | andi => exact opImm_andi_sound rd rs1 imm
  | op op rd rs1 rs2 => cases op with
    | add => exact op_add_sound rd rs1 rs2
    | sub => exact op_sub_sound rd rs1 rs2
    | slt => exact op_slt_sound rd rs1 rs2
    | sltu => exact op_sltu_sound rd rs1 rs2
    | xor => exact op_xor_sound rd rs1 rs2
    | or => exact op_or_sound rd rs1 rs2
    | and => exact op_and_sound rd rs1 rs2
    | sll | srl | sra => simp [Instr.inS1] at hi
  | opW op rd rs1 rs2 => cases op with
    | addw => exact opW_addw_sound rd rs1 rs2
    | subw => exact opW_subw_sound rd rs1 rs2
    | sllw | srlw | sraw => simp [Instr.inS1] at hi
  | fence => exact fence_sound
  | ecall => exact ecall_sound
  | ebreak => exact ebreak_sound
  | success => exact success_sound
  | load | store | shiftImm | shiftImmW | mulDiv | mulDivW => simp [Instr.inS1] at hi

/-- A four-aligned word has low bit zero. -/
private theorem aligned_even (pc : Word) (h : pc.toNat % 4 = 0) : pc.getLsbD 0 = false := by
  change pc.toNat.testBit 0 = false
  simp only [Nat.testBit_zero, decide_eq_false_iff_not]
  omega

/-- Every authenticated lane cycle of an instruction in `Instr.inS1` is one machine step. -/
theorem cycle_sound (prog : Program) (hprog : prog.Aligned) (w : Window K) (σ : State K)
    (i : Instr) (hi : i.inS1 = true) (hfetch : prog σ.pc = some i)
    (base : BaseWords) (parts : SourceParts)
    (hob : Obligations prog w σ (rowOf w.lowestAddress σ.pc i) base parts)
    (hrel : Lane.CycleRelation
      (laneWords w.lowestAddress (rowOf w.lowestAddress σ.pc i) base parts)) :
    step prog w σ = some (post σ (rowOf w.lowestAddress σ.pc i) base parts hob.ramIndex) := by
  obtain ⟨j, hj⟩ := Option.isSome_iff_exists.mp hob.succ
  have hnext := (hprog _ j hj).1
  have he := cycle_exec prog w σ i hi base parts hob (aligned_even _ hnext)
    ((laneWords_relation _ _ _ _ hob.pos).mp hrel)
  have hpc : (post σ (rowOf w.lowestAddress σ.pc i) base parts hob.ramIndex).pc = base.nextPc := by
    rw [post_s1 _ _ _ hi]
  apply (step_eq_some_iff prog w σ _).mpr
  refine ⟨(hprog _ i hfetch).1, i, hfetch, he, ?_⟩
  rw [hpc]
  exact ⟨hnext, hob.succ⟩

end BinaryJoltQed.Rv64i
