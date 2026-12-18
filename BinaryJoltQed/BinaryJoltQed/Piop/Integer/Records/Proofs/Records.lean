import BinaryJoltQed.Piop.Integer.Records.Statements
import BinaryJoltQed.Piop.Integer.Records.Proofs.RecordArithmetic

/-!
# Proofs of the M-record statements

The class forms reduce to the width-specific equations in `RecordArithmetic`. Sign extension
then determines the full destination register, including for the five W opcodes.

## Main statements

* `mRecordChecks_sound`: `MRecordChecksSound`.
* `mRecordChecks_complete`: `MRecordChecksComplete`.
* `dummyRecord_checks`: `DummyRecordChecks`.
* `integerRecord_of_recordChecks`: `IntegerRecordOfRecordChecks`.
* `recordChecks_of_integerRecord`: `RecordChecksOfIntegerRecord`.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open Arithmetic

variable {w : ℕ}

/-- An integer slice of a decoded view. -/
private def readSlice (n lo len : ℕ) : ℤ := ↑(n / 2 ^ lo % 2 ^ len)

/-- A one-bit slice has the integer value of its bit. -/
private theorem read_bit (n i : ℕ) :
    readSlice n i 1 = if n.testBit i then 1 else 0 := by
  simp only [readSlice, Nat.testBit_eq_decide_div_mod_eq, decide_eq_true_eq, pow_one]
  split <;> omega

/-- The evaluation of a singleton slice is the corresponding integer. -/
private theorem eval_slice (v i n : ℕ) (a : ℕ → ℕ) :
    (LinearForm.slice v i n).eval a = readSlice (a v) i n := by
  simp [LinearForm.eval, LinearForm.slice, FormTerm.coefficient, readSlice]

/-- A constant contributes its coefficient independently of the views. -/
private theorem eval_constant (s : ℤ) (i : ℕ) (a : ℕ → ℕ) :
    (LinearForm.constant s i).eval a = s * 2 ^ i := by
  simp [LinearForm.eval, LinearForm.constant, FormTerm.coefficient]

/-- Concatenating terms adds their evaluations. -/
private theorem eval_add (f g : LinearForm) (a : ℕ → ℕ) :
    (f + g).eval a = f.eval a + g.eval a := by
  change LinearForm.eval ⟨f.terms ++ g.terms⟩ a = _
  simp [LinearForm.eval]

/-- Negating the scales subtracts the second form. -/
private theorem eval_sub (f g : LinearForm) (a : ℕ → ℕ) :
    (f - g).eval a = f.eval a - g.eval a := by
  change (f + -g).eval a = _
  rw [eval_add, sub_eq_add_neg]
  congr 1
  change LinearForm.eval ⟨g.terms.map fun t => { t with scale := -t.scale }⟩ a = _
  simp only [LinearForm.eval, List.map_map, Function.comp_def, FormTerm.coefficient]
  induction g.terms with
  | nil => simp
  | cons t ts ih =>
    rw [List.map_cons, List.map_cons, List.sum_cons, List.sum_cons, ih, neg_mul, neg_mul, neg_add]

/-- Shifting each term multiplies the form by the corresponding power of two. -/
private theorem eval_shl (f : LinearForm) (n : ℕ) (a : ℕ → ℕ) :
    (f.shl n).eval a = 2 ^ n * f.eval a := by
  simp only [LinearForm.eval, LinearForm.shl, List.map_map, Function.comp_def,
    FormTerm.coefficient, pow_add]
  induction f.terms with
  | nil => simp
  | cons t ts ih =>
    rw [List.map_cons, List.map_cons, List.sum_cons, List.sum_cons, ih, mul_add]
    ring

/-- The sign test on the source reads the most significant bit after truncation. -/
private theorem sign_word (hw : 0 < w) (x : Rv64i.Word) :
    signOf w x.toNat = (x.setWidth w).msb := by
  simp [signOf, BitVec.msb_eq_getLsbD_last,
    show w - 1 < w by omega, BitVec.getLsbD]

/-- A full slice reads the truncated register. -/
private theorem word_value (w : ℕ) (x : Rv64i.Word) :
    truncate w x.toNat = (x.setWidth w).toNat :=
  (BitVec.toNat_setWidth w x).symm

/-- Truncating a complemented source complements just the retained bits. -/
private theorem complement (hle : w ≤ 64) (x : Rv64i.Word) :
    truncate w (x.toNat ^^^ (2 ^ 64 - 1)) = 2 ^ w - 1 - (x.setWidth w).toNat := by
  rw [← BitVec.toNat_not, ← BitVec.xor_allOnes, BitVec.toNat_xor, BitVec.toNat_allOnes,
    BitVec.toNat_setWidth, truncate, Nat.xor_mod_two_pow]
  congr 1
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [Nat.testBit_mod_two_pow, Nat.testBit_two_pow_sub_one]
  by_cases h : i < w
  · simp [h, lt_of_lt_of_le h hle]
  · simp [h]

/-- The signed form subtracts the modulus exactly for negative operands. -/
private theorem signed_word (x : BitVec w) :
    (x.toNat : ℤ) - 2 ^ w * (if x.msb then 1 else 0) = x.toInt := by
  rw [BitVec.toInt_eq_msb_cond]
  cases x.msb <;> simp

/-- A full-width read does not truncate a second time. -/
private theorem read_word (x : BitVec w) : readSlice x.toNat 0 w = x.toNat := by
  simp [readSlice]

/-- Bit w − 1 of a truncated word is its sign. -/
private theorem read_sign (x : BitVec w) :
    readSlice x.toNat (w - 1) 1 = if x.msb then 1 else 0 := by
  rw [read_bit, BitVec.msb_eq_getLsbD_last]
  rfl

/-- The zero form has no terms. -/
private theorem eval_zero (a : ℕ → ℕ) : (0 : LinearForm).eval a = 0 := rfl

/-- A flag contributes its zero or one value. -/
private theorem read_flag (b : Bool) :
    readSlice (if b then 1 else 0) 0 1 = if b then 1 else 0 := by
  cases b <;> rfl

/-- Comparison reads the same two decoded views as the class forms. -/
private theorem comparison_key (c : Comparison) (w : ℕ) (r : MRecord) :
    c.Holds w r ↔ KeyCheck (c.left.view.value w r) (c.right.view.value w r) r.position
      r.keysDiffer (c.target.value w r) := Iff.rfl

/-- A product gated by a flag constrains its other factor when the flag is set. -/
private theorem gated (b : Bool) (a : ℤ) :
    (if b then 1 else 0) * a = 0 ↔ (b = true → a = 0) := by
  cases b <;> simp

/-- The zero-divisor quotient is represented by the all-ones word. -/
private theorem ones_iff (x : BitVec w) :
    (x.toNat : ℤ) - (2 ^ w - 1) = 0 ↔ x = BitVec.allOnes w := by
  rw [← BitVec.toNat_inj, BitVec.toNat_allOnes]
  have := Nat.two_pow_pos w
  rw [show (2 : ℤ) ^ w = ((2 ^ w : ℕ) : ℤ) by simp]
  omega

/-- Subtraction over integers records a natural quotient-remainder decomposition. -/
private theorem balance_iff (a b q r : ℕ) :
    (b : ℤ) * q = (a : ℤ) - r ↔ r + b * q = a := by
  rw [← Int.natCast_mul]
  omega

/-- A conditional complement of the divisor gives the signed comparison key. -/
private theorem key_value (hle : w ≤ 64) (x : Rv64i.Word) :
    truncate w (if (x.setWidth w).msb then x.toNat ^^^ (2 ^ 64 - 1) else x.toNat) =
      divisorKey (x.setWidth w) := by
  unfold divisorKey
  split
  · exact complement hle x
  · exact word_value w x

/-- The correction terms turn a complemented advice word into a signed remainder. -/
private theorem restore_value (hle : w ≤ 64) (x : BitVec w) (t : Rv64i.Word) :
    x.toInt - readSlice (truncate w (if x.msb then t.toNat ^^^ (2 ^ 64 - 1) else t.toNat)) 0 w +
        2 ^ w * (if x.msb then 1 else 0) - (if x.msb then 1 else 0) =
      x.toInt - restore x (t.setWidth w).toNat := by
  unfold restore
  cases x.msb
  · simp only [Bool.false_eq_true, ↓reduceIte, word_value, read_word, mul_zero, add_zero, sub_zero]
  · simp only [↓reduceIte, complement hle, readSlice, pow_zero, Nat.div_one, mul_one]
    have := (t.setWidth w).isLt
    rw [Nat.mod_eq_of_lt (by omega), show (2 : ℤ) ^ w = ((2 ^ w : ℕ) : ℤ) by simp]
    omega

/-- Complementing only the low bits of a tagged word preserves the sign. -/
private theorem tag_sign (hw : 0 < w) (x : Rv64i.Word) :
    readSlice (truncate w (if (x.setWidth w).msb then x.toNat ^^^ (2 ^ (w - 1) - 1)
      else x.toNat)) (w - 1) 1 = if (x.setWidth w).msb then 1 else 0 := by
  rw [read_bit]
  have bit : x.toNat.testBit (w - 1) = (x.setWidth w).msb := sign_word hw x
  cases h : (x.setWidth w).msb <;>
    simp [truncate, Nat.testBit_xor, show w - 1 < w by omega, bit, h]

/-- The low tagged part plus the retained bit is the absolute signed value. -/
private theorem tag_magnitude (hw : 0 < w) (x : Rv64i.Word) :
    readSlice (truncate w (if (x.setWidth w).msb then x.toNat ^^^ (2 ^ (w - 1) - 1)
      else x.toNat)) 0 (w - 1) + (if (x.setWidth w).msb then 1 else 0) =
      ((x.setWidth w).toInt.natAbs : ℤ) := by
  have low : x.toNat % 2 ^ (w - 1) = (x.setWidth w).toNat % 2 ^ (w - 1) := by
    rw [BitVec.toNat_setWidth w x,
      Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow _ (Nat.sub_le w 1))]
  have pow : 2 ^ w = 2 ^ (w - 1) * 2 := by rw [← pow_succ, Nat.sub_add_cancel hw]
  simp only [readSlice, truncate, pow_zero, Nat.div_one, Nat.mod_mod_of_dvd _
    (Nat.pow_dvd_pow 2 (Nat.sub_le w 1))]
  rw [BitVec.toInt_eq_msb_cond]
  cases hs : (x.setWidth w).msb
  · have lt := BitVec.toNat_lt_of_msb_false hs
    simp only [Bool.false_eq_true, ↓reduceIte, low, Nat.mod_eq_of_lt lt, add_zero, Int.natAbs_natCast]
  · have ge := BitVec.toNat_ge_of_msb_true hs
    have bound := (x.setWidth w).isLt
    have small : (x.setWidth w).toNat % 2 ^ (w - 1) = (x.setWidth w).toNat - 2 ^ (w - 1) := by
      rw [Nat.mod_eq_sub_mod ge, Nat.mod_eq_of_lt (by omega)]
    have inv : (x.toNat ^^^ (2 ^ (w - 1) - 1)) % 2 ^ (w - 1) =
        2 ^ (w - 1) - 1 - x.toNat % 2 ^ (w - 1) := by
      rw [Nat.xor_mod_two_pow, Nat.mod_eq_of_lt (show 2 ^ (w - 1) - 1 < 2 ^ (w - 1) by
        have := Nat.two_pow_pos (w - 1); omega)]
      simpa only [BitVec.toNat_xor, BitVec.toNat_allOnes, BitVec.toNat_setWidth] using
        (congrArg BitVec.toNat (BitVec.xor_allOnes (x := x.setWidth (w - 1)))).trans
          BitVec.toNat_not
    simp only [↓reduceIte, inv, low, small]
    omega

/-- The two decoded parts agree with the advice split before adding the zero flag. -/
private theorem split_value (w : ℕ) (t : Rv64i.Word) (p : Fin 64) :
    splitPacked w t.toNat p = parts (t.setWidth w) p := by
  simp only [splitPacked, parts, word_value]

/-- The quotient fits a whole word even when the split position is out of bounds. -/
private theorem read_quotient (t : BitVec w) (p : Fin 64) :
    readSlice (parts t p).1 0 w = (parts t p).1 := by
  have lt : (parts t p).1 < 2 ^ w := by
    unfold parts
    split
    · exact Nat.two_pow_pos _
    · exact lt_of_le_of_lt (Nat.div_le_self _ _) t.isLt
  simp [readSlice, Nat.mod_eq_of_lt lt]

/-- The gap lies strictly below its flag bit, so the two slices separate. -/
private theorem gap_values (t : BitVec w) (p : Fin 64) (z : Bool) :
    let g := (parts t p).2
    let value := g ||| (if z then 2 ^ (w - 1) else 0)
    readSlice value 0 (w - 1) = g ∧ readSlice value (w - 1) 1 = if z then 1 else 0 := by
  have lt : (parts t p).2 < 2 ^ (w - 1) := by
    unfold parts
    split
    · exact Nat.two_pow_pos _
    · exact lt_of_lt_of_le (Nat.mod_lt _ (Nat.two_pow_pos _))
        (Nat.pow_le_pow_right (by decide) (by omega))
  dsimp only
  rw [read_bit]
  cases z <;>
    simp [readSlice, Nat.testBit_or, Nat.testBit_lt_two_pow lt, Nat.or_mod_two_pow,
      Nat.mod_eq_of_lt lt, Nat.testBit_two_pow_self]

/-- The sign difference may be nonzero only at magnitude zero. -/
private theorem matching_signs (a b : Bool) (m : ℕ) :
    ((if a then 1 else 0) - (if b then 1 else 0)) * (m : ℤ) = 0 ↔
      (m ≠ 0 → a = b) := by
  cases a <;> cases b <;> simp

/-- The gap equation enforces equality to zero or the difference minus one. -/
private theorem gap_iff (z : Bool) (v r g : ℕ) :
    (1 - (if z then 1 else 0)) * ((v : ℤ) - r - 1) = g ↔
      if z then g = 0 else g + r + 1 = v := by
  cases z <;> simp <;> omega

/-- The raw class checks at a given width, with the register extension handled separately. -/
private def core (c : IntegerClass) (r : MRecord) : Prop :=
  (∀ e ∈ c.equations, e.left.eval (c.viewValues r) * e.right.eval (c.viewValues r) =
    e.output.eval (c.viewValues r)) ∧ (∀ cmp ∈ c.comparison, cmp.Holds c.width r)

/-- Evaluating the word forms gives the decoded arithmetic for each shape. -/
private theorem core_iff (hw : 1 < w) (hle : w ≤ 64) (s : Shape) (r : MRecord) :
    core (s.integerClass w) r ↔ Equations s (r.rs1.setWidth w) (r.rs2.setWidth w)
      (r.rd.setWidth w) (r.advice.setWidth w) r.position r.zeroDivisor r.overflow r.keysDiffer := by
  cases s <;>
    simp only [core, Shape.integerClass, hw, ↓reduceIte, List.forall_mem_cons,
      List.not_mem_nil, false_implies, implies_true, and_true, Option.mem_def, reduceCtorEq,
      Option.some.injEq, forall_eq', eval_slice, eval_constant, eval_add, eval_sub, eval_shl,
      IntegerClass.viewValues, List.cons_append, List.nil_append, List.getElem?_cons_zero,
      List.getElem?_cons_succ, Equations, eval_zero, comparison_key, ComparisonKey.view,
      LessThanTarget.value, pow_zero, one_mul]
  all_goals
    dsimp (config := { instances := true }) only [ViewKind.value, MRecord.word, MRecord.flag]
    simp only [word_value, sign_word (by omega : 0 < w),
      read_word, read_sign, signed_word]
  case mul | mulhu => norm_cast
  case divu | remu =>
    simp only [read_flag, balance_iff, gated, ones_iff, Unsigned, and_assoc]
  case div =>
    rw [restore_value hle]
    have zero (x : BitVec w) : x.toNat = 0 ↔ x = 0 := by rw [← BitVec.toNat_inj]; rfl
    simp only [read_flag, key_value hle, gated, ones_iff, Signed, and_assoc,
      Int.natCast_eq_zero, zero, add_eq_zero_iff_eq_neg, mul_ite, mul_one, mul_zero]
  case rem =>
    have pos : 0 < w := by omega
    have gap := gap_values (r.advice.setWidth w) r.position r.zeroDivisor
    simp only [tag_sign pos, tag_magnitude pos, split_value, read_quotient, gap.1, gap.2,
      Remainder, balance_iff, gap_iff, gated, Int.natCast_eq_zero, matching_signs]

/-- Shifting the low half into the sign position and back sign-extends it. -/
private theorem extension_iff (d : Rv64i.Word) :
    SignExtended 31 d ↔ (d.setWidth 32).signExtend 64 = d := by
  have shift : (d <<< 32).sshiftRight 32 = (d.setWidth 32).signExtend 64 := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    rw [BitVec.getLsbD_sshiftRight, BitVec.getLsbD_signExtend]
    by_cases h : i < 32
    · simp [h, hi, show 32 + i < 64 by omega, show ¬64 ≤ i by omega,
        show ¬32 + i < 32 by omega]
    · simp [h, hi, show ¬32 + i < 64 by omega, show ¬64 ≤ i by omega,
        BitVec.msb_eq_getLsbD_last]
  exact iff_of_eq (congrArg (· = d) shift)

/-- Truncation recovers any operand-width word from its extended register value. -/
private theorem truncate_extension (hle : w ≤ 64) (d : BitVec w) :
    (d.signExtend 64).setWidth w = d := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [BitVec.getLsbD_setWidth, BitVec.getLsbD_signExtend]
  simp [hi, lt_of_lt_of_le hi hle]

/-- Each opcode reserves a sign bit and fits the register. -/
private theorem width_bounds (op : MOpcode) : 1 < op.width ∧ op.width ≤ 64 := by
  cases op <;> simp [MOpcode.width]

/-- The shape's equations constrain the low word, and the extension fixes all remaining bits. -/
private theorem checks_iff (op : MOpcode) (r : MRecord) :
    MRecordChecks op r ↔
      Equations op.shape (r.rs1.setWidth op.width) (r.rs2.setWidth op.width)
        (r.rd.setWidth op.width) (r.advice.setWidth op.width) r.position
        r.zeroDivisor r.overflow r.keysDiffer ∧
      (r.rd.setWidth op.width).signExtend 64 = r.rd := by
  obtain ⟨hw, hle⟩ := width_bounds op
  rw [← core_iff hw hle]
  have width : op.integerClass.width = op.width := by
    unfold MOpcode.integerClass
    cases op.shape <;> rfl
  have extension : op.integerClass.signExtension =
      if op.width < 64 then some (op.width - 1) else none := by
    unfold MOpcode.integerClass
    cases op.shape <;> rfl
  unfold MRecordChecks ClassEquationsHold SparseChecksHold core
  rw [← and_assoc, ← show op.integerClass = op.shape.integerClass op.width from rfl,
    width, extension]
  apply and_congr_right
  intro _
  cases op <;> simp [MOpcode.width, extension_iff]

/-- Extracting the upper half of a doubleword takes the quotient modulo one word. -/
private theorem high_int (n : ℤ) :
    Rv64i.high (BitVec.ofInt 128 n) = BitVec.ofInt 64 (n / 2 ^ 64) := by
  apply BitVec.eq_of_toNat_eq
  rw [Rv64i.high, BitVec.extractLsb'_toNat, Nat.shiftRight_eq_div_pow,
    BitVec.toNat_ofInt, BitVec.toNat_ofInt]
  omega

/-- The decoded result agrees with the ISA at each opcode's width. -/
private theorem eval_eq (op : MOpcode) (a b : Rv64i.Word) :
    op.eval a b = (result op.shape (a.setWidth op.width) (b.setWidth op.width)).signExtend 64 := by
  cases op with
  | inr op => cases op <;> rfl
  | inl op =>
    cases op <;> simp only [MOpcode.eval, Sum.elim_inl, MOpcode.shape, MOpcode.width,
      BitVec.setWidth_eq, BitVec.signExtend_eq, result, Rv64i.MulDivOp.eval]
    case mulh =>
      rw [← high_int, BitVec.ofInt_mul]
      rfl
    case mulhsu =>
      rw [← high_int, BitVec.ofInt_mul, BitVec.ofInt_natCast, BitVec.ofNat_toNat]
      rfl
    case mulhu =>
      have h := high_int ((a.toNat : ℤ) * b.toNat)
      rw [BitVec.ofInt_mul, BitVec.ofInt_natCast, BitVec.ofInt_natCast, BitVec.ofNat_toNat,
        BitVec.ofNat_toNat, ← Int.natCast_mul, ← show (↑(2 ^ 64 : ℕ) : ℤ) = 2 ^ 64 by simp,
        ← Int.natCast_ediv, BitVec.ofInt_natCast] at h
      exact h
    all_goals rfl

/-- The checks of an M record give the ISA result. -/
theorem mRecordChecks_sound : MRecordChecksSound := by
  intro op r checks
  obtain ⟨eqs, extension⟩ := (checks_iff op r).mp checks
  obtain ⟨hw, hle⟩ := width_bounds op
  have low := (equations_iff (by omega) hle op.shape _ _ _).mp
    ⟨_, r.position, r.zeroDivisor, r.overflow, r.keysDiffer, eqs⟩
  rw [eval_eq, ← low, extension]

/-- Every ISA result has a record that passes its class's checks. -/
theorem mRecordChecks_complete : MRecordChecksComplete := by
  intro op a b
  obtain ⟨hw, hle⟩ := width_bounds op
  obtain ⟨t, p, z, v, k, eqs⟩ := (equations_iff (by omega) hle op.shape
    (a.setWidth op.width) (b.setWidth op.width) _).mpr rfl
  refine ⟨⟨a, b, op.eval a b, t.signExtend 64, p, z, v, k⟩, rfl, rfl, rfl, ?_⟩
  rw [checks_iff, eval_eq]
  simp only [truncate_extension hle, eqs, and_self]

/-- The padding record is the honest record on zero operands. -/
theorem dummyRecord_checks : DummyRecordChecks := by
  intro op
  have checks : MRecordChecks op (dummyRecord op) := by
    rw [checks_iff]
    cases op with
    | inl s | inr s =>
      cases s <;> simp only [dummyRecord, MOpcode.shape, MOpcode.width, Equations, Unsigned,
        Signed, Remainder, KeyCheck, Bool.false_eq_true, ↓reduceIte, true_implies, false_implies,
        true_and] <;> (repeat' apply And.intro) <;> first | rfl | decide
  have sources : (dummyRecord op).rs1 = 0 ∧ (dummyRecord op).rs2 = 0 := by
    unfold dummyRecord
    cases op.shape <;> exact ⟨rfl, rfl⟩
  have result := mRecordChecks_sound op _ checks
  rw [sources.1, sources.2] at result
  exact ⟨sources.1, sources.2, result, checks⟩

/-- The checks of a cycle's record give the cycle's integer-record obligation. -/
theorem integerRecord_of_recordChecks : IntegerRecordOfRecordChecks := by
  intro cycle op mode checks
  have result := mRecordChecks_sound op _ checks
  unfold Rv64i.Configured.IntegerRecord
  rw [mode]
  cases op <;> exact result

/-- An honest M cycle has a record that passes its checks. -/
theorem recordChecks_of_integerRecord : RecordChecksOfIntegerRecord := by
  intro row base op mode honest
  have result : base.rdWriteValue = op.eval base.rs1Value base.rs2Value := by
    unfold Rv64i.Configured.IntegerRecord at honest
    rw [mode] at honest
    cases op <;> exact honest
  rw [result]
  exact mRecordChecks_complete op _ _

end BinaryJoltQed.Piop.Integer.Records
