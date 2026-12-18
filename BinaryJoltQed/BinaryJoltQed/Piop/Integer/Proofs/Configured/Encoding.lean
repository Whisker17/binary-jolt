import BinaryJoltQed.Piop.Integer.ConfiguredStatements

/-!
# The configured M encoder

The comparison certificate uses the most significant bit of the XOR. Signed remainder
instead packs the quotient above the gap, whose bit length leaves room for that quotient.
The class equations below evaluate these fields at either supported operand width.
-/

namespace BinaryJoltQed.Piop.Integer

open Records Rv64i

/-- An XOR with the low mask complements exactly the low digits. -/
private lemma xorMask (n w : ℕ) :
    (n ^^^ (2 ^ w - 1)) % 2 ^ w = 2 ^ w - 1 - n % 2 ^ w := by
  have h := BitVec.toNat_xor (BitVec.ofNat w n) (BitVec.allOnes w)
  rw [BitVec.xor_allOnes, BitVec.toNat_not, BitVec.toNat_allOnes, BitVec.toNat_ofNat] at h
  rw [Nat.xor_mod_two_pow, Nat.mod_eq_of_lt (show 2 ^ w - 1 < 2 ^ w by
    have := Nat.two_pow_pos w
    omega), h]

/-- At the highest differing bit the right digit gives the unsigned order. -/
private lemma rightDigit {x y k : ℕ} (h : (x ^^^ y) / 2 ^ k = 1) :
    y.testBit k = decide (x < y) := by
  have different := congrArg (fun n : ℕ => n % 2) h
  rw [Nat.xor_div_two_pow, show 2 = 2 ^ 1 from rfl, Nat.xor_mod_two_pow] at different
  have same := congrArg (fun n : ℕ => n / 2) h
  rw [Nat.xor_div_two_pow, show 2 = 2 ^ 1 from rfl, Nat.xor_div_two_pow] at same
  have high := Nat.xor_eq_zero_iff.mp (show x / 2 ^ k / 2 ^ 1 ^^^ y / 2 ^ k / 2 ^ 1 = 0 from same)
  have order : x < y ↔ x / 2 ^ k < y / 2 ^ k := by
    have hne : x / 2 ^ k ≠ y / 2 ^ k := by
      intro he
      rw [Nat.xor_div_two_pow, he, Nat.xor_self] at h
      contradiction
    exact ⟨fun hxy => lt_of_le_of_ne (Nat.div_le_div_right hxy.le) hne, fun hxy =>
      lt_of_not_ge fun hyx => (not_le.mpr hxy) (Nat.div_le_div_right hyx)⟩
  have low : x / 2 ^ k % 2 ≠ y / 2 ^ k % 2 := by
    intro he
    change x / 2 ^ k % 2 ^^^ y / 2 ^ k % 2 = 1 at different
    rw [he, Nat.xor_self] at different
    contradiction
  simp only [Nat.testBit_eq_decide_div_mod_eq, order]
  apply decide_eq_decide.mpr
  omega

/-- The highest differing bit fits the position field and certifies the comparison target. -/
private lemma comparisonCertificate {x y : ℕ} (hx : x < 2 ^ 64) (hy : y < 2 ^ 64) :
    let d := x ^^^ y
    let k := (Fin.ofNat 64 d.log2).val
    if decide (d ≠ 0) then d / 2 ^ k = 1 ∧ y.testBit k = decide (x < y)
    else d = 0 ∧ decide (x < y) = false := by
  dsimp only
  by_cases hz : x ^^^ y = 0
  · rw [Nat.xor_eq_zero_iff.mp hz]
    simp
  have bound := (Nat.log2_lt hz).mpr (Nat.xor_lt_two_pow hx hy)
  have top : (x ^^^ y) / 2 ^ (x ^^^ y).log2 = 1 := by
    apply Nat.div_eq_of_lt_le
    · simpa using Nat.log2_self_le hz
    · simpa [pow_succ, Nat.mul_comm] using (Nat.lt_log2_self (n := x ^^^ y))
  simp only [decide_eq_true hz, ↓reduceIte, Fin.ofNat, Nat.mod_eq_of_lt bound]
  exact ⟨top, rightDigit top⟩

/-- The split chosen for signed remainder fits together with the quotient. -/
private lemma packedSplit {a b w : ℕ} (hw : 1 < w) (hw' : w ≤ 64)
    (ha : a ≤ 2 ^ (w - 1)) (hb : b ≤ 2 ^ (w - 1)) :
    let gap := b - a % b - 1
    let split := if gap = 0 then 0 else gap.log2 + 1
    let packed := gap + a / b * 2 ^ split
    splitPacked w (BitVec.ofNat 64 packed).toNat (Fin.ofNat 64 split) = (a / b, gap) := by
  intro gap split packed
  have half := Nat.two_pow_pred_add_two_pow_pred (show 0 < w by omega)
  have gapLt : gap < 2 ^ (w - 1) := by
    have := Nat.two_pow_pos (w - 1)
    unfold gap
    omega
  have splitLt : split < w := by
    unfold split
    split
    · omega
    · rename_i h
      have := (Nat.log2_lt h).mpr gapLt
      omega
  have fits : gap < 2 ^ split := by
    unfold split
    split
    · rename_i hz
      simp [hz]
    · exact Nat.lt_log2_self
  have packedLt : packed < 2 ^ w := by
    by_cases hz : gap = 0
    · simp only [packed, split, hz, ↓reduceIte, pow_zero, Nat.mul_one, Nat.zero_add]
      have := Nat.div_le_self a b
      have := Nat.two_pow_pos (w - 1)
      omega
    have scale : 2 ^ split ≤ gap * 2 := by
      rw [show split = gap.log2 + 1 from ite_eq_right hz, pow_succ]
      exact Nat.mul_le_mul_right _ (Nat.log2_self_le hz)
    by_cases hq : a / b = 0
    · simp only [packed, hq, Nat.zero_mul, Nat.add_zero]
      omega
    have hgap : gap < b := by unfold gap at *; omega
    have hqb := Nat.div_add_mod a b
    have hqgap := Nat.mul_le_mul_left (a / b) scale
    have strict := Nat.mul_lt_mul_of_pos_left hgap (Nat.pos_of_ne_zero hq)
    have smaller : a / b * 2 ^ split < 2 ^ w := by
      rw [← Nat.mul_assoc, Nat.mul_two] at hqgap
      rw [Nat.mul_comm b] at hqb
      omega
    -- Both sides of the strict bound are multiples of the split radix, leaving room for the gap.
    have factor : 2 ^ w = 2 ^ (w - split) * 2 ^ split := by
      rw [← pow_add, Nat.sub_add_cancel splitLt.le]
    rw [factor] at smaller ⊢
    have next := Nat.mul_le_mul_right (2 ^ split) (Nat.lt_of_mul_lt_mul_right smaller)
    rw [Nat.succ_mul] at next
    unfold packed
    omega
  have packed64 := lt_of_lt_of_le packedLt (Nat.pow_le_pow_right (by decide) hw')
  simp only [splitPacked, BitVec.toNat_ofNat, Nat.mod_eq_of_lt packed64, Fin.ofNat,
    Nat.mod_eq_of_lt (show split < 64 by omega), Nat.not_le.mpr splitLt, ↓reduceIte,
    truncate, Nat.mod_eq_of_lt packedLt, packed, Nat.add_mul_mod_self_right,
    Nat.mod_eq_of_lt fits, Nat.add_mul_div_right _ _ (Nat.two_pow_pos split), Nat.div_eq_of_lt fits,
    Nat.zero_add]

/-- Concatenation appends the summands of both linear forms. -/
private lemma addTerms (x y : LinearForm) : (x + y).terms = x.terms ++ y.terms := rfl

/-- A subtracted form contributes terms with negated scales. -/
private lemma subTerms (x y : LinearForm) :
    (x - y).terms = x.terms ++ y.terms.map fun t => { t with scale := -t.scale } := rfl

/-- The empty linear form has no terms. -/
private lemma zeroTerms : (0 : LinearForm).terms = [] := rfl

/-- The arithmetic and comparison checks, before the separate W sign extension. -/
private def coreChecks (shape : Shape) (w : ℕ) (r : MRecord) : Prop :=
  let cls := shape.integerClass w
  let v := cls.viewValues r
  (∀ eq ∈ cls.equations, eq.left.eval v * eq.right.eval v = eq.output.eval v) ∧
    ∀ c ∈ cls.comparison, c.Holds w r

-- Expand the finite class formulas without moving natural-number slices through casts.
local macro "class_simp" : tactic => `(tactic|
  simp only [coreChecks, Shape.integerClass, List.forall_mem_cons, List.not_mem_nil,
    false_implies, implies_true, and_true, LinearForm.eval, LinearForm.slice, LinearForm.shl,
    LinearForm.constant, FormTerm.coefficient, IntegerClass.viewValues, ViewKind.value,
    MRecord.word, MRecord.flag, truncate, addTerms, subTerms, zeroTerms, List.append_nil,
    List.nil_append, List.cons_append, List.map_nil, List.map_cons, List.sum_nil, List.sum_cons,
    List.getElem?_cons_zero, List.getElem?_cons_succ, pow_zero, pow_one, Nat.div_one,
    Nat.mod_mod, Nat.zero_add, add_zero, one_mul, mul_one, neg_mul, neg_one_mul,
    Option.mem_def, Option.some.injEq, forall_eq, forall_eq', reduceCtorEq, Comparison.Holds,
    ComparisonKey.view, LessThanTarget.value])

variable {w : ℕ}

/-- Restriction to the operand width preserves its sign bit. -/
private lemma signLow (hw : 1 < w) {a : Rv64i.Word} {x : BitVec w}
    (h : a.toNat % 2 ^ w = x.toNat) : signOf w a.toNat = x.msb := by
  rw [signOf, BitVec.msb_eq_getLsbD_last, ← BitVec.testBit_toNat]
  rw [← h, Nat.testBit_mod_two_pow]
  simp [show w - 1 < w by omega]

/-- The magnitude used by the encoder is the absolute value of the signed operand. -/
private lemma magnitude (x : BitVec w) :
    (if signOf w x.toNat then 2 ^ w - x.toNat else x.toNat) = x.toInt.natAbs := by
  rw [signOf, BitVec.testBit_toNat, ← BitVec.msb_eq_getLsbD_last]
  rw [BitVec.toInt_eq_msb_cond]
  have := x.isLt
  split <;> omega

/-- The minimum signed value has the largest magnitude. -/
private lemma magnitudeBound (hw : 1 < w) (x : BitVec w) :
    x.toInt.natAbs ≤ 2 ^ (w - 1) := by
  have := Nat.two_pow_pred_add_two_pow_pred (show 0 < w by omega)
  have := x.isLt
  rw [BitVec.toInt_eq_toNat_cond]
  split <;> omega

/-- Extracting the sign bit as a one-bit slice gives zero or one. -/
private lemma signSlice (x : BitVec w) :
    x.toNat / 2 ^ (w - 1) % 2 = if x.msb then 1 else 0 := by
  rw [BitVec.msb_eq_getLsbD_last, ← BitVec.testBit_toNat]
  rw [Nat.testBit_eq_decide_div_mod_eq]
  split <;> simp_all

/-- The signed linear form is the signed interpretation of the operand. -/
private lemma signedSlice (x : BitVec w) :
    (x.toNat : ℤ) + -(2 ^ w * (↑(x.toNat / 2 ^ (w - 1) % 2) : ℤ)) = x.toInt := by
  rw [signSlice, BitVec.toInt_eq_msb_cond]
  split <;> simp [sub_eq_add_neg]

/-- The low bits of the full complement are the complement in the operand width. -/
private lemma complementLow (hw' : w ≤ 64) (a : Rv64i.Word) :
    (a.toNat ^^^ (2 ^ 64 - 1)) % 2 ^ w = 2 ^ w - 1 - a.toNat % 2 ^ w := by
  have mask : (2 ^ 64 - 1) % 2 ^ w = 2 ^ w - 1 := by
    have factor : 2 ^ 64 = 2 ^ (64 - w) * 2 ^ w := by rw [← pow_add, Nat.sub_add_cancel hw']
    have pos := Nat.two_pow_pos (64 - w)
    have p := Nat.two_pow_pos w
    rw [factor, show 2 ^ (64 - w) * 2 ^ w - 1 =
      2 ^ w - 1 + (2 ^ (64 - w) - 1) * 2 ^ w by
        rw [Nat.sub_mul, Nat.one_mul]
        have := Nat.le_mul_of_pos_left (2 ^ w) pos
        omega, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (by omega)]
  rw [← xorMask, Nat.xor_mod_two_pow, Nat.xor_mod_two_pow, mask,
    Nat.mod_eq_of_lt (show 2 ^ w - 1 < 2 ^ w by have := Nat.two_pow_pos w; omega)]

/-- A field that fits the operand width is unchanged by the two truncations. -/
private lemma adviceLow (hw' : w ≤ 64) {n : ℕ} (hn : n < 2 ^ w) :
    (BitVec.ofNat 64 n).toNat % 2 ^ w = n := by
  rw [BitVec.toNat_ofNat, Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow _ hw'), Nat.mod_eq_of_lt hn]

/-- The tagged view keeps the sign and complements exactly the low magnitude bits. -/
private lemma taggedSlices (hw : 1 < w) {a : Rv64i.Word} {x : BitVec w}
    (h : a.toNat % 2 ^ w = x.toNat) :
    let v := (if signOf w a.toNat then a.toNat ^^^ (2 ^ (w - 1) - 1) else a.toNat) % 2 ^ w
    v % 2 ^ (w - 1) = x.toInt.natAbs - (if x.msb then 1 else 0) ∧
    v / 2 ^ (w - 1) % 2 = (if x.msb then 1 else 0) := by
  intro v
  have half := Nat.two_pow_pred_add_two_pow_pred (show 0 < w by omega)
  have pos := Nat.two_pow_pos (w - 1)
  have low : a.toNat % 2 ^ (w - 1) = x.toNat % 2 ^ (w - 1) := by
    rw [← h, Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow _ (Nat.sub_le _ _))]
  constructor
  · unfold v
    rw [signLow hw h, Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow _ (Nat.sub_le _ _)),
      BitVec.toInt_eq_msb_cond]
    split
    · rename_i neg
      have := BitVec.toInt_neg_of_msb_true neg
      rw [BitVec.toInt_neg_iff] at this
      rw [xorMask, low, Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by have := x.isLt; omega)]
      have := x.isLt
      omega
    · rename_i posSign
      have := BitVec.toInt_nonneg_of_msb_false (Bool.eq_false_iff.mpr posSign)
      have lt : x.toNat < 2 ^ (w - 1) := by
        have := mt BitVec.toInt_neg_iff.mpr (not_lt.mpr this)
        omega
      rw [low, Nat.mod_eq_of_lt lt]
      simp
  · have same : v.testBit (w - 1) = x.msb := by
      unfold v
      rw [Nat.testBit_mod_two_pow]
      split <;> simp [show w - 1 < w by omega, Nat.testBit_xor,
        Nat.testBit_eq_false_of_lt (show 2 ^ (w - 1) - 1 < 2 ^ (w - 1) by omega),
        ← signLow hw h, signOf]
    rw [Nat.testBit_eq_decide_div_mod_eq] at same
    rw [← same]
    split <;> simp_all

/-- The signed remainder is zero or has the dividend's sign. -/
private lemma remainderSign (x y : BitVec w) :
    (x.srem y).msb = x.msb ∨ (x.srem y).toInt.natAbs = 0 := by
  have h := BitVec.toInt_srem x y
  cases hx : x.msb <;> cases hz : (x.srem y).msb
  · exact .inl rfl
  · have := BitVec.toInt_neg_of_msb_true hz
    have := Int.tmod_nonneg y.toInt (BitVec.toInt_nonneg_of_msb_false hx)
    omega
  · have := BitVec.toInt_nonneg_of_msb_false hz
    have := Int.tmod_nonneg y.toInt (neg_nonneg.mpr (BitVec.toInt_neg_of_msb_true hx).le)
    rw [Int.neg_tmod] at this
    right
    omega
  · exact .inl rfl

/-- A signed remainder's two tagged slices sum to its magnitude. -/
private lemma taggedSum (x : BitVec w) :
    (↑(x.toInt.natAbs - (if x.msb then 1 else 0)) : ℤ) +
      ↑(if x.msb then (1 : ℕ) else 0) = ↑x.toInt.natAbs := by
  split
  · rename_i h
    have := BitVec.toInt_neg_of_msb_true h
    omega
  · simp

/-- The original operands, ISA result and encoder fields as a class record. -/
private def encoded (a b rd : Rv64i.Word) (f : Constraints.Run.IntegerFields) : MRecord :=
  ⟨a, b, rd, f.advice, f.position, f.zeroDivisor, f.overflow, f.keysDiffer⟩

/-- The comparison recipe for a nonnegative remainder implements the divisor target. -/
private lemma unsignedCertificate (a b : BitVec w) (hw' : w ≤ 64) :
    let r := a.toNat % b.toNat
    let d := r ^^^ b.toNat
    let k := (Fin.ofNat 64 d.log2).val
    let target := !decide (b.toNat = 0)
    if decide (d ≠ 0) then d / 2 ^ k = 1 ∧ b.toNat.testBit k = target
    else d = 0 ∧ target = false := by
  have target : (!decide (b.toNat = 0)) = decide (a.toNat % b.toNat < b.toNat) := by
    by_cases h : b.toNat = 0
    · simp [h]
    · simp [h, Nat.mod_lt _ (Nat.pos_of_ne_zero h)]
  dsimp only
  rw [target]
  exact comparisonCertificate ((Nat.mod_le _ _).trans_lt (BitVec.toNat_lt_twoPow_of_le hw'))
    (BitVec.toNat_lt_twoPow_of_le hw')

/-- Unsigned division and remainder share the quotient, remainder and zero guard. -/
private lemma unsignedEquations (a b : BitVec w) :
    let q := if b = 0 then BitVec.allOnes w else a.udiv b
    (b.toNat : ℤ) * ↑q.toNat = ↑a.toNat + -↑(a.toNat % b.toNat) ∧
    (↑((if decide (b.toNat = 0) then 1 else 0 : ℕ) % 2) : ℤ) *
      (↑q.toNat + (-2 ^ w + - -1)) = 0 := by
  by_cases h : b = 0
  · subst b
    have := Nat.two_pow_pos w
    simp [BitVec.toNat_allOnes, Int.ofNat_sub (show 1 ≤ 2 ^ w from this)]
  have ne : b.toNat ≠ 0 := by simpa [BitVec.toNat_eq] using h
  simp only [ite_eq_right h, decide_eq_false ne, Bool.false_eq_true,
    ↓reduceIte]
  have div : (a.udiv b).toNat = a.toNat / b.toNat := BitVec.toNat_udiv
  rw [div]
  have := congrArg (fun n : ℕ => (n : ℤ)) (Nat.div_add_mod a.toNat b.toNat)
  simp only [Nat.cast_add, Nat.cast_mul] at this
  constructor
  · omega
  · simp

/-- The unsigned quotient uses the all-ones convention when the divisor vanishes. -/
private lemma quotientValue (a b : BitVec w) :
    (if decide (b.toNat = 0) then 2 ^ w - 1 else a.toNat / b.toNat) =
      (if b = 0 then BitVec.allOnes w else a.udiv b).toNat := by
  split
  · rename_i h
    have zero : b = 0 := BitVec.eq_of_toNat_eq (by simpa using h)
    simp [zero]
  · rename_i h
    have ne : b ≠ 0 := fun h' => h (by simp [h'])
    rw [ite_eq_right ne]
    exact BitVec.toNat_udiv.symm

/-- Both unsigned shapes read the same two values in opposite positions. -/
private lemma unsignedChecks (hw' : w ≤ 64) (a b rd : Rv64i.Word) (x y : BitVec w)
    (ha : a.toNat % 2 ^ w = x.toNat) (hb : b.toNat % 2 ^ w = y.toNat) :
    let q := if y = 0 then BitVec.allOnes w else x.udiv y
    let r := x.toNat % y.toNat
    (rd.toNat % 2 ^ w = q.toNat → coreChecks .divu w
      (encoded a b rd (comparisonFields r r y.toNat (decide (y.toNat = 0)) false))) ∧
    (rd.toNat % 2 ^ w = (x.umod y).toNat → coreChecks .remu w
      (encoded a b rd (comparisonFields q.toNat r y.toNat (decide (y.toNat = 0)) false))) := by
  intro q r
  have qLow := adviceLow hw' q.isLt
  have rLow := adviceLow hw' (show r < 2 ^ w from (Nat.mod_le _ _).trans_lt x.isLt)
  constructor <;> intro result <;> class_simp <;>
    simp only [encoded, comparisonFields, ha, hb, result, qLow, rLow] <;>
    exact ⟨unsignedEquations x y, unsignedCertificate x y hw'⟩

/-- The high bit of the gap view is the zero-divisor flag. -/
private lemma gapSlices {g k : ℕ} (small : g < 2 ^ k) (z : Bool) :
    let v := g ||| (if z then 2 ^ k else 0)
    v % 2 ^ k = g ∧ v / 2 ^ k % 2 = if z then 1 else 0 := by
  have h := Nat.two_pow_add_eq_or_of_lt small 1
  rw [Nat.mul_one, Nat.or_comm] at h
  cases z <;> simp [← h, Nat.mod_eq_of_lt small, Nat.div_eq_of_lt small,
    Nat.add_comm (2 ^ k) g, Nat.add_div_right _ (Nat.two_pow_pos k)]

/-- The gap equations and quotient equation hold also for a zero divisor. -/
private lemma gapEquations (a b : ℕ) :
    let r := a % b
    let z : ℤ := ↑(if decide (b = 0) then (1 : ℕ) else 0)
    (b : ℤ) * ↑(a / b) = ↑a - ↑r ∧
    (1 - z) * (↑b - ↑r - 1) = ↑(b - r - 1) ∧ z * ↑b = 0 := by
  by_cases h : b = 0
  · simp [h]
  have := congrArg (fun n : ℕ => (n : ℤ)) (Nat.div_add_mod a b)
  simp only [Nat.cast_add, Nat.cast_mul] at this
  have := Nat.mod_lt a (Nat.pos_of_ne_zero h)
  simp only [decide_eq_false h, Bool.false_eq_true, ↓reduceIte, Nat.cast_zero, sub_zero,
    one_mul, zero_mul]
  refine ⟨?_, ?_, True.intro⟩
  · omega
  · rw [Int.ofNat_sub (by omega), Int.ofNat_sub (by omega)]
    rfl

/-- Signed remainder packs the quotient above the bits of the residual gap. -/
private lemma remainderChecks (hw : 1 < w) (hw' : w ≤ 64) (a b rd : Rv64i.Word) (x y : BitVec w)
    (ha : a.toNat % 2 ^ w = x.toNat) (hb : b.toNat % 2 ^ w = y.toNat)
    (ho : rd.toNat % 2 ^ w = (x.srem y).toNat) :
    let u := x.toInt.natAbs
    let v := y.toInt.natAbs
    let g := v - u % v - 1
    let k := if g = 0 then 0 else g.log2 + 1
    coreChecks .rem w (encoded a b rd ⟨BitVec.ofNat 64 (g + u / v * 2 ^ k),
      Fin.ofNat 64 k, decide (y.toNat = 0), false, false⟩) := by
  intro u v g k
  have hu := magnitudeBound hw x
  have hv := magnitudeBound hw y
  have packed : splitPacked w (BitVec.ofNat 64 (g + u / v * 2 ^ k)).toNat
      (Fin.ofNat 64 k) = (u / v, g) := packedSplit hw hw' hu hv
  have gapLt : g < 2 ^ (w - 1) := by
    have := Nat.two_pow_pos (w - 1)
    unfold g v
    omega
  have qLt : u / v < 2 ^ w := by
    have := Nat.two_pow_pred_add_two_pow_pred (show 0 < w by omega)
    have := Nat.two_pow_pos (w - 1)
    exact (Nat.div_le_self _ _).trans_lt (by unfold u; omega)
  have zero : (y.toNat = 0) = (v = 0) := by
    unfold v
    have := y.isLt
    rw [BitVec.toInt_eq_toNat_cond]
    apply propext
    split <;> omega
  have gap := gapSlices gapLt (decide (v = 0))
  have tx := taggedSlices hw ha
  have ty := taggedSlices hw hb
  have tr := taggedSlices hw ho
  have rem : (x.srem y).toInt.natAbs = u % v := by
    rw [BitVec.toInt_srem, Int.natAbs_tmod]
  have signs : ((↑(if (x.srem y).msb then (1 : ℕ) else 0) : ℤ) -
      ↑(if x.msb then (1 : ℕ) else 0)) * ↑(x.srem y).toInt.natAbs = 0 := by
    rcases remainderSign x y with h | h <;> rw [h] <;> simp
  simp only [coreChecks, Shape.integerClass, ite_eq_left hw]
  class_simp
  simp only [encoded, packed, Nat.mod_eq_of_lt qLt, tx.1, tx.2, ty.1, ty.2, tr.1, tr.2,
    zero, gap.1, gap.2]
  obtain ⟨main, diff, guard⟩ := gapEquations u v
  rw [← rem] at main
  have sumX := taggedSum x
  have sumY := taggedSum y
  have sumR := taggedSum (x.srem y)
  dsimp only [u, v, g] at *
  constructor
  · rw [sumY, main]
    omega
  refine ⟨?_, ?_, ?_⟩
  · rw [← rem] at diff ⊢
    convert diff using 2 <;> omega
  · rw [sumY, guard]
  · rw [sumR]
    exact signs

/-- The signed divisor key is its magnitude, decreased by one for negative divisors. -/
private def divisorKey (y : BitVec w) : ℕ :=
  if y.msb then 2 ^ w - 1 - y.toNat else y.toNat

/-- Signed comparison accounts for equality to the complemented negative divisor. -/
private lemma signedCertificate (hw' : w ≤ 64) (x y : BitVec w) :
    let r := x.toInt.natAbs % y.toInt.natAbs
    let d := r ^^^ divisorKey y
    let k := (Fin.ofNat 64 d.log2).val
    let target := !decide (y.toNat = 0) && (!y.msb || decide (d ≠ 0))
    if decide (d ≠ 0) then d / 2 ^ k = 1 ∧ (divisorKey y).testBit k = target
    else d = 0 ∧ target = false := by
  intro r d k target
  have hy := y.isLt
  have hr : r ≤ x.toInt.natAbs := Nat.mod_le _ _
  have lim : 2 ^ w ≤ 2 ^ 64 := Nat.pow_le_pow_right (by decide) hw'
  have rLt : r < 2 ^ 64 := by
    have := x.isLt
    rw [BitVec.toInt_eq_toNat_cond] at hr
    split at hr <;> omega
  have keyLt : divisorKey y < 2 ^ 64 := by unfold divisorKey; split <;> omega
  have order : target = decide (r < divisorKey y) := by
    by_cases zero : y.toNat = 0
    · have pos : y.msb = false := by
        rw [BitVec.msb_eq_decide, zero]
        simp
      simp [target, zero, divisorKey, pos]
    have nonzero : y.toInt.natAbs ≠ 0 := by
      rw [BitVec.toInt_eq_toNat_cond]
      split <;> omega
    have less : r < y.toInt.natAbs := Nat.mod_lt _ (Nat.pos_of_ne_zero nonzero)
    unfold target d divisorKey
    cases sign : y.msb
    · rw [BitVec.toInt_eq_msb_cond, ite_eq_right (by simp [sign])] at less
      simp [zero, show r < y.toNat by omega]
    · rw [BitVec.toInt_eq_msb_cond, ite_eq_left sign] at less
      have bound : r ≤ 2 ^ w - 1 - y.toNat := by omega
      simp only [decide_eq_false zero, Bool.not_false, Bool.true_and, Bool.not_true,
        Bool.false_or, ↓reduceIte]
      apply decide_eq_decide.mpr
      rw [ne_eq, Nat.xor_eq_zero_iff]
      omega
  rw [order]
  exact comparisonCertificate rLt keyLt

/-- A signed remainder is subtracted from the dividend through its complemented view. -/
private lemma signedResidual (x y : BitVec w) (r : ℕ) (hr : r = x.toInt.natAbs % y.toInt.natAbs)
    (small : r < 2 ^ w) :
    let s : ℤ := ↑(x.toNat / 2 ^ (w - 1) % 2)
    let c := if x.msb then 2 ^ w - 1 - r else r
    (x.toNat : ℤ) - ↑c - s = x.toInt - x.toInt.tmod y.toInt := by
  have abs : (x.toInt.tmod y.toInt).natAbs = r := by rw [hr, Int.natAbs_tmod]
  dsimp only
  rw [signSlice]
  cases sign : x.msb
  · have := Int.tmod_nonneg y.toInt (BitVec.toInt_nonneg_of_msb_false sign)
    have eq := BitVec.toInt_eq_msb_cond x
    rw [ite_eq_right (by simp [sign])] at eq
    simp only [Bool.false_eq_true, ↓reduceIte]
    omega
  · have := Int.tmod_nonneg y.toInt (neg_nonneg.mpr (BitVec.toInt_neg_of_msb_true sign).le)
    rw [Int.neg_tmod] at this
    have eq := BitVec.toInt_eq_msb_cond x
    rw [ite_eq_left sign] at eq
    simp only [↓reduceIte]
    omega

/-- The quotient contributes a whole modulus exactly at minimum divided by minus one. -/
private lemma signedQuotient (hw : 1 < w) (x y : BitVec w) :
    let q := if y = 0 then BitVec.allOnes w else x.sdiv y
    let z : ℤ := ↑((if decide (y.toNat = 0) then (1 : ℕ) else 0) % 2)
    let flag := decide (x.toNat = 2 ^ (w - 1) ∧ y.toNat = 2 ^ w - 1)
    let v : ℤ := ↑((if flag then (1 : ℕ) else 0) % 2)
    y.toInt * q.toInt = x.toInt - x.toInt.tmod y.toInt + 2 ^ w * v ∧
    z * ↑y.toNat = 0 ∧ z * (↑q.toNat + (-2 ^ w + - -1)) = 0 ∧ v * (y.toInt + 1) = 0 := by
  have pos : 0 < w := by omega
  have half := Nat.two_pow_pred_add_two_pow_pred pos
  have pow := Nat.two_pow_pos (w - 1)
  have one : 1 < 2 ^ w := by omega
  by_cases zero : y = 0
  · subst y
    simp [show 0 ≠ 2 ^ w - 1 by omega, BitVec.toNat_allOnes,
      Int.ofNat_sub one.le]
  have ne : y.toNat ≠ 0 := fun h => zero (BitVec.eq_of_toNat_eq (by simpa using h))
  by_cases overflow : x = BitVec.intMin w ∧ y = -1#w
  · obtain ⟨rfl, rfl⟩ := overflow
    simp only [ite_eq_right zero, BitVec.intMin_sdiv_neg_one]
    simp only [BitVec.neg_one_eq_allOnes,
      BitVec.toInt_allOnes, ite_eq_left pos, BitVec.toInt_intMin_of_pos pos,
      BitVec.toNat_intMin, Nat.mod_eq_of_lt (show 2 ^ (w - 1) < 2 ^ w by omega),
      BitVec.toNat_allOnes, show 2 ^ w - 1 ≠ 0 by omega]
    have double : (2 : ℤ) ^ (w - 1) + 2 ^ (w - 1) = 2 ^ w := by exact_mod_cast half
    simp
    omega
  have flag : ¬(x.toNat = 2 ^ (w - 1) ∧ y.toNat = 2 ^ w - 1) := by
    rintro ⟨hx, hy⟩
    apply overflow
    rw [BitVec.neg_one_eq_allOnes]
    exact ⟨BitVec.eq_of_toNat_eq (by rw [hx, BitVec.toNat_intMin, Nat.mod_eq_of_lt (by omega)]),
      BitVec.eq_of_toNat_eq (by rw [hy, BitVec.toNat_allOnes])⟩
  have normal := BitVec.toInt_sdiv_of_ne_or_ne x y (Decidable.not_and_iff_not_or_not.mp overflow)
  simp only [ite_eq_right zero, normal, decide_eq_false flag, decide_eq_false ne, Bool.false_eq_true,
    ↓reduceIte, Nat.zero_mod, Nat.cast_zero, mul_zero, add_zero, zero_mul, and_true]
  exact eq_sub_of_add_eq (Int.mul_tdiv_add_tmod _ _)

/-- The signed quotient and its encoded comparison meet all four equations and the order check. -/
private lemma divisionChecks (hw : 1 < w) (hw' : w ≤ 64) (a b rd : Rv64i.Word) (x y : BitVec w)
    (ha : a.toNat % 2 ^ w = x.toNat) (hb : b.toNat % 2 ^ w = y.toNat)
    (ho : rd.toNat % 2 ^ w = (if y = 0 then BitVec.allOnes w else x.sdiv y).toNat) :
    let r := x.toInt.natAbs % y.toInt.natAbs
    coreChecks .div w (encoded a b rd (comparisonFields r r (divisorKey y) (decide (y.toNat = 0))
      (decide (x.toNat = 2 ^ (w - 1) ∧ y.toNat = 2 ^ w - 1)))) := by
  intro r
  have rLt : r < 2 ^ w := by
    have := magnitudeBound hw x
    have := Nat.two_pow_pred_add_two_pow_pred (show 0 < w by omega)
    have := Nat.two_pow_pos (w - 1)
    exact (Nat.mod_le _ _).trans_lt (by omega)
  have key : (if signOf w b.toNat then b.toNat ^^^ (2 ^ 64 - 1) else b.toNat) % 2 ^ w =
      divisorKey y := by
    rw [signLow hw hb, divisorKey]
    split <;> simp only [complementLow hw' b, hb]
  have low := adviceLow hw' rLt
  have comp : (if signOf w a.toNat then (BitVec.ofNat 64 r).toNat ^^^ (2 ^ 64 - 1)
      else (BitVec.ofNat 64 r).toNat) % 2 ^ w = if x.msb then 2 ^ w - 1 - r else r := by
    rw [signLow hw ha]
    split <;> simp only [complementLow hw', low]
  obtain ⟨main, zero, allOnes, overflow⟩ := signedQuotient hw x y
  have residual := signedResidual x y r rfl rLt
  class_simp
  simp only [encoded, comparisonFields, low, ha, hb, ho, signedSlice]
  erw [key, comp]
  refine ⟨⟨?_, zero, allOnes, ?_⟩, ?_⟩
  · rw [main, ← residual]
    ring!
  · rw [← add_assoc, signedSlice]
    exact overflow
  · rw [signLow hw hb]
    exact signedCertificate hw' x y

/-- The low half of a product together with the high half reconstructs the product. -/
private lemma lowProduct (hw' : w ≤ 64) (a b rd : Rv64i.Word) (x y : BitVec w)
    (ha : a.toNat % 2 ^ w = x.toNat) (hb : b.toNat % 2 ^ w = y.toNat)
    (ho : rd.toNat % 2 ^ w = (x * y).toNat) :
    coreChecks .mul w (encoded a b rd
      ⟨BitVec.ofNat 64 (x.toNat * y.toNat / 2 ^ w), 0, false, false, false⟩) := by
  have high : x.toNat * y.toNat / 2 ^ w < 2 ^ w :=
    (Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _)).mpr (Nat.mul_lt_mul_of_lt_of_lt x.isLt y.isLt)
  class_simp
  simp only [encoded, ha, hb, ho, BitVec.toNat_mul, adviceLow hw' high]
  exact_mod_cast (Nat.mod_add_div (x.toNat * y.toNat) (2 ^ w)).symm

/-- Changing either factor by a multiple of the modulus leaves the low product unchanged. -/
private lemma productLowMod (a b m : ℕ) (i j : ℤ) :
    ((a : ℤ) + -(↑m * i)) * ((b : ℤ) + -(↑m * j)) =
      (↑(a * b % m) : ℤ) +
        ↑m * (((a : ℤ) * b) / m - a * j - b * i + m * i * j) := by
  rw [Int.natCast_emod, Nat.cast_mul, Int.emod_def]
  ring

/-- A 128-bit signed product splits at bit 64 with a nonnegative low half. -/
private lemma highSigned (p : ℤ) (lower : -(2 ^ 127) ≤ p) (upper : p < 2 ^ 127) :
    p = p % 2 ^ 64 + 2 ^ 64 * (high (BitVec.ofInt 128 p)).toInt := by
  rw [high, BitVec.toInt_eq_toNat_cond, BitVec.extractLsb', BitVec.toNat_ofNat, BitVec.toNat_ofInt,
    Nat.shiftRight_eq_div_pow]
  split <;> omega

/-- Sign-extending a 32-bit word satisfies the shift test at bit 31. -/
private lemma extended32 (x : BitVec 32) : SignExtended 31 (x.signExtend 64) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  by_cases low : i < 32
  · simp [BitVec.getElem_sshiftRight, BitVec.getElem_shiftLeft, BitVec.getElem_signExtend, low, hi,
      show 32 + i < 64 by omega]
  · simp [BitVec.getElem_sshiftRight, BitVec.getElem_shiftLeft, BitVec.getElem_signExtend,
      BitVec.msb_eq_getLsbD_last, low, hi, show ¬32 + i < 64 by omega]

/-- A signed 64-bit factor times either interpretation of a word fits in 128 signed bits. -/
private lemma highSignedProduct (a : Rv64i.Word) (b : ℤ) (bound : |b| < 2 ^ 64) :
    a.toInt * b = a.toInt * b % 2 ^ 64 +
      2 ^ 64 * (high (BitVec.ofInt 128 (a.toInt * b))).toInt := by
  have left : |a.toInt| ≤ 2 ^ 63 := abs_le.mpr ⟨BitVec.le_toInt a, BitVec.toInt_lt.le⟩
  have fits : |a.toInt * b| < 2 ^ 127 := by
    rw [abs_mul, show (127 : ℕ) = 63 + 64 from rfl, pow_add]
    exact lt_of_le_of_lt (mul_le_mul_of_nonneg_right left (abs_nonneg _))
      (mul_lt_mul_of_pos_left bound (by decide))
  exact highSigned _ (abs_lt.mp fits).1.le (abs_lt.mp fits).2

/-- A signed high word and the low unsigned word reconstruct the product. -/
private lemma signedProductParts (a b : Rv64i.Word) (v j : ℤ)
    (repr : (b.toNat : ℤ) + -(2 ^ 64 * j) = v) (bound : |v| < 2 ^ 64) :
    a.toInt * v = ↑(a.toNat * b.toNat % 2 ^ 64 : ℕ) +
      2 ^ 64 * (high (BitVec.ofInt 128 (a.toInt * v))).toInt := by
  have low := productLowMod a.toNat b.toNat (2 ^ 64)
    (↑(a.toNat / 2 ^ 63 % 2 : ℕ)) j
  have modEq := congrArg (fun z : ℤ => z % ↑(2 ^ 64 : ℕ)) low
  rw [Int.add_mul_emod_self_left, ← Int.natCast_emod, Nat.mod_mod] at modEq
  simp only [Nat.cast_pow, Nat.cast_ofNat, repr] at modEq
  rw [show (63 : ℕ) = 64 - 1 from rfl, signedSlice] at modEq
  exact (highSignedProduct a v bound).trans (congrArg (· + _) modEq)

/-- The high-product classes use a signed output when the first operand is signed. -/
private lemma highProduct (op : MulDivOp) (hop : op = .mulh ∨ op = .mulhsu ∨ op = .mulhu)
    (a b : Rv64i.Word) :
    coreChecks (MOpcode.shape (.inl op)) 64 (encoded a b (op.eval a b)
      ⟨BitVec.ofNat 64 (a.toNat * b.toNat % 2 ^ 64), 0, false, false, false⟩) := by
  have bound := b.isLt
  rcases hop with rfl | rfl | rfl <;> simp only [MOpcode.shape] <;> class_simp <;>
    simp only [encoded, BitVec.toNat_mod_cancel, BitVec.toNat_ofNat, Nat.mod_mod, signedSlice]
  · have small : |b.toInt| < 2 ^ 64 := by
      have := BitVec.le_toInt b
      have : b.toInt < 2 ^ 63 := BitVec.toInt_lt
      rw [abs_lt]
      omega
    have parts := signedProductParts a b b.toInt _ (signedSlice b) small
    rw [BitVec.ofInt_mul, ← signedSlice (high _)] at parts
    rw [MulDivOp.eval, parts]
    ring!
  · have small : |(b.toNat : ℤ)| < 2 ^ 64 := by rw [abs_lt]; omega
    have parts := signedProductParts a b b.toNat 0 (by simp) small
    rw [BitVec.ofInt_mul, BitVec.ofInt_natCast, BitVec.ofNat_toNat, ← signedSlice (high _)] at parts
    rw [MulDivOp.eval, parts]
    ring!
  · have fits : a.toNat * b.toNat < 2 ^ 128 := by
      rw [show (128 : ℕ) = 64 + 64 from rfl, pow_add]
      exact Nat.mul_lt_mul_of_lt_of_lt a.isLt b.isLt
    rw [MulDivOp.eval, high, BitVec.extractLsb', BitVec.toNat_ofNat, BitVec.toNat_mul,
      BitVec.toNat_setWidth, BitVec.toNat_setWidth, Nat.shiftRight_eq_div_pow]
    have := a.isLt
    have h := congrArg (fun n : ℕ => (n : ℤ)) (Nat.mod_add_div (a.toNat * b.toNat) (2 ^ 64))
    simp only [Nat.cast_mul] at h
    rw [Nat.mod_eq_of_lt (show a.toNat < 2 ^ 128 by omega),
      Nat.mod_eq_of_lt (show b.toNat < 2 ^ 128 by omega), Nat.mod_eq_of_lt fits]
    omega

/-- A W result keeps its original low bits under the machine sign extension. -/
private lemma lowExtended (x : BitVec 32) :
    (x.signExtend 64).toNat % 2 ^ 32 = x.toNat := by
  rw [BitVec.toNat_signExtend, BitVec.toNat_setWidth]
  have := x.isLt
  split <;> omega

/-- The signed division comparison uses the low operand's sign. -/
private lemma keyOfLow (y : BitVec w) :
    (if signOf w y.toNat then 2 ^ w - 1 - y.toNat else y.toNat) = divisorKey y := by
  rw [signOf, BitVec.testBit_toNat, ← BitVec.msb_eq_getLsbD_last, divisorKey]

/-- The eight full-width opcodes use the original words without truncation. -/
private lemma fullChecks (op : MulDivOp) (a b : Rv64i.Word) :
    coreChecks (MOpcode.shape (.inl op)) 64
      (encoded a b (op.eval a b) (encodeIntegerFields (.inl op) a b)) := by
  have ha := BitVec.toNat_mod_cancel a
  have hb := BitVec.toNat_mod_cancel b
  have unsigned := unsignedChecks le_rfl a b (op.eval a b) a b ha hb
  cases op <;> simp only [encodeIntegerFields, MOpcode.width, MOpcode.shape, truncate,
    ha, hb, magnitude, keyOfLow, reduceCtorEq, ↓reduceIte, quotientValue]
  case mul => exact lowProduct le_rfl a b _ a b ha hb (BitVec.toNat_mod_cancel _)
  case mulh => exact highProduct _ (.inl rfl) a b
  case mulhsu => exact highProduct _ (.inr (.inl rfl)) a b
  case mulhu => exact highProduct _ (.inr (.inr rfl)) a b
  case divu => exact unsigned.1 (BitVec.toNat_mod_cancel _)
  case remu => exact unsigned.2 (BitVec.toNat_mod_cancel _)
  case div => exact divisionChecks (by decide) le_rfl a b _ a b ha hb (BitVec.toNat_mod_cancel _)
  case rem => exact remainderChecks (by decide) le_rfl a b _ a b ha hb (BitVec.toNat_mod_cancel _)

/-- W arithmetic uses the truncated operands and reads the low half of the extended result. -/
private lemma wordChecks (op : MulDivWOp) (a b : Rv64i.Word) :
    coreChecks (MOpcode.shape (.inr op)) 32
      (encoded a b (op.eval a b) (encodeIntegerFields (.inr op) a b)) := by
  let x := a.setWidth 32
  let y := b.setWidth 32
  have ha : a.toNat % 2 ^ 32 = x.toNat := (BitVec.toNat_setWidth 32 a).symm
  have hb : b.toNat % 2 ^ 32 = y.toNat := (BitVec.toNat_setWidth 32 b).symm
  have unsigned := unsignedChecks (by decide : 32 ≤ 64) a b (op.eval a b) x y ha hb
  cases op <;> simp only [encodeIntegerFields, MOpcode.width, MOpcode.shape, truncate,
    ha, hb, magnitude, keyOfLow, reduceCtorEq, ↓reduceIte, quotientValue]
  case mulw => exact lowProduct (by decide) a b _ x y ha hb (lowExtended _)
  case divuw => exact unsigned.1 (lowExtended _)
  case remuw => exact unsigned.2 (lowExtended _)
  case divw => exact divisionChecks (by decide) (by decide) a b _ x y ha hb (lowExtended _)
  case remw => exact remainderChecks (by decide) (by decide) a b _ x y ha hb (lowExtended _)

/-- The arithmetic and comparison checks use the chosen fields, while the sign check
depends only on the ISA result. -/
theorem encodedChecks (cycle : ℕ) (op : MOpcode) (a b : Rv64i.Word) :
    recordChecks ⟨cycle, op, a, b, op.eval a b, encodeIntegerFields op a b⟩ := by
  change MRecordChecks op (encoded a b (op.eval a b) (encodeIntegerFields op a b))
  have core : coreChecks op.shape op.width
      (encoded a b (op.eval a b) (encodeIntegerFields op a b)) := by
    cases op with
    | inl op => exact fullChecks op a b
    | inr op => exact wordChecks op a b
  refine ⟨core.1, core.2, ?_⟩
  rcases op with op | op
  · cases op <;> simp [MOpcode.integerClass, MOpcode.width, MOpcode.shape, Shape.integerClass]
  · cases op <;> simp only [MOpcode.integerClass, MOpcode.width, MOpcode.shape,
      Shape.integerClass, show 32 < 64 by decide, ↓reduceIte, Option.mem_def,
      Option.some.injEq, forall_eq', MOpcode.eval, Sum.elim_inr, MulDivWOp.eval, encoded] <;>
      exact extended32 _

end BinaryJoltQed.Piop.Integer
