import LeanRV64D.Prelude

/-!
# The lane comparison gate

The broadcast inequality bit gates `KeyDiffBelow XOR e_Pos = KeyDiff`. A position below 64 makes
that equation identify the top differing bit, or force equal keys when the bit is zero. The final
Boolean product gives the unsigned order of the keys. The gate is sound (`rows_sound`) and complete
(`rows_complete`, with the highest differing bit `honestPos` as position). Signed keys flip bit 63
of each operand (`signedKey`). The last theorems state Sail's `<_s`, `<_u`, `>=_s` and `>=_u` as
`BitVec` comparisons (`zopz0zI_u_eq_ult`, `zopz0zI_s_eq_ult_signedKey`, `zopz0zKzJ_s_eq`,
`zopz0zKzJ_u_eq`).
-/

namespace BinaryJoltQed.Compare

open LeanRV64D.Functions
open LeanRV64D (zero_extend)

/-- Bit `p` of a word. -/
def bitAt (x p : BitVec 64) : Bool := x.getLsbD p.toNat

/-- The signed comparison key flips bit 63. -/
def signedKey (x : BitVec 64) : BitVec 64 := x ^^^ (1#64 <<< 63)

/-- The lane gate at every bit, with the position bound supplied by the mirror test. -/
structure Rows (L R p : BitVec 64) (keysDiffer lessThan : Bool) : Prop where
  pos : p.toNat < 64
  gate : ∀ j, j < 64 →
    (keysDiffer && (((L.getLsbD j ^^ R.getLsbD j) && decide (j < p.toNat)) ^^
      decide (j = p.toNat))) = (L.getLsbD j ^^ R.getLsbD j)
  lessThan_row : (keysDiffer && bitAt R p) = lessThan

private theorem lt_of_testBit {x y : Nat} (p : Nat)
    (hx : x.testBit p = false) (hy : y.testBit p = true)
    (ha : ∀ j, p < j → x.testBit j = y.testBit j) : x < y := by
  induction p generalizing x y with
  | zero =>
    have he : x / 2 = y / 2 := by
      apply Nat.eq_of_testBit_eq
      intro j
      simpa [Nat.testBit_div_two] using ha (j + 1) (by omega)
    simp [Nat.testBit_zero] at hx hy
    omega
  | succ p ih =>
    have h := ih (x := x / 2) (y := y / 2)
      (by simpa [Nat.testBit_div_two] using hx)
      (by simpa [Nat.testBit_div_two] using hy)
      (by intro j hj; simpa [Nat.testBit_div_two] using ha (j + 1) (by omega))
    omega

private theorem ult_of_diff {x y : BitVec 64} {p : Nat}
    (hd : (x.getLsbD p ^^ y.getLsbD p) = true)
    (ha : ∀ j, p < j → x.getLsbD j = y.getLsbD j) : x.ult y = y.getLsbD p := by
  cases hx : x.getLsbD p <;> cases hy : y.getLsbD p <;> simp_all
  · have h := lt_of_testBit p hx hy ha
    simpa [BitVec.ult] using h
  · have h := lt_of_testBit p hy hx (fun j hj => (ha j hj).symm)
    simp only [BitVec.ult, decide_eq_false_iff_not]
    omega

private theorem leading_diff {x : BitVec 64} (hx : x ≠ 0#64) :
    x.getLsbD (63 - x.clz.toNat) = true ∧
      ∀ j, 63 - x.clz.toNat < j → x.getLsbD j = false := by
  refine ⟨BitVec.getLsbD_true_clz_of_ne_zero (by decide) hx, ?_⟩
  have hc := (BitVec.clz_lt_iff_ne_zero (x := x)).mpr hx
  change x.clz.toNat < 64 at hc
  intro j hj
  have hn : 64 - x.clz.toNat ≤ j := by omega
  exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le BitVec.toNat_lt_two_pow_sub_clz
    (Nat.pow_le_pow_right (by decide) hn))

/-- A zero inequality bit forces equal keys. -/
theorem equal_of_not_keysDiffer {L R p : BitVec 64} {lt : Bool}
    (h : Rows L R p false lt) : L = R := by
  apply BitVec.eq_of_getLsbD_eq
  intro j hj
  have hb := h.gate j hj
  simpa using hb.symm

/-- A set inequality bit identifies a differing bit and agreement above it. -/
theorem top_of_keysDiffer {L R p : BitVec 64} {lt : Bool}
    (h : Rows L R p true lt) :
    (L.getLsbD p.toNat ^^ R.getLsbD p.toNat) = true ∧
      ∀ j, p.toNat < j → L.getLsbD j = R.getLsbD j := by
  constructor
  · simpa using (h.gate p.toNat h.pos).symm
  · intro j hj
    by_cases hj64 : j < 64
    · have hb := h.gate j hj64
      simpa [show ¬j < p.toNat by omega, show j ≠ p.toNat by omega] using hb.symm
    · simp [show 64 ≤ j by omega]

/-- The gate's inequality bit is exactly inequality of the keys. -/
theorem keysDiffer_eq {L R p : BitVec 64} {kd lt : Bool} (h : Rows L R p kd lt) :
    kd = (L != R) := by
  cases kd
  · have he := equal_of_not_keysDiffer h
    simp [he]
  · have hd := (top_of_keysDiffer h).1
    have he : L ≠ R := by intro he; subst R; simp at hd
    simp [he]

/-- The compare gate gives the unsigned comparison of the keys. -/
theorem rows_sound {L R p : BitVec 64} {kd lt : Bool} (h : Rows L R p kd lt) :
    lt = L.ult R := by
  cases kd
  · have he := equal_of_not_keysDiffer h
    have hl := h.lessThan_row
    simpa [he, BitVec.ult] using hl.symm
  · obtain ⟨hd, ha⟩ := top_of_keysDiffer h
    have hu := ult_of_diff hd ha
    simpa [bitAt, hu] using h.lessThan_row.symm

/-- The most significant differing bit, or zero for equal keys. -/
def honestPos (L R : BitVec 64) : BitVec 64 :=
  if L = R then 0#64 else 63#64 - (L ^^^ R).clz

/-- The honest position fits the two position digits. -/
theorem honestPos_lt (L R : BitVec 64) : honestPos L R < 64#64 := by
  by_cases he : L = R
  · simp [honestPos, he]
  · have hx : L ^^^ R ≠ 0#64 := by simpa [BitVec.xor_eq_zero_iff] using he
    have hc := (BitVec.clz_lt_iff_ne_zero (x := L ^^^ R)).mpr hx
    change (L ^^^ R).clz.toNat < 64 at hc
    change (honestPos L R).toNat < 64
    simp only [honestPos, he, ↓reduceIte]
    rw [BitVec.toNat_sub_of_le (by change (L ^^^ R).clz.toNat ≤ 63; omega)]
    change 63 - (L ^^^ R).clz.toNat < 64
    omega

/-- The honest keys, position and result satisfy the compare gate. -/
theorem rows_complete (L R : BitVec 64) :
    Rows L R (honestPos L R) (L != R) (L.ult R) := by
  have hp : (honestPos L R).toNat < 64 := honestPos_lt L R
  by_cases he : L = R
  · subst R
    refine ⟨hp, ?_, ?_⟩
    · intro j hj; simp
    · simp [BitVec.ult]
  · have hx : L ^^^ R ≠ 0#64 := by simpa [BitVec.xor_eq_zero_iff] using he
    have hc := (BitVec.clz_lt_iff_ne_zero (x := L ^^^ R)).mpr hx
    change (L ^^^ R).clz.toNat < 64 at hc
    have hpv : (honestPos L R).toNat = 63 - (L ^^^ R).clz.toNat := by
      simp only [honestPos, he, ↓reduceIte]
      rw [BitVec.toNat_sub_of_le (by change (L ^^^ R).clz.toNat ≤ 63; omega)]
      rfl
    obtain ⟨hd, ha⟩ := leading_diff hx
    have hd' : (L.getLsbD (honestPos L R).toNat ^^ R.getLsbD (honestPos L R).toNat) = true := by
      simpa [hpv] using hd
    have ha' : ∀ j, (honestPos L R).toNat < j → L.getLsbD j = R.getLsbD j := by
      intro j hj
      have hh := ha j (by simpa [hpv] using hj)
      simpa using hh
    refine ⟨hp, ?_, ?_⟩
    · intro j hj
      by_cases hlow : j < (honestPos L R).toNat
      · simp [he, hlow, show j ≠ (honestPos L R).toNat by omega]
      · by_cases heq : j = (honestPos L R).toNat
        · subst j; simp [he, hd']
        · simp [hlow, heq, ha' j (by omega)]
    · have heq : (L == R) = false := beq_eq_false_iff_ne.mpr he
      simpa only [bne, heq, Bool.not_false, Bool.true_and, bitAt] using
        (ult_of_diff hd' ha').symm

/-- Below-position and hot-position masks turn the word equation into the bit gates. -/
theorem rows_iff_words (L R p : BitVec 64) (kd lt : Bool) (hp : p.toNat < 64) :
    Rows L R p kd lt ↔
      (if kd then BitVec.allOnes 64 else 0#64) &&&
        (((L ^^^ R) &&& (BitVec.allOnes 64 >>> (64 - p.toNat))) ^^^ (1#64 <<< p.toNat)) =
          L ^^^ R ∧ (kd && bitAt R p) = lt := by
  have mask (j : Nat) :
      (BitVec.allOnes 64 >>> (64 - p.toNat)).getLsbD j = decide (j < p.toNat) := by
    simp only [BitVec.getLsbD_ushiftRight, BitVec.getLsbD_allOnes]
    apply Bool.eq_iff_iff.mpr
    simp only [decide_eq_true_eq]
    omega
  have hot (j : Nat) (hj : j < 64) :
      (1#64 <<< p.toNat).getLsbD j = decide (j = p.toNat) := by
    rw [BitVec.getLsbD_shiftLeft, BitVec.getLsbD_one]
    by_cases hl : j < p.toNat <;> by_cases he : j = p.toNat <;> simp [hj, hl, he] <;> omega
  have broadcast (j : Nat) (hj : j < 64) :
      (if kd then BitVec.allOnes 64 else 0#64).getLsbD j = kd := by
    cases kd with
    | false => simp only [Bool.false_eq_true, ↓reduceIte, BitVec.getLsbD_zero]
    | true =>
      change (BitVec.allOnes 64).getLsbD j = true
      rw [BitVec.getLsbD_allOnes]
      exact decide_eq_true hj
  constructor
  · intro h
    refine ⟨?_, h.lessThan_row⟩
    apply BitVec.eq_of_getLsbD_eq
    intro j hj
    simpa only [BitVec.getLsbD_and, BitVec.getLsbD_xor, mask, hot j hj, broadcast j hj]
      using h.gate j hj
  · rintro ⟨hg, hl⟩
    refine ⟨hp, ?_, hl⟩
    intro j hj
    have hb := congrArg (fun x : BitVec 64 => x.getLsbD j) hg
    simpa only [BitVec.getLsbD_and, BitVec.getLsbD_xor, mask, hot j hj, broadcast j hj] using hb

/-- Sail's unsigned `<_u` is `BitVec.ult`. -/
theorem zopz0zI_u_eq_ult (x y : BitVec 64) : zopz0zI_u x y = x.ult y := by
  simp [zopz0zI_u, Sail.BitVec.toNatInt, BitVec.ult]

/-- Sail's signed `<_s` is the unsigned comparison of the signed keys. -/
theorem zopz0zI_s_eq_ult_signedKey (x y : BitVec 64) :
    zopz0zI_s x y = (signedKey x).ult (signedKey y) := by
  have : zopz0zI_s x y = x.slt y := by
    simp [zopz0zI_s, BitVec.slt]
  rw [this]
  have hk (z : BitVec 64) : signedKey z = BitVec.cons (!z.msb) (z.setWidth 63) := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    by_cases hz : i = 63
    · subst i
      simp only [signedKey, BitVec.getLsbD_xor, BitVec.getLsbD_shiftLeft,
        BitVec.getLsbD_cons, BitVec.getLsbD_setWidth]
      have hm : z.getLsbD 63 = z.msb := (BitVec.msb_eq_getLsbD_last z).symm
      simp
      simpa using hm
    · have hi63 : i < 63 := by omega
      simp only [signedKey, BitVec.getLsbD_xor, BitVec.getLsbD_shiftLeft,
        BitVec.getLsbD_cons, BitVec.getLsbD_setWidth]
      simp [hi, hi63, hz]
  have hn (z : BitVec 64) : z.toNat = z.msb.toNat * 9223372036854775808 + (z.setWidth 63).toNat := by
    calc
      z.toNat = (BitVec.cons z.msb (z.setWidth 63)).toNat :=
        congrArg BitVec.toNat (BitVec.cons_msb_setWidth z).symm
      _ = _ := by simp only [BitVec.toNat_cons', Nat.shiftLeft_eq]
  simp only [BitVec.slt, BitVec.ult, BitVec.toInt_eq_msb_cond, hk, BitVec.toNat_cons', Nat.shiftLeft_eq]
  have hx := hn x
  have hy := hn y
  have hxb := (x.setWidth 63).isLt
  have hyb := (y.setWidth 63).isLt
  cases hxm : x.msb <;> cases hym : y.msb <;> simp [hxm, hym] at hx hy ⊢ <;> omega

/-- Sail's `>=_s` and `>=_u` are the negations of `<_s` and `<_u`. -/
theorem zopz0zKzJ_s_eq (x y : BitVec 64) : zopz0zKzJ_s x y = !zopz0zI_s x y := by
  unfold zopz0zKzJ_s zopz0zI_s
  by_cases h : x.toInt < y.toInt
  · simp [h, Int.not_le.mpr h]
  · simp [h, Int.not_lt.mp h]

theorem zopz0zKzJ_u_eq (x y : BitVec 64) : zopz0zKzJ_u x y = !zopz0zI_u x y := by
  unfold zopz0zKzJ_u zopz0zI_u
  by_cases h : Sail.BitVec.toNatInt x < Sail.BitVec.toNatInt y
  · simp [h, Int.not_le.mpr h]
  · simp [h, Int.not_lt.mp h]

/-- Equality-branch keys make the inequality bit the source inequality. -/
theorem equality_keysDiffer {rs1 rs2 p : BitVec 64} {kd lt : Bool}
    (h : Rows (rs1 ^^^ rs2) 0#64 p kd lt) : kd = (rs1 != rs2) := by
  rw [keysDiffer_eq h]
  by_cases he : rs1 = rs2
  · simp [he]
  · have hx : rs1 ^^^ rs2 ≠ 0#64 := by simpa [BitVec.xor_eq_zero_iff] using he
    simp [bne, beq_eq_false_iff_ne.mpr hx, beq_eq_false_iff_ne.mpr he]

end BinaryJoltQed.Compare
