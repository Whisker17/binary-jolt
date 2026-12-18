import BinaryJoltQed.Piop.Integer.Records.Statements

/-!
# Residual bounds for arbitrary view values

For an opcode of width $w$ bits, the absolute residual of each class equation is less than
$2^{2w}$ for arbitrary view values.
-/

namespace BinaryJoltQed.Piop.Integer.Records.LayoutProof

/-- An unsigned product leaves at least a word of room for a negative output. -/
private theorem unsigned_residual_lt (m : ℤ) {a b c bound : ℤ}
    (size : m * (m - 1) + m = bound)
    (ha : 0 ≤ a ∧ a < m) (hb : 0 ≤ b ∧ b < m) (hc : -m < c ∧ c < bound) :
    |a * b - c| < bound := by
  have lower := mul_nonneg ha.1 hb.1
  have upper := mul_le_mul ha.2.le (show b ≤ m - 1 by omega) hb.1 (show 0 ≤ m by omega)
  rw [abs_lt]
  omega

/-- A signed factor leaves half the residual range for the output. -/
private theorem signed_residual_lt (m h : ℤ) {a b c bound : ℤ}
    (size : h * m + h * m = bound) (hh : 0 < h)
    (ha : |a| ≤ h) (hb : |b| < m) (hc : |c| ≤ h * m) :
    |a * b - c| < bound := by
  have product : |a * b| < h * m := by
    rw [abs_mul]
    exact lt_of_le_of_lt (mul_le_mul_of_nonneg_right ha (abs_nonneg b))
      (mul_lt_mul_of_pos_left hb hh)
  rw [abs_lt] at product ⊢
  rw [abs_le] at hc
  omega

-- Expanding the forms and checking the linear bounds covers all thirteen opcode classes.
set_option maxHeartbeats 3000000 in
/-- Each class equation stays within two words on arbitrary view values. -/
theorem class_residual_lt (op : MOpcode) (values : ℕ → ℕ) (eqn : RankOneEquation)
    (heqn : eqn ∈ op.integerClass.equations) :
    |eqn.left.eval values * eqn.right.eval values - eqn.output.eval values| < 2 ^ defectBits op := by
  have addTerms (a b : LinearForm) : (a + b).terms = a.terms ++ b.terms := rfl
  have subTerms (a b : LinearForm) : (a - b).terms = a.terms ++
      b.terms.map (fun t => { t with scale := -t.scale }) := rfl
  have zeroTerms : (0 : LinearForm).terms = [] := rfl
  let m : ℤ := 2 ^ op.width
  let h : ℤ := 2 ^ (op.width - 1)
  have sizeU : m * (m - 1) + m = 2 ^ defectBits op := by
    unfold defectBits
    rw [two_mul, pow_add]
    dsimp [m]
    ring
  have sizeS : h * m + h * m = 2 ^ defectBits op := by
    have hw : 0 < op.width := by rcases op with op | op <;> simp [MOpcode.width]
    have hm : h + h = m := by
      change (2 : ℤ) ^ (op.width - 1) + 2 ^ (op.width - 1) = 2 ^ op.width
      rw [← mul_two, ← pow_succ, Nat.sub_add_cancel hw]
    rw [← add_mul, hm, defectBits, two_mul, pow_add]
  have bounds (a b c : ℤ)
      (hcases : (0 ≤ a ∧ a < m ∧ 0 ≤ b ∧ b < m ∧ -m < c ∧ c < 2 ^ defectBits op) ∨
        (|a| ≤ h ∧ |b| < m ∧ |c| ≤ h * m)) : |a * b - c| < 2 ^ defectBits op := by
    rcases hcases with ⟨a₀, a₁, b₀, b₁, hc⟩ | ⟨ha, hb, hc⟩
    · exact unsigned_residual_lt m sizeU ⟨a₀, a₁⟩ ⟨b₀, b₁⟩ hc
    · exact signed_residual_lt m h sizeS
        (by dsimp [h]; positivity) ha hb hc
  have sign (i : ℕ) : values i % 2 ^ op.width / 2 ^ (op.width - 1) =
      values i / 2 ^ (op.width - 1) % 2 := by
    have hw : 0 < op.width := by rcases op with op | op <;> simp [MOpcode.width]
    have pow : 2 ^ op.width = 2 ^ (op.width - 1) * 2 := by
      rw [← pow_succ, Nat.sub_add_cancel hw]
    rw [pow, Nat.mod_mul_right_div_self]
  have s₀ := sign 0
  have s₁ := sign 1
  have s₂ := sign 2
  rcases op with op | op <;>
    norm_num [MOpcode.width] at s₀ s₁ s₂ <;>
    cases op <;>
    simp only [MOpcode.integerClass, MOpcode.shape, MOpcode.width, Shape.integerClass,
      List.mem_cons, List.not_mem_nil, or_false] at heqn
  all_goals
    first
    | subst eqn
    | obtain rfl | rfl | rfl | rfl := heqn
  all_goals
    apply bounds
    simp only [m, h, defectBits, MOpcode.width, LinearForm.eval, FormTerm.coefficient,
      addTerms, subTerms, zeroTerms, LinearForm.slice, LinearForm.shl, LinearForm.constant,
      List.map_cons, List.map_nil, List.cons_append, List.nil_append, List.sum_cons, List.sum_nil,
      Nat.reduceSub, Nat.reduceAdd, Nat.reduceMul, Nat.reducePow, Nat.reduceLT, ↓reduceIte,
      Nat.div_one, Int.reducePow, Int.reduceMul, one_mul, mul_one, add_zero, abs_le, abs_lt]
    first | (left; omega) | (right; omega)

end BinaryJoltQed.Piop.Integer.Records.LayoutProof
