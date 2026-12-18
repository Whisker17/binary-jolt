import BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse.Cube

/-!
# Specializing the comparison polynomial on Boolean vertices

On Boolean vertices the comparison sum separates into two residuals per record. Independent
coefficients test the comparison and its target separately.
-/

namespace BinaryJoltQed.Piop.Integer.Records.SparseProof

/-- Less-than and equality for a pair of prefixes. -/
private def indicators (a b : ℕ) : SparseField × SparseField :=
  (if a < b then 1 else 0, if a = b then 1 else 0)

/-- Extending equal prefixes compares the next two bits, while unequal prefixes decide the result. -/
private theorem next_digit (a b : ℕ) :
    let acc := indicators (a / 2) (b / 2)
    let x := boolField (decide (a % 2 = 1))
    let y := boolField (decide (b % 2 = 1))
    (acc.1 + acc.2 * (1 + x) * y, acc.2 * (1 + x + y)) = indicators a b := by
  rcases lt_trichotomy (a / 2) (b / 2) with lt | eq | gt
  · simp [indicators, lt, lt.ne, show a < b by omega, show a ≠ b by omega]
  · by_cases x : a % 2 = 1 <;> by_cases y : b % 2 = 1 <;>
      simp [indicators, eq, boolField, x, y, CharTwo.add_self_eq_zero] <;>
      omega
  · simp [indicators, not_lt.mpr gt.le, gt.ne', show ¬a < b by omega, show a ≠ b by omega]

/-- The six high-to-low updates compare the vertex indices. -/
private theorem compare_vertices {b k : ℕ} (hb : b < 64) (hk : k < 64) :
    comparisonIndicators (vertex 6 b) (vertex 6 k) = indicators b k := by
  let acc := fun j : ℕ => indicators (b / 2 ^ j) (k / 2 ^ j)
  let step := fun (a : SparseField × SparseField) (j : Fin 6) =>
    (a.1 + a.2 * (1 + vertex 6 b j) * vertex 6 k j,
     a.2 * (1 + vertex 6 b j + vertex 6 k j))
  have update (j : Fin 6) : step (acc (j.val + 1)) j = acc j.val := by
    simpa only [step, acc, vertex, pow_succ, Nat.div_div_eq_div_mul,
      Nat.testBit_eq_decide_div_mod_eq] using next_digit (b / 2 ^ j.val) (k / 2 ^ j.val)
  have init : ((0, 1) : SparseField × SparseField) = acc 6 := by
    simp [acc, indicators, Nat.div_eq_of_lt hb, Nat.div_eq_of_lt hk]
  change step (step (step (step (step (step (0, 1) 5) 4) 3) 2) 1) 0 = _
  erw [init, update 5, update 4, update 3, update 2, update 1, update 0]
  simp [acc]

/-- The body tests the leading nonzero bit of the XOR when the keys differ. -/
private def body (d p : ℕ) (flag : Bool) (b : ℕ) : SparseField :=
  let diff := boolField (d.testBit b)
  boolField flag * ((indicators b p).1 * diff + (indicators b p).2) + diff

/-- The body vanishes precisely for equal keys or a leading difference at the selected position. -/
private theorem body_bits {d p : ℕ} (hd : d < 2 ^ 64) (hp : p < 64) (flag : Bool) :
    (∀ b < 64, body d p flag b = 0) ↔
      if flag then d / 2 ^ p = 1 else d = 0 := by
  have high (b : ℕ) (h : 64 ≤ b) : d.testBit b = false :=
    Nat.testBit_lt_two_pow (hd.trans_le (Nat.pow_le_pow_right (by decide) h))
  have one (j : ℕ) : Nat.testBit 1 j = decide (j = 0) := by
    cases j with
    | zero => rfl
    | succ j => rw [Nat.testBit_lt_two_pow (Nat.one_lt_two_pow (by omega))]; simp
  cases flag with
  | false =>
    simp [body, boolField]
    refine ⟨fun h => ?_, by rintro rfl; simp⟩
    apply Nat.eq_of_testBit_eq
    intro b
    by_cases low : b < 64
    · simp [h b low]
    · simp [high b (by omega)]
  | true =>
    have read (b : ℕ) : body d p true b = 0 ↔ p ≤ b → d.testBit b = decide (b = p) := by
      rcases lt_trichotomy b p with lt | eq | gt
      · simp [body, indicators, lt, lt.ne, not_le.mpr lt, CharTwo.add_self_eq_zero,
          show boolField true = 1 by rfl]
      · subst b
        cases h : d.testBit p <;> simp [body, indicators, boolField, h, CharTwo.add_self_eq_zero]
      · simp [body, indicators, boolField, gt.ne', not_lt.mpr gt.le, gt.le]
    simp only [read, ↓reduceIte]
    constructor
    · intro h
      apply Nat.eq_of_testBit_eq
      intro j
      rw [Nat.testBit_div_two_pow]
      by_cases bound : j + p < 64
      · simp [h _ bound (by omega), one]
      · rw [high _ (by omega), Nat.testBit_lt_two_pow (Nat.one_lt_two_pow (by omega))]
    · intro h b _ le
      have test := congrArg (fun z : ℕ => z.testBit (b - p)) h
      simp only [Nat.testBit_div_two_pow, Nat.sub_add_cancel le] at test
      simpa [one, Nat.sub_eq_zero_iff_le, show b ≤ p ↔ b = p by omega] using test

/-- A key view has no bits beyond the comparison cube. -/
private theorem key_bound (op : MOpcode) (key : ComparisonKey) (r : MRecord) :
    key.view.value op.width r < 2 ^ 64 := by
  have fit (a : ℕ) : truncate op.width a < 2 ^ 64 :=
    (Nat.mod_lt a (Nat.two_pow_pos op.width)).trans_le
      (Nat.pow_le_pow_right (by decide) (by cases op <;> simp [MOpcode.width]))
  cases key <;> exact fit _

/-- The signed and unsigned target polynomials give their Boolean targets. -/
private theorem target_field (w : ℕ) (r : MRecord) (target : LessThanTarget) :
    (if (target == .signedDivisor) then
      (1 + boolField r.zeroDivisor) * (1 + boolField (signOf w r.rs2.toNat) * (1 + boolField r.keysDiffer))
     else 1 + boolField r.zeroDivisor) = boolField (target.value w r) := by
  cases target <;> cases z : r.zeroDivisor <;> cases s : signOf w r.rs2.toNat <;>
    cases f : r.keysDiffer <;> simp [LessThanTarget.value, boolField, z, s, f, CharTwo.add_self_eq_zero]

/-- The bit residual of a single record. -/
private def bitResidual (op : MOpcode) (r : MRecord) : ℕ → SparseField :=
  let c := comparisonOf op
  body (c.left.view.value op.width r ^^^ c.right.view.value op.width r) r.position r.keysDiffer

/-- The output residual compares the selected right-key bit with the target. -/
private def outputResidual (op : MOpcode) (r : MRecord) : SparseField :=
  let c := comparisonOf op
  boolField r.keysDiffer * boolField ((c.right.view.value op.width r).testBit r.position) +
    boolField (c.target.value op.width r)

/-- The two residuals together characterize the record-level predicate. -/
private theorem residuals (op : MOpcode) (r : MRecord) :
    (comparisonOf op).Holds op.width r ↔
      (∀ b < 64, bitResidual op r b = 0) ∧ outputResidual op r = 0 := by
  let c := comparisonOf op
  have bound := Nat.xor_lt_two_pow (key_bound op c.left r) (key_bound op c.right r)
  unfold bitResidual outputResidual
  rw [body_bits bound r.position.isLt]
  cases flag : r.keysDiffer <;>
    simp [Comparison.Holds, flag, show boolField false = 0 by rfl, show boolField true = 1 by rfl,
      bits_eq, c, show ∀ t, boolField t = 0 ↔ t = false by intro t; cases t <;> simp [boolField]]

/-- The summand on a record, before summing the position and bit selectors. -/
private def selected (op : MOpcode) (r : MRecord) (xi : Fin 6 → SparseField)
    (alpha beta : SparseField) (k b : ℕ) : SparseField :=
  let c := comparisonOf op
  let mass : SparseField := if k = r.position.val then 1 else 0
  let d := c.left.view.value op.width r ^^^ c.right.view.value op.width r
  alpha * cubeWeight xi b * mass * body d k r.keysDiffer b +
    beta * (if b = 0 then 1 else 0) *
      (mass * boolField r.keysDiffer * boolField ((c.right.view.value op.width r).testBit k) +
        (if k = 0 then 1 else 0) * boolField (c.target.value op.width r))

/-- Position zero carries the target, independently of the digit-selected right bit. -/
private theorem selected_sum (op : MOpcode) (r : MRecord) (xi : Fin 6 → SparseField)
    (alpha beta : SparseField) :
    (∑ k ∈ Finset.range 64, ∑ b ∈ Finset.range 64, selected op r xi alpha beta k b) =
      alpha * (∑ b ∈ Finset.range 64, cubeWeight xi b * bitResidual op r b) +
        beta * outputResidual op r := by
  have pos : r.position.val ∈ Finset.range 64 := Finset.mem_range.mpr r.position.isLt
  rw [Finset.sum_comm]
  simp only [selected, Finset.sum_add_distrib, mul_ite, ite_mul, mul_one,
    one_mul, zero_mul, mul_zero, Finset.sum_ite_eq', pos,
    ite_true]
  simp [bitResidual, outputResidual, Finset.sum_add_distrib, r.position.isLt, Finset.mul_sum, mul_assoc, mul_add]

/-- Summing on the cube leaves a weighted combination of the two residuals per record. -/
private theorem comparison_sum (op : MOpcode) (n : ℕ) (r : ℕ → MRecord)
    (tau : Fin n → SparseField) (xi : Fin 6 → SparseField) (alpha beta : SparseField) :
    cubeSum (comparisonMember op n r tau xi alpha beta).summand =
      ∑ i ∈ Finset.range (2 ^ n), cubeWeight tau i *
        (alpha * (∑ b ∈ Finset.range 64, cubeWeight xi b * bitResidual op (r i) b) +
          beta * outputResidual op (r i)) := by
  refine (axes_sum 6 n _ (fun i k b => cubeWeight tau i * selected op (r i) xi alpha beta k b)
    ?_).trans ?_
  · intro x i k b hi hk hb recPt posPt bitPt _
    have low : k % 8 < 2 ^ 3 := by omega
    have high : k / 8 < 2 ^ 3 := by omega
    have scalar : subPoint (vertex 6 k) 0 0 = vertex 0 0 := by ext j; exact j.elim0
    change subPoint x 12 n = vertex n i at recPt
    have hk' : k < 2 ^ 6 := hk
    simp only [comparisonMember, recPt, posPt, bitPt, (vertex_digits k).1, (vertex_digits k).2,
      scalar, vertex_joint hi hb, vertex_joint hi hk', vertex_joint hi low, vertex_joint hi high,
      vertex_joint hi (Nat.two_pow_pos 0), eq_vertex, vertex_zero hb, vertex_zero hk',
      compare_vertices hb hk, comparisonSource, digit_product, target_field]
    simp only [selected, body, Nat.testBit_xor, xor_field]
  · apply Finset.sum_congr rfl
    intro i _
    simp only [← Finset.mul_sum, show 2 ^ 6 = (64 : ℕ) by decide, selected_sum]

/-- Unit coefficient choices separate the body and output checks at every vertex. -/
theorem comparison_test : ComparisonMemberClaimIff := by
  intro op comparison present n records
  have known : comparisonOf op = comparison := by simp [comparisonOf, present]
  rw [← known]
  simp only [MemberClaimHolds, comparison_sum, residuals]
  constructor
  · intro valid tau xi alpha beta
    apply Finset.sum_eq_zero
    intro i hi
    obtain ⟨bits, output⟩ := valid i (Finset.mem_range.mp hi)
    rw [output, Finset.sum_eq_zero, mul_zero, mul_zero, add_zero, mul_zero]
    intro b hb
    rw [bits b (Finset.mem_range.mp hb), mul_zero]
  · intro valid i hi
    have isolate (xi : Fin 6 → SparseField) (a b : SparseField) := valid (vertex n i) xi a b
    simp only [select_sum (Finset.mem_range.mpr hi) (fun _ h => Finset.mem_range.mp h),
      comparisonMember] at isolate
    refine ⟨fun t ht => ?_, by simpa using isolate 0 0 1⟩
    have bit := isolate (vertex 6 t) 1 0
    simp only [one_mul, zero_mul, add_zero] at bit
    have selected := select_sum (n := 6) (Finset.mem_range.mpr ht)
      (fun _ h => Finset.mem_range.mp h) (bitResidual op (records i))
    exact selected.symm.trans bit

end BinaryJoltQed.Piop.Integer.Records.SparseProof
