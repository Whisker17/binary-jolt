import BinaryJoltQed.Exec.Bridge
import BinaryJoltQed.Piop.Router.Cycles.Statements

/-!
# The initial and terminal values of the five router cycle members

Each router member starts with a sum over all cycles and ends with its opening value weighted
by the cycle equality polynomial.
-/

namespace BinaryJoltQed.Piop.Router.Cycles

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open EvalContext (mleAt slice eqAt)
open CPoly Sumcheck

attribute [local instance] fieldComparison lawfulFieldComparison

section Interpolation

variable {F : Type} [Field F] [CharP F 2] {n : ℕ}

/-- Integer-indexed interpolation uses the same little-endian weights as the catalogue. -/
theorem eval_table_eq_mleAt (table : Fin (2 ^ n) → F) (x : Fin n → F) :
    CompPoly.CMlPolynomialEval.eval (Vector.ofFn table) (Vector.ofFn x) = mleAt x table := by
  rw [CompPoly.CMlPolynomialEval.eval_ofFn_eq_MvPolynomial_MLE', MvPolynomial.MLE'_eval, mleAt]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hBits : (bits j : Fin n → F) = (finFunctionFinEquiv.symm j : Fin n → F) := by
    obtain ⟨v, rfl⟩ := finFunctionFinEquiv.surjective j
    rw [Equiv.symm_apply_apply]
    exact funext (Exec.bits_finFunctionFinEquiv v)
  rw [eq_eq_eqTilde, hBits, MvPolynomial.eqTilde, MvPolynomial.eqTilde,
    MvPolynomial.eqPolynomial_symm]

/-- Interpolation recovers a multilinear polynomial from its cube values. -/
private theorem extend_multilinear (p : MvPolynomial (Fin n) F)
    (degree : ∀ i, p.degreeOf i ≤ 1) (x : Fin n → F) :
    mleAt x (fun j => MvPolynomial.eval (bits j) p) = MvPolynomial.eval x p := by
  rw [← eval_table_eq_mleAt, CompPoly.CMlPolynomialEval.eval_ofFn_eq_MvPolynomial_MLE',
    MvPolynomial.MLE']
  apply congrArg (MvPolynomial.eval x)
  refine (MvPolynomial.eq_MLE_of_degreeOf_le_one_of_eval_zeroOne_eq _ p degree ?_).symm
  intro v
  dsimp only [Function.comp_apply]
  rw [show (bits (finFunctionFinEquiv v) : Fin n → F) = (v : Fin n → F) from
    funext (Exec.bits_finFunctionFinEquiv v)]

/-- The equality factor interpolates to equality at the two field points. -/
private theorem extend_eq (x y : Fin n → F) :
    mleAt y (fun j => Protocol.eq x (bits j)) = Protocol.eq x y := by
  simp only [eq_eq_eqTilde, MvPolynomial.eqTilde]
  exact extend_multilinear _ (MvPolynomial.eqPolynomial_degreeOf x) y

/-- A constant table extends to its constant value. -/
private theorem extend_constant (x : Fin n → F) (c : F) : mleAt x (fun _ => c) = c := by
  simpa using extend_multilinear (MvPolynomial.C c) (by simp) x

omit [CharP F 2] in
/-- Extension is additive in the table. -/
private theorem extend_add (x : Fin n → F) (f g : Fin (2 ^ n) → F) :
    mleAt x (fun j => f j + g j) = mleAt x f + mleAt x g := by
  simp only [mleAt, mul_add, Finset.sum_add_distrib]

omit [CharP F 2] in
/-- Extension commutes with multiplication by a constant. -/
private theorem extend_scale (x : Fin n → F) (c : F) (f : Fin (2 ^ n) → F) :
    mleAt x (fun j => c * f j) = c * mleAt x f := by
  simp only [mleAt, Finset.mul_sum, mul_left_comm c]

omit [CharP F 2] in
/-- An indicator on the cube extends to the weight of its index. -/
private theorem extend_indicator (x : Fin n → F) (k : ℕ) (hk : k < 2 ^ n) :
    mleAt x (fun j => if j.val = k then 1 else 0) = eqAt x k := by
  have h (j : Fin (2 ^ n)) : j.val = k ↔ j = ⟨k, hk⟩ := by rw [Fin.ext_iff]
  simp [mleAt, eqAt, Nat.mod_eq_of_lt hk, h]

/-- A source word selected by its high digit extends separately in digit and bit. -/
private theorem extend_word (x : Fin 6 → F) (y : Fin n → F) (k : ℕ) (hk : k < 2 ^ n)
    (word : Fin 64 → F) :
    mleAt (Fin.append x y) (fun j =>
      (if (Tables.slice j 6 n).val = k then 1 else 0) * word (Tables.slice j 0 6)) =
      eqAt y k * mleAt x word := by
  have hIndex (v : Fin (6 + n) → Fin 2) :
      (BooleanTable.index v).val = (BooleanTable.index (BooleanTable.low v)).val +
        64 * (BooleanTable.index (BooleanTable.high v)).val := by
    simp only [BooleanTable.index, finFunctionFinEquiv_apply, BooleanTable.low, BooleanTable.high]
    rw [Fin.sum_univ_add]
    simp only [Fin.val_castAdd, Fin.val_natAdd, pow_add, mul_left_comm _ (2 ^ 6), ← Finset.mul_sum]
    rfl
  let f := fun (a : Fin 64) (b : Fin (2 ^ n)) => (if b.val = k then 1 else 0) * word a
  have hTable (j : Fin (2 ^ (6 + n))) :
      f (Tables.slice j 0 6) (Tables.slice j 6 n) =
        (BooleanTable.ofTwo 6 n f).eval (finFunctionFinEquiv.symm j) := by
    obtain ⟨v, rfl⟩ := finFunctionFinEquiv.surjective j
    erw [Equiv.symm_apply_apply]
    change f (Tables.slice (BooleanTable.index v) 0 6) (Tables.slice (BooleanTable.index v) 6 n) =
      f (BooleanTable.index (BooleanTable.low v)) (BooleanTable.index (BooleanTable.high v))
    congr 1 <;> apply Fin.ext <;> simp only [Tables.slice, hIndex v]
    · omega
    · rw [Nat.mod_eq_of_lt (by omega)]
      omega
  change mleAt (Fin.append x y) (fun j => f (Tables.slice j 0 6) (Tables.slice j 6 n)) = _
  simp_rw [hTable]
  have hHigh (a : Fin 64) : mleAt y (f a) = eqAt y k * word a := by
    rw [← extend_indicator y k hk]
    simp only [f, mleAt, Finset.sum_mul, mul_assoc]
  exact (Exec.BooleanTable.extension_ofTwo f x y).trans (by
    simp_rw [hHigh]
    exact extend_scale _ _ _)

omit [CharP F 2] in
/-- A sum of words may be extended term by term. -/
private theorem extend_sum {m : ℕ} (x : Fin n → F) (f : Fin (2 ^ n) → Fin m → F) :
    mleAt x (fun j => ∑ k, f j k) = ∑ k, mleAt x fun j => f j k := by
  simp only [mleAt, Finset.mul_sum]
  rw [Finset.sum_comm]

/-- A one-bit selector interpolates the two words at its two endpoints. -/
private theorem extend_pair (x : Fin 6 → F) (y : Fin 1 → F) (a b : Fin 64 → F) :
    mleAt (Fin.append x y) (fun j =>
      let u : F := Tables.ofBool ((Tables.slice j 6 1).val = 1)
      (1 + u) * a (Tables.slice j 0 6) + u * b (Tables.slice j 0 6)) =
      eqAt y 0 * mleAt x a + eqAt y 1 * mleAt x b := by
  rw [← extend_word x y 0 (by decide), ← extend_word x y 1 (by decide), ← extend_add]
  apply congrArg (mleAt _)
  funext j
  generalize Tables.slice j 6 1 = digit
  fin_cases digit <;> simp [Tables.ofBool, CharTwo.add_self_eq_zero]

end Interpolation

variable {admitted : Admitted} (x : Fin 17 → F128) (r : Fin admitted.logT → F128)
  (w : BitTable admitted)

/-- The Variant source reads eight words, the raw variant bits and one constant address. -/
private theorem variant_source :
    mleAt r (sourceFactor admitted x w .variant) =
      (∑ n, variantWordWeight x n * variantWordValues (openingsAt admitted x r w) n) +
        (openingsAt admitted x r w).variantBits + variantOneWeight x := by
  have hPoint : (fun i => x (Tables.LaneRouter.variant.sourceSlot i)) = slice x 0 10 := by
    funext i; fin_cases i <;> rfl
  have hSplit : slice x 0 10 = Fin.append (slice x 0 6) (slice x 6 4) := by
    funext i; fin_cases i <;> rfl
  have hWord (n : Fin 8) (j : Fin (2 ^ admitted.logT)) :
      mleAt (slice x 0 10) (fun s =>
        (if (Tables.slice s 6 4).val = n.val then 1 else 0) *
          Tables.variantWord admitted.widths (fieldTable w) admitted.pub n
            (Tables.slice s 0 6) j) =
      variantWordWeight x n * mleAt (slice x 0 6) (fun a =>
        Tables.variantWord admitted.widths (fieldTable w) admitted.pub n a j) := by
    rw [hSplit]
    exact extend_word (slice x 0 6) (slice x 6 4) n.val (by omega) (fun a =>
      Tables.variantWord admitted.widths (fieldTable w) admitted.pub n a j)
  unfold sourceFactor cycleFactor
  rw [hPoint]
  simp only [Tables.LaneRouter.sourceBits, Tables.source]
  simp only [extend_add, extend_sum, hWord, extend_indicator (slice x 0 10) 768 (by decide),
    extend_scale, extend_constant]
  rw [Fin.sum_univ_eight, Fin.sum_univ_eight]
  rfl

/-- Compare selects three words and the bit-zero entry of the fourth word. -/
private theorem compare_source :
    let values := openingsAt admitted x r w
    mleAt r (sourceFactor admitted x w .compare) =
      compareWordWeight x 0 * values.rs1 + compareWordWeight x 1 * values.rs2 +
        compareWordWeight x 2 * values.imm + compareOneWeight x := by
  have hPoint : (fun i => x (Tables.LaneRouter.compare.sourceSlot i)) =
      Fin.append (slice x 0 6) (slice x 12 2) := by funext i; fin_cases i <;> rfl
  have hWord (n : Fin 3) (j : Fin (2 ^ admitted.logT)) :=
    extend_word (slice x 0 6) (slice x 12 2) n.val (by omega) (fun a =>
      Tables.compareWord admitted.widths (fieldTable w) admitted.pub n a j)
  have hOne : mleAt (Fin.append (slice x 0 6) (slice x 12 2)) (fun s =>
      if (Tables.slice s 6 2).val = 3 ∧ (Tables.slice s 0 6).val = 0 then 1 else 0) =
      compareOneWeight x := by
    rw [compareOneWeight, mul_comm, ← extend_indicator (slice x 0 6) 0 (by decide),
      ← extend_word _ _ 3 (by decide)]
    simp only [ite_mul, one_mul, zero_mul, ite_and]
  unfold sourceFactor cycleFactor
  rw [hPoint]
  simp only [Tables.LaneRouter.sourceBits, Tables.source]
  simp only [extend_add, extend_sum, hWord, hOne, extend_scale, extend_constant]
  rw [Fin.sum_univ_three]
  rfl

/-- Memory selects RamRead or RdPre at slot nine. -/
private theorem memory_source :
    mleAt r (sourceFactor admitted x w .memory) =
      memoryWordWeight x 0 * (openingsAt admitted x r w).ramRead +
      memoryWordWeight x 1 * (openingsAt admitted x r w).rdPre := by
  have hPoint : (fun i => x (Tables.LaneRouter.memory.sourceSlot i)) =
      Fin.append (slice x 0 6) (slice x 9 1) := by funext i; fin_cases i <;> rfl
  have hPair (j : Fin (2 ^ admitted.logT)) := extend_pair (slice x 0 6) (slice x 9 1)
    (fun a => Tables.ramRead admitted.widths (fieldTable w) admitted.pub a j)
    (fun a => Tables.rdPre admitted.widths (fieldTable w) admitted.pub a j)
  unfold sourceFactor cycleFactor
  rw [hPoint]
  simp only [Tables.LaneRouter.sourceBits, Tables.source, hPair, extend_add, extend_scale]
  rfl

/-- Branch selects the fall-through PC or PC plus immediate at slot six. -/
private theorem branch_source :
    mleAt r (sourceFactor admitted x w .branch) =
      branchWordWeight x 0 * (openingsAt admitted x r w).fallThroughPC +
      branchWordWeight x 1 * (openingsAt admitted x r w).pcPlusImm := by
  have hPoint : (fun i => x (Tables.LaneRouter.branch.sourceSlot i)) =
      Fin.append (slice x 0 6) (slice x 6 1) := by funext i; fin_cases i <;> rfl
  have hPair (j : Fin (2 ^ admitted.logT)) := extend_pair (slice x 0 6) (slice x 6 1)
    (fun a => Tables.ft admitted.widths (fieldTable w) admitted.pub a j)
    (fun a => Tables.pcImm admitted.widths (fieldTable w) admitted.pub a j)
  unfold sourceFactor cycleFactor
  rw [hPoint]
  simp only [Tables.LaneRouter.sourceBits, Tables.source, hPair, extend_add, extend_scale]
  rfl

/-- Shift reads the second register directly. -/
private theorem shift_source :
    mleAt r (sourceFactor admitted x w .shift) = (openingsAt admitted x r w).rs2 := by
  have hPoint : (fun i => x (Tables.LaneRouter.shift.sourceSlot i)) = slice x 0 6 := by
    funext i; fin_cases i <;> rfl
  unfold sourceFactor
  rw [hPoint]
  rfl

/-- With no coordinates left, the column point is the list of fixed challenges. -/
theorem columnPoint_fixed (fixed : FixedCycleCoordinates admitted 0) :
    Spartan.columnPoint fixed.val (Fin.elim0 : Fin 0 → F128) = fixed.toPoint := by
  funext i
  have hi : i.val < fixed.val.length := by have := fixed.property; omega
  simp [Spartan.columnPoint, FixedCycleCoordinates.toPoint, List.getD, hi]

/-- The five factors at the final point are exactly the verifier's expression. -/
private theorem terminal_product (input : Input admitted) (k : Fin 5) :
    let factors := memberFactors admitted input w k
    mleAt r (factors 0) * mleAt r (factors 1) * mleAt r (factors 2) *
        mleAt r (factors 3) * mleAt r (factors 4) =
      Protocol.eq input.outerCyclePoint r *
        memberOutput input.slotPoint (openingsAt admitted input.slotPoint r w) k := by
  have he : mleAt r (equalityTable admitted input.outerCyclePoint) =
      Protocol.eq input.outerCyclePoint r := extend_eq _ _
  fin_cases k <;>
    simp [memberFactors, memberRouter, memberCatalogueRouter, Router.toLane, selectorFactors,
      he, extend_constant, variant_source, shift_source, memory_source, compare_source,
      branch_source, memberOutput, mul_assoc, -mul_eq_mul_left_iff] <;> rfl

/-- The sum over an empty grid of remaining coordinates reads the terminal member value. -/
theorem gridSum_terminal (input : Input admitted) (k : Fin 5)
    (fixed : FixedCycleCoordinates admitted 0) :
    Summand.gridSum (memberSummand admitted input) ![0, 1] 0 k fixed (fun _ => w) =
      Protocol.eq input.outerCyclePoint fixed.toPoint *
        memberOutput input.slotPoint (openingsAt admitted input.slotPoint fixed.toPoint w) k := by
  unfold Summand.gridSum
  rw [Fintype.sum_unique]
  change (cycleProduct fixed (memberFactors admitted input w k)).eval _ = _
  simp only [cycleProduct, CMvPolynomial.eval_mul, restrictedCycleTable,
    Spartan.eval_restrictTable_zero, columnPoint_fixed, eval_table_eq_mleAt]
  exact terminal_product fixed.toPoint w input k

/-- Initially the grid sum is the sum of the five-factor products over all cycles. -/
theorem gridSum_initial (input : Input admitted) (k : Fin 5) :
    Summand.gridSum (memberSummand admitted input) ![0, 1] admitted.logT k
      (FixedCycleCoordinates.initial admitted) (fun _ => w) = memberCubeSum admitted input w k := by
  unfold Summand.gridSum memberCubeSum
  rw [← finFunctionFinEquiv.sum_comp (fun j => ∏ i, memberFactors admitted input w k i j)]
  refine Finset.sum_congr rfl fun v _ => ?_
  have hGrid : (![0, 1] : Fin 2 → F128) ∘ v = fun i => ((v i : ℕ) : F128) := by
    funext i
    change (![0, 1] : Fin 2 → F128) (v i) = _
    generalize v i = b
    fin_cases b <;> simp
  rw [hGrid, Fin.prod_univ_five]
  change (cycleProduct (FixedCycleCoordinates.initial admitted) (memberFactors admitted input w k)).eval
    (fun i => ((v i : ℕ) : F128)) = _
  simp only [cycleProduct, restrictedCycleTable, FixedCycleCoordinates.initial,
    CMvPolynomial.eval_mul, Spartan.eval_restrictTable_boolean, Spartan.columnPoint_nil,
    CompPoly.CMlPolynomialEval.eval_ofFn_boolean]

end BinaryJoltQed.Piop.Router.Cycles
