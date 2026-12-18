import BinaryJoltQed.Piop.Integer.Records.Statements
import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout.Cube

/-!
# Boolean vertices and little-endian sums for the sparse members

Little-endian indexing splits the Boolean cube into the bit, position and record coordinates
used by the sparse members.
-/

namespace BinaryJoltQed.Piop.Integer.Records.SparseProof

variable {n m : ℕ}

/-- The Boolean vertex numbered by its little-endian bits. -/
def vertex (n i : ℕ) : Fin n → SparseField := fun j => boolField (i.testBit j)

/-- The Boolean embedding converts XOR to addition. -/
theorem xor_field (a b : Bool) : boolField (a ^^ b) = boolField a + boolField b := by
  cases a <;> cases b <;> simp [boolField, CharTwo.add_self_eq_zero]

/-- In characteristic two, a vanishing sum identifies the two bits. -/
theorem bits_eq (a b : Bool) : boolField a + boolField b = 0 ↔ a = b := by
  cases a <;> cases b <;> simp [boolField, CharTwo.add_self_eq_zero]

/-- A Boolean equality weight is the Kronecker delta. -/
theorem vertex_weight {i j : ℕ} (hi : i < 2 ^ n) (hj : j < 2 ^ n) :
    cubeWeight (vertex n i) j = if j = i then 1 else 0 := by
  unfold cubeWeight
  split
  · subst j
    apply Finset.prod_eq_one
    intro k _
    cases h : i.testBit k <;> simp [vertex, boolField, h]
  · rename_i ne
    have different : ∃ k : Fin n, i.testBit k ≠ j.testBit k := by
      by_contra! same
      apply ne
      apply Nat.eq_of_testBit_eq
      intro k
      by_cases h : k < n
      · exact (same ⟨k, h⟩).symm
      · have le := Nat.pow_le_pow_right (by decide : 0 < 2) (le_of_not_gt h)
        rw [Nat.testBit_lt_two_pow (hi.trans_le le), Nat.testBit_lt_two_pow (hj.trans_le le)]
    obtain ⟨k, hk⟩ := different
    apply Finset.prod_eq_zero (Finset.mem_univ k)
    cases a : i.testBit k <;> cases b : j.testBit k <;> simp [a, b, vertex, boolField] at hk ⊢

/-- Evaluation at a vertex selects a single term of a weighted sum. -/
theorem select_sum {s : Finset ℕ} {i : ℕ} (hi : i ∈ s) (fit : ∀ j ∈ s, j < 2 ^ n)
    (f : ℕ → SparseField) :
    (∑ j ∈ s, cubeWeight (vertex n i) j * f j) = f i := by
  rw [Finset.sum_eq_single_of_mem i hi]
  · simp [vertex_weight (fit i hi) (fit i hi)]
  · intro j hj ne
    simp [vertex_weight (fit i hi) (fit j hj), ne]

/-- Express a multilinear evaluation with natural-number indices. -/
theorem table_range (x : Fin n → SparseField) (f : ℕ → SparseField) :
    multilinearAt x (fun j => f j) = ∑ j ∈ Finset.range (2 ^ n), cubeWeight x j * f j :=
  (Finset.sum_range (fun j => cubeWeight x j * f j)).symm

/-- A table's multilinear extension recovers the table on the cube. -/
theorem vertex_table (f : ℕ → SparseField) {i : ℕ} (hi : i < 2 ^ n) :
    multilinearAt (vertex n i) (fun j => f j) = f i := by
  rw [table_range]
  exact select_sum (Finset.mem_range.mpr hi) (fun _ h => Finset.mem_range.mp h) f

/-- Both axes of a joint evaluation specialize independently. -/
theorem vertex_joint {i j : ℕ} (hi : i < 2 ^ n) (hj : j < 2 ^ m) (f : ℕ → ℕ → SparseField) :
    jointAt (vertex n i) (vertex m j) f = f i j := by
  simp only [jointAt, mul_assoc, ← Finset.mul_sum]
  exact (vertex_table (fun a => multilinearAt (vertex m j) (fun b => f a b)) hi).trans
    (vertex_table (f i) hj)

/-- Equality against a vertex is its cube weight. -/
theorem eq_vertex (x : Fin n → SparseField) (i : ℕ) : pointEq x (vertex n i) = cubeWeight x i := by
  apply Finset.prod_congr rfl
  intro j _
  cases h : i.testBit j <;> simp [vertex, boolField, h]

/-- Equality against zero selects the all-zero vertex. -/
theorem vertex_zero {i : ℕ} (hi : i < 2 ^ n) :
    pointEq (vertex n i) 0 = if i = 0 then 1 else 0 := by
  rw [show (0 : Fin n → SparseField) = vertex n 0 by ext; simp [vertex, boolField],
    eq_vertex, vertex_weight hi (Nat.two_pow_pos _)]
  simp [eq_comm]

/-- The low coordinates of a packed vertex are its low index. -/
theorem vertex_low {i : ℕ} (hi : i < 2 ^ n) (j m : ℕ) :
    subPoint (vertex (n + m) (i + 2 ^ n * j)) 0 n = vertex n i := by
  funext k
  rw [Nat.add_comm i]
  simp [subPoint, vertex, show k.val < n + m by omega, Nat.testBit_two_pow_mul_add j hi, k.isLt]

/-- The high coordinates of a packed vertex are its high index. -/
theorem vertex_high {i : ℕ} (hi : i < 2 ^ n) (j m : ℕ) :
    subPoint (vertex (n + m) (i + 2 ^ n * j)) n m = vertex m j := by
  funext k
  rw [Nat.add_comm i]
  simp [subPoint, vertex, Nat.testBit_two_pow_mul_add j hi, show ¬ n + k.val < n by omega]

/-- Packed indices enumerate the Cartesian product, with the low axis varying first. -/
theorem sum_packed (a b : ℕ) (f : ℕ → SparseField) :
    (∑ x ∈ Finset.range (a * b), f x) =
      ∑ j ∈ Finset.range b, ∑ i ∈ Finset.range a, f (i + a * j) := by
  induction b with
  | zero => simp
  | succ b ih => rw [Nat.mul_succ, Finset.sum_range_add, ih, Finset.sum_range_succ]; simp [add_comm]

/-- Evaluate a three-axis summand one record and one position at a time. -/
theorem axes_sum (d n : ℕ) (f : (Fin (d + 6 + n) → SparseField) → SparseField)
    (g : ℕ → ℕ → ℕ → SparseField)
    (eval : ∀ (x : Fin (d + 6 + n) → SparseField) (i k t : ℕ),
      i < 2 ^ n → k < 64 → t < 2 ^ d →
      subPoint x (d + 6) n = vertex n i → subPoint x d 6 = vertex 6 k →
      subPoint x 0 d = vertex d t → subPoint x 0 (d + 6) = vertex (d + 6) (t + 2 ^ d * k) →
      f x = g i k t) :
    cubeSum f = ∑ i ∈ Finset.range (2 ^ n), ∑ k ∈ Finset.range 64,
      ∑ t ∈ Finset.range (2 ^ d), g i k t := by
  change (∑ x : Fin (2 ^ (d + 6 + n)), f (vertex _ x)) = _
  rw [← Finset.sum_range (fun x => f (vertex _ x)), pow_add, sum_packed]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [pow_add, sum_packed]
  refine Finset.sum_congr rfl fun k hk => Finset.sum_congr rfl fun t ht => ?_
  rw [Finset.mem_range] at hi hk ht
  have fit : t + 2 ^ d * k < 2 ^ (d + 6) := by
    rw [pow_add]
    exact (Nat.add_lt_add_right ht _).trans_le (by
      rw [add_comm, ← Nat.mul_succ]
      exact Nat.mul_le_mul_left _ hk)
  have low := vertex_low fit i n
  rw [pow_add] at low
  apply eval _ i k t hi hk ht
  · simpa only [pow_add] using vertex_high fit i n
  · rw [← LayoutProof.prefix_slice _ (Nat.le_add_right (d + 6) n) (le_refl (d + 6)), low]
    exact vertex_high ht _ _
  · rw [← LayoutProof.prefix_slice _ (Nat.le_add_right (d + 6) n) (show 0 + d ≤ d + 6 by omega), low]
    exact vertex_low ht _ _
  · exact low

/-- The two position digits at a vertex select exactly the record's position. -/
theorem digit_product (p : Fin 64) (k : ℕ) :
    boolField (decide (p.val % 8 = k % 8)) * boolField (decide (p.val / 8 = k / 8)) =
      if k = p.val then 1 else 0 := by
  by_cases h : k = p.val
  · simp [h, boolField]
  · by_cases e : p.val % 8 = k % 8
    · simp [boolField, h, show p.val / 8 ≠ k / 8 by omega]
    · simp [boolField, h, e]

/-- Splitting a six-bit position vertex gives its two radix-eight digits. -/
theorem vertex_digits (k : ℕ) :
    subPoint (vertex 6 k) 0 3 = vertex 3 (k % 8) ∧
    subPoint (vertex 6 k) 3 3 = vertex 3 (k / 8) := by
  have lo : k % 8 < 2 ^ 3 := by omega
  have pack : k % 8 + 2 ^ 3 * (k / 8) = k := Nat.mod_add_div k 8
  exact ⟨by simpa only [pack] using vertex_low lo (k / 8) 3,
    by simpa only [pack] using vertex_high lo (k / 8) 3⟩

/-- The decoder bit axis ranges over precisely the word width. -/
theorem bit_width (op : MOpcode) : 2 ^ decoderBitVariables op = op.width := by
  cases op <;> simp [decoderBitVariables, MOpcode.width, show 64 = 2 ^ 6 by decide,
    show 32 = 2 ^ 5 by decide, Nat.log_pow, -Nat.reducePow]

/-- Auxiliary partials compose by splitting the low bits of each index. -/
theorem partials (x : Fin n → SparseField) (table : ℕ → SparseField) (h : m ≤ n) :
    multilinearAt (subPoint x 0 m) (fun b =>
      multilinearAt (subPoint x m (n - m)) fun z => table (b.val + 2 ^ m * z.val)) =
    multilinearAt x (fun i => table i) := by
  rw [table_range x table, table_range _ (fun b => multilinearAt (subPoint x m (n - m))
    fun z => table (b + 2 ^ m * z.val))]
  simp only [multilinearAt, Finset.mul_sum]
  rw [Finset.sum_comm, ← Finset.sum_range (fun z => ∑ i ∈ Finset.range (2 ^ m),
    cubeWeight (subPoint x 0 m) i * (cubeWeight (subPoint x m (n - m)) z * table (i + 2 ^ m * z))),
    show 2 ^ n = 2 ^ m * 2 ^ (n - m) by rw [← pow_add, Nat.add_sub_of_le h],
    sum_packed]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i hi => ?_
  rw [LayoutProof.cubeWeight_split x h (Finset.mem_range.mp hi), mul_assoc]

/-- Indexing the Boolean cube by bit strings gives the host's sum. -/
theorem host_cube (p : MvPolynomial (Fin n) SparseField) :
    cubeSum (fun x => MvPolynomial.eval x p) = Hosted.cubeSum p := by
  rw [cubeSum, ← Equiv.sum_comp (finFunctionFinEquiv (m := 2) (n := n))]
  apply Finset.sum_congr rfl
  intro v _
  apply congrArg (fun x => MvPolynomial.eval x p)
  funext j
  have h := finFunctionFinEquiv_symm_apply_val (finFunctionFinEquiv v) j
  rw [Equiv.symm_apply_apply] at h
  rw [Nat.testBit_eq_decide_div_mod_eq, ← h, Function.comp_apply]
  generalize v j = b
  fin_cases b <;> rfl

end BinaryJoltQed.Piop.Integer.Records.SparseProof
