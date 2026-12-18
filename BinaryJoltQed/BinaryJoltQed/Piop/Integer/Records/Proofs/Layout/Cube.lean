import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout.Geometry

/-!
# Factoring cube weights over aligned intervals

On an aligned interval, the high bits stay fixed and the remaining coordinates give the
interpolation weights in local order.
-/

namespace BinaryJoltQed.Piop.Integer.Records.LayoutProof

variable {R : Type} [CommRing R] {n : ℕ}

/-- The low and high coordinates select the two parts of a little-endian index. -/
theorem cubeWeight_split (p : Fin n → R) {k lo : ℕ} (hk : k ≤ n)
    (hlo : lo < 2 ^ k) (hi : ℕ) :
    cubeWeight p (lo + 2 ^ k * hi) =
      cubeWeight (subPoint p 0 k) lo * cubeWeight (subPoint p k (n - k)) hi := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le hk
  rw [Nat.add_sub_cancel_left, Nat.add_comm lo, cubeWeight, Fin.prod_univ_add]
  congr 1
  · refine Finset.prod_congr rfl fun j _ => ?_
    have hj : j.val < k + m := by omega
    simp only [Fin.val_castAdd, Nat.testBit_two_pow_mul_add hi hlo, ite_eq_left j.isLt,
      subPoint, Nat.zero_add, dite_eq_left hj]
    rfl
  · refine Finset.prod_congr rfl fun j _ => ?_
    have hj : k + j.val < k + m := by omega
    simp only [Fin.val_natAdd, Nat.testBit_two_pow_mul_add hi hlo,
      ite_eq_right (Nat.not_lt.mpr (Nat.le_add_right k j.val)), Nat.add_sub_cancel_left,
      subPoint, dite_eq_left hj]
    rfl

/-- Summing a product of independent bit factors sums each factor separately. -/
private theorem sum_bitFactors (f : Fin n → Bool → R) :
    (∑ i ∈ Finset.range (2 ^ n), ∏ j : Fin n, f j (i.testBit j)) =
      ∏ j, (f j true + f j false) := by
  rw [Finset.sum_range, ← Equiv.sum_comp (finFunctionFinEquiv (m := 2) (n := n))]
  let g := fun (j : Fin n) (b : Fin 2) => f j (decide (b.val = 1))
  calc
    _ = ∑ v : Fin n → Fin 2, ∏ j, g j (v j) := by
      refine Finset.sum_congr rfl fun v _ => Finset.prod_congr rfl fun j _ => ?_
      have h := finFunctionFinEquiv_symm_apply_val (finFunctionFinEquiv v) j
      rw [Equiv.symm_apply_apply] at h
      rw [Nat.testBit_eq_decide_div_mod_eq, ← h]
    _ = _ := by rw [← Fintype.prod_sum g]; simp [g, Fin.sum_univ_two, add_comm]

/-- The equality weights of the whole cube sum to one. -/
theorem sum_cubeWeight (p : Fin n → R) :
    (∑ i ∈ Finset.range (2 ^ n), cubeWeight p i) = 1 := by
  simpa [cubeWeight] using (sum_bitFactors fun j (b : Bool) => if b then p j else 1 - p j)

/-- Pairing two tables of equality weights yields the equality polynomial. -/
theorem sum_cubeWeight_mul (p q : Fin n → R) :
    (∑ i ∈ Finset.range (2 ^ n), cubeWeight p i * cubeWeight q i) = pointEq p q := by
  simp only [cubeWeight, ← Finset.prod_mul_distrib]
  simpa [pointEq] using (sum_bitFactors fun j (b : Bool) =>
    (if b then p j else 1 - p j) * (if b then q j else 1 - q j))

/-- Taking a slice of a prefix is the same as slicing the original point. -/
theorem prefix_slice (p : Fin n → R) {k start len : ℕ} (hk : k ≤ n)
    (h : start + len ≤ k) :
    subPoint (subPoint p 0 k) start len = subPoint p start len := by
  funext j
  simp only [subPoint, Nat.zero_add, dite_eq_left (show start + j.val < k by omega),
    dite_eq_left (show start + j.val < n by omega)]

/-- The final coordinates of a point can be given their known length. -/
theorem split_exact (p : Fin n → R) {k m lo : ℕ} (hn : n = k + m)
    (hlo : lo < 2 ^ k) (hi : ℕ) :
    cubeWeight p (lo + 2 ^ k * hi) =
      cubeWeight (subPoint p 0 k) lo * cubeWeight (subPoint p k m) hi := by
  subst n
  rw [cubeWeight_split p (Nat.le_add_right k m) hlo hi, Nat.add_sub_cancel_left]

/-- Restricting to one aligned subcube fixes all high coordinates. -/
theorem aligned_weight (p : Fin n → R) {k off j : ℕ} (hd : 2 ^ k ∣ off)
    (hf : off + 2 ^ k ≤ 2 ^ n) (hj : j < 2 ^ k) :
    cubeWeight p (off + j) = cubeWeight (subPoint p 0 k) j *
      cubeWeight (subPoint p k (n - k)) (off / 2 ^ k) := by
  have hk : k ≤ n := (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp (by omega)
  rw [← cubeWeight_split p hk hj, Nat.mul_div_cancel' hd, Nat.add_comm]

/-- Convert a mapped list of consecutive indices into a range sum. -/
theorem range_sum (f : ℕ → R) (m : ℕ) :
    ((List.range m).map f).sum = ∑ i ∈ Finset.range m, f i := by
  induction m with
  | zero => simp
  | succ m ih => simp [List.range_succ, Finset.sum_range_succ, ih]

/-- Sum over a concatenation of intervals in their local coordinates. -/
theorem span_sum {α : Type} (xs : List α) (off size : α → ℕ) (f : ℕ → R) :
    ((xs.flatMap fun a => span (off a) (size a)).map f).sum =
      (xs.map fun a => ∑ j ∈ Finset.range (size a), f (off a + j)).sum := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.flatMap_cons, List.map_append, List.sum_append, ih]
    simp [span, List.map_map, Function.comp_def, range_sum]

/-- A zero tail contributes nothing to a sum over packed intervals. -/
theorem Packed.sum {α : Type} {xs : List α} {off lg : α → ℕ} {N : ℕ}
    (pack : Packed xs off lg N) (f : ℕ → R)
    (zero : ∀ i, (xs.map fun a => 2 ^ lg a).sum ≤ i → f i = 0) :
    (∑ i ∈ Finset.range N, f i) =
      (xs.map fun a => ∑ j ∈ Finset.range (2 ^ lg a), f (off a + j)).sum := by
  rw [← span_sum, pack.cover, range_sum]
  exact (Finset.sum_subset (Finset.range_mono pack.fits) fun i _ hi =>
    zero i (not_lt.mp (mt Finset.mem_range.mpr hi))).symm

end BinaryJoltQed.Piop.Integer.Records.LayoutProof
