import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Model

/-!
# Factoring the interpolation weights of a packed Boolean cube

Interpolation weights factor over the low and high index bits, and summing over repeated
columns removes the high coordinates.
-/

namespace BinaryJoltQed.Piop.Integer.ExponentModel

open BF128Ghash

/-- Group the entries of a flattened table by their high index. -/
theorem sum_blocks {R : Type} [AddCommMonoid R] (f : ℕ → R) (m n : ℕ) :
    ∑ i ∈ Finset.range (m * n), f i =
      ∑ j ∈ Finset.range n, ∑ i ∈ Finset.range m, f (i + m * j) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Nat.mul_succ, Finset.sum_range_add, ih, Finset.sum_range_succ]
    simp only [Nat.add_comm (m * n)]

local notation "F" => ConcreteBF128Ghash

/-- Low and high index bits contribute independent interpolation weights. -/
theorem cubeWeight_split {m r c : ℕ} (x : Fin m → F) (hm : m = r + c)
    (i j : ℕ) (hi : i < 2 ^ r) :
    cubeWeight x (i + 2^r * j) =
      cubeWeight (pointSegment x 0 r) i * cubeWeight (pointSegment x r c) j := by
  subst m
  unfold cubeWeight
  rw [Fin.prod_univ_add, Nat.add_comm i]
  congr 1
  · refine Finset.prod_congr rfl fun k _ => ?_
    simp [Nat.testBit_two_pow_mul_add _ hi, k.isLt, pointSegment, pointAt,
      show k.val < r + c by omega]
    rfl
  · refine Finset.prod_congr rfl fun k _ => ?_
    simp [Nat.testBit_two_pow_mul_add _ hi, pointSegment, pointAt, k.isLt]
    rfl

/-- A cube of interpolation weights has total mass one. -/
theorem cubeWeight_sum {m : ℕ} (x : Fin m → F) :
    (∑ i ∈ Finset.range (2^m), cubeWeight x i) = 1 := by
  induction m with
  | zero => simp [cubeWeight]
  | succ m ih =>
    rw [pow_succ, sum_blocks]
    have h (j : ℕ) : (∑ i ∈ Finset.range (2 ^ m), cubeWeight x (i + 2 ^ m * j)) =
        cubeWeight (pointSegment x m 1) j := by
      trans ∑ i ∈ Finset.range (2 ^ m),
        cubeWeight (pointSegment x 0 m) i * cubeWeight (pointSegment x m 1) j
      · exact Finset.sum_congr rfl fun i hi => cubeWeight_split x rfl i j (Finset.mem_range.mp hi)
      rw [← Finset.sum_mul, ih, one_mul]
    simp_rw [h]
    simp [Finset.sum_range_succ, cubeWeight]

/-- Convert a table on natural indices to an evaluation on its finite domain. -/
theorem multilinear_range {m : ℕ} (x : Fin m → F) (f : ℕ → F) :
    multilinearAt x (fun i => f i) = ∑ i ∈ Finset.range (2^m), cubeWeight x i * f i := by
  rw [← Fin.sum_univ_eq_sum_range]
  rfl

/-- The high coordinates have total weight one when the columns repeat. -/
theorem repeat_columns {m r : ℕ} (x : Fin m → F) (hr : r ≤ m) (f : ℕ → F) :
    (∑ i ∈ Finset.range (2 ^ m), cubeWeight x i * f (i % 2 ^ r)) =
      ∑ i ∈ Finset.range (2 ^ r), cubeWeight (pointSegment x 0 r) i * f i := by
  obtain ⟨c, rfl⟩ := Nat.exists_eq_add_of_le hr
  rw [pow_add, sum_blocks, Finset.sum_comm]
  refine Finset.sum_congr rfl fun i hi => ?_
  have h := Finset.mem_range.mp hi
  simp_rw [cubeWeight_split (r := r) (c := c) x rfl i _ h, Nat.add_mul_mod_self_left,
    Nat.mod_eq_of_lt h, ← Finset.sum_mul, ← Finset.mul_sum, cubeWeight_sum, mul_one]

end BinaryJoltQed.Piop.Integer.ExponentModel
