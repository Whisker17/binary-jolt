import BinaryJoltQed.Piop.VirtualOperands.Claim

/-!
# Linearity of virtual-operand claims

The weighted sum is linear in the weight, and so is the push of a record weight to the trace
domain. The push preserves the weighted sum: pairing the pushed weight with a source equals
pairing each live record's weight with the source at its cycle. A tensor that fits a table lies
inside it. The store increment read reindexes the 128 bits of its two lanes by lane and bit.

## Main results

* `pair_add`, `pair_smul`, `Omega.eval_append`, `RecordTable.push_add`,
  `RecordTable.push_smul`: linearity.
* `RecordTable.pair_push`: the push preserves the weighted sum.
* `Tensor.window_le`: a tensor that fits lies inside the table.
* `MixedClaim.discrepancy_append_zero`, `MixedClaim.traceSum_split`: an empty term and a split
  term leave the trace total unchanged.
* `deltaRead_eval`: the two-lane reindexing of the store increment read.
-/

namespace BinaryJoltQed.Piop.VirtualOperands

open scoped BigOperators

variable {F : Type} [CommRing F]

/-- The weighted sum is additive in the weight. -/
theorem pair_add (logT : ℕ) (w₁ w₂ S : Weight F) :
    pair logT (w₁ + w₂) S = pair logT w₁ S + pair logT w₂ S := by
  simp only [pair, Pi.add_apply, add_mul, Finset.sum_add_distrib]

/-- The weighted sum is homogeneous in the weight. -/
theorem pair_smul (logT : ℕ) (a : F) (w S : Weight F) :
    pair logT (fun t b => a * w t b) S = a * pair logT w S := by
  simp only [pair, Finset.mul_sum, mul_assoc]

/-- The weight of concatenated tensor lists is the sum of their weights. -/
theorem Omega.eval_append (ω₁ ω₂ : Omega F) : Omega.eval (ω₁ ++ ω₂) = ω₁.eval + ω₂.eval := by
  funext i b
  simp [Omega.eval]

/-- The push is additive. -/
theorem RecordTable.push_add (T : RecordTable) (w₁ w₂ : Weight F) :
    T.push (w₁ + w₂) = T.push w₁ + T.push w₂ := by
  funext c b
  simp only [push, Pi.add_apply, ite_add_zero, Finset.sum_add_distrib]

/-- The push is homogeneous. -/
theorem RecordTable.push_smul (T : RecordTable) (a : F) (w : Weight F) :
    T.push (fun i b => a * w i b) = fun c b => a * T.push w c b := by
  funext c b
  simp only [push, Finset.mul_sum, mul_ite_zero]

/-- The push preserves the weighted sum when every live pointer lies in the trace: the pushed
weight paired with `S` is the sum over live records of their weights against `S` at their
cycles. Records that share a cycle add. -/
theorem RecordTable.pair_push {T : RecordTable} {logT : ℕ}
    (inside : ∀ i < T.live, T.pointer i < 2 ^ logT) (w S : Weight F) :
    pair logT (T.push w) S =
      ∑ i ∈ Finset.range T.live, ∑ b ∈ Finset.range 64, w i b * S (T.pointer i) b := by
  simp only [pair, push, Finset.sum_mul, ite_zero_mul]
  rw [Finset.sum_comm]
  conv_rhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [Finset.sum_ite_eq, ite_eq_left (Finset.mem_range.mpr (inside i (Finset.mem_range.mp hi)))]

/-- A tensor that fits a table of $2^d$ records lies inside it. -/
theorem Tensor.window_le {τ : Tensor F} {d : ℕ} (fits : τ.fits d = true) :
    τ.start + 2 ^ τ.localLog ≤ 2 ^ d := by
  simp only [Tensor.fits, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at fits
  obtain ⟨⟨aligned, width⟩, bound⟩ := fits
  have h := Nat.mul_le_mul_left (2 ^ τ.localLog) (Nat.succ_le_of_lt bound)
  rwa [Nat.mul_succ, Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero aligned),
    ← Nat.pow_add, Nat.add_sub_of_le width] at h

/-- Appending a term of empty weight changes no trace discrepancy. -/
theorem MixedClaim.discrepancy_append_zero (T : RecordTable) (logT : ℕ)
    (S : SourceId → Weight F) (c : MixedClaim F) (s : SourceId) :
    ({ c with trace := c.trace ++ [⟨s, []⟩] } : MixedClaim F).discrepancy T logT S =
      c.discrepancy T logT S := by
  simp [MixedClaim.discrepancy, MixedClaim.traceSum, Omega.eval, RecordTable.push, pair]

/-- Splitting one term's tensors into two terms of the same source preserves the trace total.
Rust splits a long weight this way at `maxTerms`. -/
theorem MixedClaim.traceSum_split (T : RecordTable) (logT : ℕ) (S : SourceId → Weight F)
    (pre post : List (Term F)) (s : SourceId) (ω₁ ω₂ : Omega F) (value : F)
    (committed : List (CommittedClaim F)) :
    MixedClaim.traceSum T logT S ⟨pre ++ ⟨s, ω₁⟩ :: ⟨s, ω₂⟩ :: post, value, committed⟩ =
      MixedClaim.traceSum T logT S ⟨pre ++ ⟨s, ω₁ ++ ω₂⟩ :: post, value, committed⟩ := by
  simp [MixedClaim.traceSum, Omega.eval_append, RecordTable.push_add, pair_add, add_assoc]

/-- The six low bits select a word bit and the last bit selects its lane. -/
private theorem cubeWeight_lane (theta : Fin 7 → F) {lane b : ℕ} (hl : lane < 2) (hb : b < 64) :
    Records.PublicTiles.cubeWeight theta (64 * lane + b) =
      laneWeight theta lane *
        Records.PublicTiles.cubeWeight (fun j : Fin 6 => theta j.castSucc) b := by
  change b < 2 ^ 6 at hb
  unfold Records.PublicTiles.cubeWeight
  rw [Fin.prod_univ_castSucc, mul_comm]
  congr 1
  · have high : (64 * lane + b).testBit 6 = decide (lane = 1) := by
      rw [Nat.testBit_eq_decide_div_mod_eq, decide_eq_decide]
      change (64 * lane + b) / 64 % 2 = 1 ↔ lane = 1
      omega
    simp only [Fin.val_last, high, decide_eq_true_eq, laneWeight]
    rfl
  · refine Finset.prod_congr rfl fun j _ => ?_
    have low : (64 * lane + b).testBit j.val = b.testBit j.val := by
      exact (Nat.testBit_two_pow_mul_add lane hb j.val).trans (ite_eq_left j.isLt)
    simp only [Fin.val_castSucc, low]

/-- Enumerate the committed columns in lane order. -/
private theorem sum_lanes (f : ℕ → F) :
    ∑ k ∈ Finset.range 128, f k =
      ∑ lane ∈ Finset.range 2, ∑ b ∈ Finset.range 64, f (64 * lane + b) := by
  rw [Finset.sum_range_succ _ 1, Finset.sum_range_one]
  simpa only [Nat.mul_zero, Nat.zero_add, Nat.mul_one] using Finset.sum_range_add f 64 64

/-- The store increment read splits its 128 columns into two lanes of 64 bits. Column
`64 * lane + b` has weight `laneWeight θ lane` times the equality weight of `b` at the low six
coordinates. -/
theorem deltaRead_eval (view capacity : ℕ) (record : ℕ → F) (theta : Fin 7 → F)
    (C : Committed F) :
    (deltaRead view capacity record theta).eval C =
      ∑ i ∈ Finset.range capacity, record i *
        ∑ lane ∈ Finset.range 2, laneWeight theta lane *
          ∑ b ∈ Finset.range 64,
            Records.PublicTiles.cubeWeight (fun j : Fin 6 => theta j.castSucc) b *
              C view i (64 * lane + b) := by
  simp only [TensorRead.eval, deltaRead]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [sum_lanes, Finset.mul_sum]
  refine Finset.sum_congr rfl fun lane hl => ?_
  rw [Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun b hb => ?_
  rw [cubeWeight_lane theta (Finset.mem_range.mp hl) (Finset.mem_range.mp hb)]
  simp only [mul_assoc]

end BinaryJoltQed.Piop.VirtualOperands
