import BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse.Cube

/-!
# Auxiliary, sign-extension and decoder sums

Summing over the Boolean cube gives the auxiliary and decoder claims. The sign test compares
each upper bit with the sign bit.
-/

namespace BinaryJoltQed.Piop.Integer.Records.SparseProof

/-- Interchanging the coefficient sum with the table sum gives the auxiliary claim. -/
theorem auxiliary_sum : AuxiliaryMemberClaimHolds := by
  intro a table values honest gamma
  change (∑ x : Fin (2 ^ a.variableCount),
    (∑ c, gamma c * multilinearAt (vertex a.variableCount x) (fun s => a.weight c s)) *
      multilinearAt (vertex a.variableCount x) (fun s => table s)) = ∑ c, gamma c * values c
  simp only [Finset.sum_mul, mul_assoc]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro c _
  rw [honest c, Finset.sum_range, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [vertex_table (a.weight c) i.isLt, vertex_table table i.isLt]

/-- The arithmetic shift fills exactly the bits above the sign bit. -/
private theorem extension_bits (s : ℕ) (hs : s < 64) (d : Rv64i.Word) :
    SignExtended s d ↔ ∀ b < 64, s < b → d.getLsbD b = d.getLsbD s := by
  have read (b : ℕ) (hb : b < 64) :
      ((d <<< (63 - s)).sshiftRight (63 - s)).getLsbD b =
        if s < b then d.getLsbD s else d.getLsbD b := by
    rw [BitVec.getLsbD_sshiftRight]
    by_cases above : s < b
    · simp [above, show ¬63 < 63 - s by omega, show ¬64 ≤ b by omega, show ¬63 - s + b < 64 by omega,
        BitVec.msb_eq_getLsbD_last, BitVec.getLsbD_eq_getElem hs, show 63 - (63 - s) = s by omega]
    · simp [above, hb, show ¬64 ≤ b by omega, show 63 - s + b < 64 by omega,
        show ¬63 - s + b < 63 - s by omega]
  constructor
  · intro h b hb above
    have eq := read b hb
    rw [show (d <<< (63 - s)).sshiftRight (63 - s) = d from h, ite_eq_left above] at eq
    exact eq
  · intro h
    apply BitVec.eq_of_getLsbD_eq
    intro b hb
    rw [read b hb]
    split
    · exact (h b hb ‹_›).symm
    · rfl

/-- Testing at all Boolean pairs isolates every upper destination bit. -/
theorem sign_test : SignExtensionClaimIff := by
  intro s hs n records
  let upper := (Finset.range 64).filter (s < ·)
  let diff := fun i b => boolField ((records i).rd.getLsbD b) +
    boolField ((records i).rd.getLsbD s)
  change _ ↔ ∀ tau xi, multilinearAt (count := n) tau (fun i =>
    ∑ b ∈ upper, cubeWeight (count := 6) xi b * diff i b) = 0
  constructor
  · intro valid tau xi
    apply Finset.sum_eq_zero
    intro i _
    apply mul_eq_zero_of_right
    apply Finset.sum_eq_zero
    intro b hb
    obtain ⟨hb, above⟩ := Finset.mem_filter.mp hb
    exact mul_eq_zero_of_right _ ((bits_eq _ _).mpr
      ((extension_bits s hs _).mp (valid i i.isLt) b (Finset.mem_range.mp hb) above))
  · intro zero i hi
    apply (extension_bits s hs _).mpr
    intro b hb above
    have test := zero (vertex n i) (vertex 6 b)
    have row := vertex_table (fun j => ∑ k ∈ upper, cubeWeight (vertex 6 b) k * diff j k) hi
    have column := select_sum (n := 6) (s := upper) (i := b)
      (Finset.mem_filter.mpr ⟨Finset.mem_range.mpr hb, above⟩)
      (fun _ h => Finset.mem_range.mp (Finset.mem_filter.mp h).1) (diff i)
    exact (bits_eq _ _).mp (column.symm.trans (row.symm.trans test))

/-- The decoder's position selector leaves one column of the kernel for each record. -/
private theorem decoder_axes (op : MOpcode) (n : ℕ) (r : ℕ → MRecord)
    (ps : List (DecoderPiece × SparseField × SparseField)) :
    cubeSum (decoderMember op n r ps).summand =
      ∑ i ∈ Finset.range (2 ^ n), ∑ t ∈ Finset.range op.width,
        decoderKernel op (ps.map fun p => (p.1, p.2.1)) i t (r i).position *
          boolField ((truncate op.width (r i).advice.toNat).testBit t) := by
  let d := decoderBitVariables op
  let kernel := decoderKernel op (ps.map fun p => (p.1, p.2.1))
  let value := fun i k t => kernel i t k * boolField ((truncate op.width (r i).advice.toNat).testBit t)
  refine (axes_sum d n _ (fun i k t => value i k t * (if k = (r i).position.val then 1 else 0)) ?_).trans ?_
  · intro x i k t hi hk ht recPt posPt bitPt both
    have fit : t + 2 ^ d * k < 2 ^ (d + 6) := by
      rw [pow_add]
      exact (Nat.add_lt_add_right ht _).trans_le (by
        rw [add_comm, ← Nat.mul_succ]
        exact Nat.mul_le_mul_left _ hk)
    have lo : k % 8 < 2 ^ 3 := by omega
    have high : k / 8 < 2 ^ 3 := by omega
    unfold d at *
    simp only [decoderMember, recPt, posPt, bitPt, both, (vertex_digits k).1,
      (vertex_digits k).2, vertex_joint hi fit, vertex_joint hi ht, vertex_joint hi lo,
      vertex_joint hi high, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt ht,
      Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt ht, zero_add]
    rw [mul_assoc (_ * _), digit_product]
  · refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_eq_single_of_mem (r i).position.val (Finset.mem_range.mpr (r i).position.isLt)]
    · simp [value, kernel, d, bit_width]
    · intro k _ ne
      simp [ne]

/-- Moving the bit index past the split position yields the quotient bits. -/
private theorem quotient_sum {w k a : ℕ} (hk : k < w) (ha : a < 2 ^ w) (f : ℕ → SparseField) :
    (∑ t ∈ Finset.range w, (if k ≤ t then f (t - k) else 0) * boolField (a.testBit t)) =
    ∑ t ∈ Finset.range w, f t * boolField ((a / 2 ^ k).testBit t) := by
  conv_lhs => rw [← Nat.add_sub_of_le hk.le, Finset.sum_range_add]
  rw [Finset.sum_eq_zero (s := Finset.range k), zero_add]
  · refine Eq.trans ?_ (Finset.sum_subset (Finset.range_mono (Nat.sub_le w k))
      (f := fun t => f t * boolField ((a / 2 ^ k).testBit t)) ?_)
    · apply Finset.sum_congr rfl
      intro t _
      simp [Nat.testBit_div_two_pow, Nat.add_comm]
    · intro t ht outside
      rw [Finset.mem_range] at ht outside
      rw [Nat.testBit_div_two_pow, Nat.testBit_lt_two_pow
        (ha.trans_le (Nat.pow_le_pow_right (by decide) (by omega)))]
      simp [boolField]
  · intro t ht
    simp [not_le.mpr (Finset.mem_range.mp ht)]

/-- One piece contributes on just its side of the split, or nowhere for an invalid position. -/
private def contribution (op : MOpcode) (p : DecoderPiece) (i k t : ℕ) : SparseField :=
  if k < op.width then match p.part with
    | .quotient => if k ≤ t then p.weight i (t - k) else 0
    | .gap => if k ≤ t then 0 else p.weight i t
  else 0

/-- The two kernel branches collect the corresponding linear contributions. -/
private theorem kernel_cons (op : MOpcode) (p : DecoderPiece) (c : SparseField)
    (ps : List (DecoderPiece × SparseField)) (i t k : ℕ) :
    decoderKernel op ((p, c) :: ps) i t k =
      c * contribution op p i k t + decoderKernel op ps i t k := by
  cases hp : p.part <;> by_cases h : k < op.width <;> by_cases le : k ≤ t <;>
    simp [decoderKernel, contribution, hp, h, le]

/-- Summing a piece's contribution reads its part of the packed word. -/
private theorem piece_sum (op : MOpcode) (p : DecoderPiece) (i : ℕ) (r : MRecord) :
    (∑ t ∈ Finset.range op.width, contribution op p i r.position t *
      boolField ((truncate op.width r.advice.toNat).testBit t)) =
    ∑ t ∈ Finset.range op.width, p.weight i t * boolField
      ((match p.part with
        | .quotient => (splitPacked op.width r.advice.toNat r.position).1
        | .gap => (splitPacked op.width r.advice.toNat r.position).2).testBit t) := by
  by_cases valid : r.position.val < op.width
  · cases hp : p.part
    · simpa only [contribution, splitPacked, truncate, hp, ite_eq_left valid, ite_eq_right (not_le.mpr valid)] using
        quotient_sum valid (Nat.mod_lt r.advice.toNat (Nat.two_pow_pos op.width)) (p.weight i)
    · apply Finset.sum_congr rfl
      intro t _
      by_cases le : r.position.val ≤ t <;>
        simp [contribution, hp, valid, splitPacked, not_le.mpr valid, le,
          show (t < r.position.val) = (¬r.position.val ≤ t) by simp, boolField]
  · cases hp : p.part <;> simp [contribution, splitPacked, valid, le_of_not_gt valid, boolField]

/-- Linearity in the pieces computes the full decoder sum independently of reported values. -/
theorem decoder_sum : DecoderMemberCubeSum := by
  intro op _ n records pieces matchOp
  clear matchOp
  rw [decoder_axes]
  induction pieces with
  | nil => simp [decoderKernel]
  | cons p ps ih =>
    simp only [List.map_cons, List.sum_cons, kernel_cons, add_mul, mul_assoc,
      Finset.sum_add_distrib, ← Finset.mul_sum]
    rw [ih, decoderProjection]
    apply congrArg (· + _)
    apply congrArg (_ * ·)
    exact Finset.sum_congr rfl fun i _ => piece_sum op p.1 i (records i)

end BinaryJoltQed.Piop.Integer.Records.SparseProof
