import BinaryJoltQed.Piop.Integer.Proofs.Front.Cube

/-! # Honest sums and their compressed round polynomials

The record and bit claims are weighted sums over the remaining cube. Their next values
are quadratics whose coefficients agree with the honest word encodings.
-/

namespace BinaryJoltQed.Piop.Integer.Front

open Finset

variable {s : IntegerSystem} {q j : ℕ}

/-- The true record claim after removing all bound equality factors. -/
def recordSum (b : s.Bits) (x : RecordRoundState s q j) : ZMod q :=
  remaining (fun k bit => if bit then x.recordPoint k else 1 - x.recordPoint k)
    (s.constraintAt q b x.equationWeight) x.challenges

/-- The true bit claim after the first `j` challenges. -/
def bitSum (b : s.Bits) (x : BitRoundState s q j) : ZMod q :=
  remaining (fun _ _ => 1)
    (fun p => queryWeightAt s x p * multilinearAt p (s.bitTable q b)) x.challenges

/-- Initially the record claim is an extension of the weighted modular residuals. -/
theorem record_start (b : s.Bits) (x : RecordRoundState s q 0) :
    recordSum b x = multilinearAt x.recordPoint fun a =>
      ∑ e, x.equationWeight e * (s.residual b e a : ZMod q) := by
  rw [recordSum, start]
  simp only [multilinearAt, cubeWeight]
  refine sum_congr rfl fun a _ => ?_
  congr 1
  simp only [IntegerSystem.constraintAt, IntegerSystem.formAt, at_vertex, IntegerSystem.residual,
    Int.cast_sub, Int.cast_mul]

/-- Subtracting the interpolated constant leaves the linear part of each form. -/
private theorem linear_part (b : s.Bits) (p : Fin s.logRecords → ZMod q)
    (e : Fin s.equationCount) (side : FormSide) :
    s.formAt q b e side p - s.formConstantAt q e side p =
      ∑ a, (multilinearAt p fun i => ((s.form e side i).coefficient a : ZMod q)) *
        s.bitTable q b a := by
  simp only [IntegerSystem.formAt, IntegerSystem.formConstantAt, multilinearAt, ← sum_sub_distrib,
    ← mul_sub, AffineForm.eval, Int.cast_add, add_sub_cancel_left, Int.cast_sum, Int.cast_mul,
    Int.cast_ite, Int.cast_one, Int.cast_zero, mul_sum, sum_mul, mul_assoc, IntegerSystem.bitTable]
  exact sum_comm

/-- The inner sum starts at the batch of the actual form values. -/
theorem bit_start (b : s.Bits) (x : BitRoundState s q 0) :
    bitSum b x = batchedQueryClaim s x.recordPoint x.claimWeight
      (fun e side => s.formAt q b e side x.recordPoint) := by
  rw [bitSum, start]
  simp only [queryWeightAt, at_vertex, prod_const_one, one_mul, IntegerSystem.queryWeight,
    batchedQueryClaim, linear_part, sum_mul, mul_sum, mul_assoc]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_comm

/-- The last record claim is just the batched constraint. -/
theorem record_finish (b : s.Bits) (x : RecordRoundState s q s.logRecords) :
    recordSum b x = s.constraintAt q b x.equationWeight x.challenges := finish _ _ _

/-- The last bit claim is the product checked against the final word. -/
theorem bit_finish (b : s.Bits) (x : BitRoundState s q s.logBits) :
    bitSum b x = queryWeightAt s x x.challenges *
      multilinearAt x.challenges (s.bitTable q b) := finish _ _ _

/-- Record cofactor with the coordinate of this round fixed to `t`. -/
def recordAt (b : s.Bits) (x : RecordRoundState s q j) (t : ZMod q) : ZMod q :=
  remaining (fun k bit => if bit then x.recordPoint k else 1 - x.recordPoint k)
    (s.constraintAt q b x.equationWeight) (Fin.snoc x.challenges t)

/-- Inner product with the coordinate of this round fixed to `t`. -/
def bitAt (b : s.Bits) (x : BitRoundState s q j) (t : ZMod q) : ZMod q :=
  remaining (fun _ _ => 1)
    (fun p => queryWeightAt s x p * multilinearAt p (s.bitTable q b)) (Fin.snoc x.challenges t)

/-- The cofactor's linear and quadratic terms are the ones sent by the prover. -/
private theorem record_expand (b : s.Bits) (i : Fin s.logRecords)
    (x : RecordRoundState s q i) (t : ZMod q) :
    recordAt b x t = recordAt b x 0 + (recordRoundCoefficients s b x).1 * t +
      (recordRoundCoefficients s b x).2 * t ^ 2 := by
  simp only [recordAt, step i, recordRoundCoefficients, tailWeight, IntegerSystem.constraintAt,
    sum_mul, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun a _ => sum_congr rfl fun e _ => ?_
  have affine (side : FormSide) : recordSideAt s b x e side t a =
      recordSideAt s b x e side 0 a +
        (recordSideAt s b x e side 1 a - recordSideAt s b x e side 0 a) * t :=
    round_affine i x.challenges a _ t
  unfold recordSideAt at affine ⊢
  simp only [affine]
  ring

/-- Factoring out the equality coordinate recovers the constant without division. -/
theorem record_poly (b : s.Bits) (i : Fin s.logRecords)
    (x : RecordRoundState s q i) (t : ZMod q) :
    let c := recordRoundCoefficients s b x
    recordAt b x t = recordSum b x - x.recordPoint i * (c.1 + c.2) + c.1 * t + c.2 * t ^ 2 := by
  have ends : recordSum b x = (1 - x.recordPoint i) * recordAt b x 0 +
      x.recordPoint i * recordAt b x 1 :=
    endpoints i (fun k bit => if bit then x.recordPoint k else 1 - x.recordPoint k)
      (s.constraintAt q b x.equationWeight) x.challenges
  rw [record_expand b i x 1] at ends
  dsimp only
  rw [record_expand b i, ends]
  ring

/-- The Boolean endpoint sum recovers the missing linear coefficient. -/
theorem bit_poly (b : s.Bits) (i : Fin s.logBits)
    (x : BitRoundState s q i) (t : ZMod q) :
    let c := bitRoundCoefficients s b x
    bitAt b x t = c.1 + (bitSum b x - 2 * c.1 - c.2) * t + c.2 * t ^ 2 := by
  have ends : bitSum b x = 1 * bitAt b x 0 + 1 * bitAt b x 1 :=
    endpoints i (fun _ _ => 1)
      (fun p => queryWeightAt s x p * multilinearAt p (s.bitTable q b)) x.challenges
  simp only [ends, bitRoundCoefficients, bitAt, step i, ite_self, prod_const_one, one_mul, mul_sum,
    sum_mul, ← sum_sub_distrib, ← sum_add_distrib, queryWeightAt]
  refine sum_congr rfl fun a _ => ?_
  rw [round_affine i _ _ _ t, round_affine i _ _ (s.bitTable q b) t]
  ring

/-- A positive modulus that fits in a word permits canonical encoding of every residue. -/
theorem decode_encode (pos : 0 < q) (fits : q < 2 ^ 128) (a : ZMod q) :
    decodeWord q (encodeResidue q a) = some a := by
  let : NeZero q := ⟨pos.ne'⟩
  have lt := ZMod.val_lt a
  have val : (encodeResidue q a).val = a.val := Nat.mod_eq_of_lt (lt.trans fits)
  rw [decodeWord, val, ite_eq_left lt, ZMod.natCast_zmod_val]

end BinaryJoltQed.Piop.Integer.Front
