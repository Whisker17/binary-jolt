import BinaryJoltQed.Exec.RouterFolds

/-!
# Marginalization for public program counters

A row function that uses only bits below `j` can factor out row bit `j` from its
multilinear extension. The resulting scalar is coordinate `j` of the evaluation
point, which is zero when the row indices have no bit `j`.
-/

namespace BinaryJoltQed.Exec

open Protocol

private theorem sum_eqN_bit_zero {F : Type} [Field F] [CharP F 2]
    (p : Nat → F) (j d : Nat) (a : F) :
    (∑ r ∈ Finset.range (2 ^ (1 + d)), eqN p j (1 + d) r *
      (Tables.ofBool (r.testBit 0) * a)) =
    p j * ∑ r ∈ Finset.range (2 ^ (1 + d)), eqN p j (1 + d) r * a := by
  rw [sum_eqN_split p j 1 d (fun r => Tables.ofBool (r.testBit 0) * a),
    sum_eqN_split p j 1 d (fun _ => a), Finset.mul_sum]
  refine Finset.sum_congr rfl fun r _ => ?_
  have h11 : (1 : F) + 1 = 0 := CharTwo.add_self_eq_zero 1
  have hhigh : 1 + p j + 1 = p j := by linear_combination h11
  have hsum : 1 + p j + p j = 1 := by simp [add_assoc, CharTwo.add_self_eq_zero]
  have hw (i : Nat) : eqN p j 1 i = 1 + p j + if i.testBit 0 then 1 else 0 := by
    simp [eqN]
  simp [Finset.sum_range_succ, hw, Tables.ofBool, hhigh]
  linear_combination -eqN p (j + 1) d r * p j * a * hsum

/-- The weight of row bit `j` factors out of the multilinear extension of a
row function that depends only on the lower `j` bits. -/
theorem mleAt_testBit_mul_mod {F : Type} [Field F] [CharP F 2] {n : Nat}
    (u : Fin n → F) (j : Nat) (f : Nat → F) :
    EvalContext.mleAt u (fun k => Tables.ofBool (k.val.testBit j) * f (k.val % 2 ^ j)) =
      EvalContext.coord u j * EvalContext.mleAt u (fun k => f (k.val % 2 ^ j)) := by
  by_cases hj : j < n
  · let p := EvalContext.coord u
    let d := n - (j + 1)
    have hp (i : Fin n) : p (0 + i.val) = u i := by simp [p, EvalContext.coord, i.isLt]
    have hd : j + (1 + d) = n := by dsimp [d]; omega
    have hsplit (G : Nat → F) : (∑ k ∈ Finset.range (2 ^ n), eqN p 0 n k * G k) =
        ∑ r ∈ Finset.range (2 ^ (1 + d)), eqN p j (1 + d) r *
          ∑ v ∈ Finset.range (2 ^ j), eqN p 0 j v * G (v + 2 ^ j * r) := by
      simpa only [hd, zero_add] using sum_eqN_split p 0 j (1 + d) G
    let a := ∑ v ∈ Finset.range (2 ^ j), eqN p 0 j v * f v
    rw [mleAt_eqN u p 0 hp _ (fun k => Tables.ofBool (k.testBit j) * f (k % 2 ^ j))
        (fun _ => rfl),
      mleAt_eqN u p 0 hp _ (fun k => f (k % 2 ^ j)) (fun _ => rfl), hsplit, hsplit]
    have hm (r : Nat) :
        (∑ v ∈ Finset.range (2 ^ j), eqN p 0 j v * f ((v + 2 ^ j * r) % 2 ^ j)) = a := by
      refine Finset.sum_congr rfl fun v hv => ?_
      simp [Nat.mod_eq_of_lt (Finset.mem_range.mp hv)]
    conv_rhs => simp only [hm]
    rw [← sum_eqN_bit_zero]
    refine Finset.sum_congr rfl fun r _ => ?_
    congr 1
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun v hv => ?_
    have hv' := Finset.mem_range.mp hv
    have hb : (v + 2 ^ j * r).testBit j = r.testBit 0 := by
      rw [add_comm, Nat.testBit_two_pow_mul_add _ hv']
      simp
    rw [hb, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hv']
    ring
  · have hb (k : Fin (2 ^ n)) : k.val.testBit j = false :=
      Nat.testBit_lt_two_pow (lt_of_lt_of_le k.isLt (Nat.pow_le_pow_right (by decide) (by omega)))
    simp [EvalContext.coord, hj, EvalContext.mleAt, hb, Tables.ofBool]

end BinaryJoltQed.Exec
