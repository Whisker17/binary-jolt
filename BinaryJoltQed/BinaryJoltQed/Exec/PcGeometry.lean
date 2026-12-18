import BinaryJoltQed.Exec.SparseIo
import BinaryJoltQed.Exec.Routers
import BinaryJoltQed.Exec.PcMarginal

/-!
# The bytecode PC at an address point

The address of row `k` is the base plus `4 * k` modulo the word size. Its two low
bits are constant. At each higher bit the incoming carry depends only on lower
address coordinates, so its product with the current coordinate gives the
multilinear extension of their Boolean product. This is the carry recurrence of
`crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::geometry`.
-/

namespace BinaryJoltQed.Exec

open Protocol Tables

variable {F : Type} [CommRing F]

/-- Accumulate the weighted sum of the low `n` PC bits and the carry into bit `n`.
Each bit takes one call to `weight` and a constant number of field operations.
The recurrence takes $O(n)$ time and $O(n)$ stack space beyond the callbacks.
The caller uses `n = 64`. -/
private def pcPrefix (weight : Nat → F) (aBc : Array F) (base : BitVec 64) :
    Nat → F × F
  | 0 => (0, 0)
  | j + 1 =>
    let (value, carry) := pcPrefix weight aBc base j
    let x := if 2 ≤ j then aBc.getD (j - 2) 0 else 0
    let bit := base.getLsbD j
    let product := x * carry
    (value + weight j * (ofBool bit + x + carry),
      if bit then x + carry + product else product)

/-- Evaluate the weighted PC bits in 64 carry steps, with 64 calls to `weights`
and $O(1)$ auxiliary space beyond the calls for the fixed word size. Adding
four to `base` gives the fall-through PC. -/
def pcLift (weights : Fin 64 → F) (aBc : Array F) (base : BitVec 64) : F :=
  (pcPrefix (fun i => weights ⟨i % 64, Nat.mod_lt _ (by decide)⟩) aBc base 64).1

section Agreement

variable {K : Type} [Field K] [CharP K 2] {n : Nat} (u : Fin n → K)

private abbrev rowOffset (k : Nat) := BitVec.ofNat 64 (4 * k)

private theorem offset_bit (j k : Nat) (hj : j < 64) :
    (rowOffset k).getLsbD j = (decide (2 ≤ j) && k.testBit (j - 2)) := by
  simp only [rowOffset, BitVec.getLsbD_ofNat, hj, decide_true, Bool.true_and,
    show 4 = 2 ^ 2 by decide, Nat.testBit_two_pow_mul]

private theorem carry_mod (base : BitVec 64) (j k : Nat) (hj : j + 2 ≤ 64) :
    BitVec.carry (j + 2) base (rowOffset (k % 2 ^ j)) false =
      BitVec.carry (j + 2) base (rowOffset k) false := by
  have hd : 2 ^ (j + 2) ∣ 2 ^ 64 := pow_dvd_pow 2 hj
  simp only [BitVec.carry, rowOffset, BitVec.toNat_ofNat, Nat.mod_mod_of_dvd _ hd]
  simp only [show 2 ^ (j + 2) = 4 * 2 ^ j by rw [pow_add, Nat.mul_comm]; rfl,
    Nat.mul_mod_mul_left, Nat.mod_mod]

omit [CharP K 2] in
private theorem meanAdd (f g : Fin (2 ^ n) → K) :
    EvalContext.mleAt u (fun k => f k + g k) = EvalContext.mleAt u f + EvalContext.mleAt u g := by
  simp only [EvalContext.mleAt, mul_add, Finset.sum_add_distrib]

omit [CharP K 2] in
private theorem meanScale (c : K) (f : Fin (2 ^ n) → K) :
    EvalContext.mleAt u (fun k => c * f k) = c * EvalContext.mleAt u f := by
  simp only [EvalContext.mleAt, Finset.mul_sum, mul_left_comm]

private theorem meanConst (c : K) : EvalContext.mleAt u (fun _ => c) = c := by
  simpa only [mul_one, mleAt_one] using meanScale u c (fun _ => 1)

private theorem meanOffsetMul (j : Nat) (hj : j < 64) (f : Nat → K)
    (hf : ∀ k, f (k % 2 ^ (j - 2)) = f k) :
    EvalContext.mleAt u (fun k => ofBool ((rowOffset k.val).getLsbD j) * f k.val) =
      (if 2 ≤ j then (Array.ofFn u).getD (j - 2) 0 else 0) *
        EvalContext.mleAt u (fun k => f k.val) := by
  by_cases h : 2 ≤ j
  · simpa only [offset_bit _ _ hj, h, decide_true, Bool.true_and, ite_true, getD_ofFn_coord, hf]
      using mleAt_testBit_mul_mod u (j - 2) f
  · simp [offset_bit _ _ hj, h, ofBool, meanConst]

private theorem majorityValue (x y c : Bool) :
    (ofBool (Bool.atLeastTwo x y c) : K) =
      if x then ofBool y + ofBool c + ofBool y * ofBool c else ofBool y * ofBool c := by
  cases x <;> cases y <;> cases c <;> simp [Bool.atLeastTwo, ofBool, CharTwo.add_self_eq_zero]

private theorem pcPrefix_eq (w : Nat → K) (base : BitVec 64) (j : Nat) (hj : j ≤ 64) :
    pcPrefix w (Array.ofFn u) base j =
      (EvalContext.mleAt u fun k => ∑ i ∈ Finset.range j,
        w i * ofBool ((base + rowOffset k.val).getLsbD i),
       EvalContext.mleAt u fun k => ofBool (BitVec.carry j base (rowOffset k.val) false)) := by
  induction j with
  | zero => simp [pcPrefix, ofBool, meanConst]
  | succ j ih =>
    have hj' : j < 64 := by omega
    let c := fun k => (ofBool (BitVec.carry j base (rowOffset k) false) : K)
    have hxc := meanOffsetMul u j hj' c (by
      intro k
      by_cases h : 2 ≤ j
      · dsimp [c]
        have e : j - 2 + 2 = j := by omega
        simpa only [e] using congrArg (ofBool (R := K)) (carry_mod base (j - 2) k (by omega))
      · dsimp [c]
        interval_cases j <;> simp only [BitVec.carry_succ, BitVec.carry_zero,
          offset_bit _ _ (by decide : 0 < 64)]; rfl)
    have hx := meanOffsetMul u j hj' (fun _ => (1 : K)) (fun _ => rfl)
    simp only [mul_one, meanConst] at hx
    rw [pcPrefix, ih (by omega)]
    apply Prod.ext
    · simp only [Finset.sum_range_succ, meanAdd, meanScale,
        BitVec.getLsbD_add hj', ofBool_xor, meanConst, hx, add_assoc]
    · simp only [BitVec.carry_succ, majorityValue]
      split <;> simp only [meanAdd, hx, ← hxc, c]

/-- The carry recurrence gives the multilinear extension of the row-by-row
weighted PC, including word wraparound. -/
theorem pcLift_eq (weights : Fin 64 → K) (u : Fin n → K) (base : BitVec 64) :
    pcLift weights (Array.ofFn u) base =
      EvalContext.mleAt u (fun k => ∑ i : Fin 64, weights i *
        ofBool ((base + BitVec.ofNat 64 (4 * k.val)).getLsbD i.val)) := by
  rw [pcLift, pcPrefix_eq u _ _ _ (by decide)]
  apply congrArg (EvalContext.mleAt u)
  funext k
  rw [← Fin.sum_univ_eq_sum_range]
  apply Finset.sum_congr rfl
  intro i _
  simp [Nat.mod_eq_of_lt i.isLt]

end Agreement

end BinaryJoltQed.Exec
