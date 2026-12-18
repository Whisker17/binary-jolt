import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Generator
import Mathlib.LinearAlgebra.Lagrange
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Bridge
import BinaryJoltQed.Verifier.Commitment.Whir.Spec.Formulas

/-!
# Correctness of the WHIR bridge kernels

This module states that the three bridge kernels of `Commitment/Whir/Defs/Bridge.lean` compute
their formulas in `Commitment/Whir/Spec/Formulas.lean`. The partials match
`Transparent.claimedPartial`, the claim $\tau$ matches the transpose by raw bits, and the bridge
weight matches the sum over the Boolean cube.

The bridge weight needs the most work. Let $x$ be the field generator, the element whose word is
2, and let $\theta_i = x^{2^i}$ be its conjugates. The value $\varphi_\alpha(v)$ is a polynomial
in $\alpha$ of degree below 128 whose value at $x$ is $v$. Frobenius then gives
$\varphi_{\theta_i}(v) = v^{2^i}$. Summing over the Boolean cube gives
$\prod_l (1 + q_l + r_l^{2^i})$ at $\alpha = \theta_i$. The kernel keeps that product as the
shared factor times component $i$. The shared factor collects the pairs whose $r_l$ is 0 or 1,
and component $i$ collects the other pairs. The 128 conjugates are the distinct roots of the modulus $m$. Lagrange
interpolation at $\alpha$ therefore recovers the sum. The weights $1 / m'(\theta_i)$ become
products of the other values $m'(\theta_k)$, because their product over all $k$ is one.

## Main definitions

* `conjugate`: the conjugate $\theta_i = x^{2^i}$ of the field generator.
* `derivativeAt`: the derivative $m'(\theta_i) = \theta_i^6 + 1$ of the modulus.
* `lagrangeFactor`: the factor $e_k = (\alpha + \theta_k)\, m'(\theta_k)$ of the interpolation.

## Main results

* `partials_eq`, `tau_eq`, `bridgeWeight_eq`: each kernel computes its formula.
* `transpose_eq`: the transpose reads the raw bits of the partials.
* `phi_generator`, `phi_conjugate`, `bridgeSpec_conjugate`: the bridge formula at the conjugates.
* `derivativeAt_eq_prod`, `prod_derivativeAt`, `interpolate_conjugates`: interpolation over the
  conjugates.
* `BridgeWeight.absorb_component`, `BridgeWeight.absorbAll_component`,
  `BridgeWeight.finish_eq`: the kernel's components and its final sum.

The generic lemmas `foldl_invariant`, `append_bit` and `omitted_product_step` are candidates
for upstreaming to ArkLib.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- The conjugate $\theta_i = x^{2^i}$ of the field generator $x$, the element whose word is 2.
For $i < 128$ these are the 128 roots of the field modulus. `BridgeWeight.finish` reaches
$\theta_i$ by squaring $x$ a total of $i$ times. -/
def conjugate (i : Nat) : F128 := ofRaw 2 ^ 2 ^ i

/-- The derivative $m'(\theta_i)$ of the modulus $m(X) = X^{128} + X^7 + X^2 + X + 1$ at the
conjugate $\theta_i$. In characteristic 2 this derivative is $X^6 + 1$. -/
def derivativeAt (i : Nat) : F128 := conjugate i ^ 6 + 1

/-- The factor $e_k = (\alpha + \theta_k)\, m'(\theta_k)$ of the interpolation at $\alpha$ in
`BridgeWeight.finish`. -/
def lagrangeFactor (α : F128) (k : Nat) : F128 := (α + conjugate k) * derivativeAt k

/-- A finite left fold preserves an invariant indexed by the number of steps taken. -/
private theorem foldl_invariant {S : Type} {n : Nat} (step : S → Fin n → S) (start : S)
    (P : Nat → S → Prop) (base : P 0 start)
    (next : ∀ (i : Fin n) s, P i.val s → P (i.val + 1) (step s i)) :
    P n (Fin.foldl n step start) := by
  induction n with
  | zero => exact base
  | succ n ih =>
    rw [Fin.foldl_succ_last]
    exact next (Fin.last n) _ (ih _ fun i => next i.castSucc)

/-- The partials kernel computes the claimed partials $v_b + \rho_7 (v_b + v_{b+128})$ when the
request has exactly 256 column values. The verifier checks that length before it folds. -/
theorem partials_eq (columns : Array F128) (ρ₇ : F128) (hSize : columns.size = 256) :
    partials columns ρ₇ = partialsSpec columns ρ₇ := by
  ext b hb : 1
  have hlo : b < columns.size := by omega
  have hhi : b + 128 < columns.size := by omega
  simp only [partials, partialsSpec, Vector.getElem_ofFn, Transparent.claimedPartial,
    Array.getD_eq_getD_getElem?, getElem!_pos columns b hlo, getElem!_pos columns (b + 128) hhi]
  rw [getElem?_pos _ _ (by simp [hSize, hb]), Option.getD_some, Array.getElem_zipWith,
    Array.getElem_extract, Array.getElem_extract]
  simp only [zero_add, Nat.add_comm 128 b]

/-- Inserting a fresh high bit into a word agrees with adding its place value. -/
private theorem append_bit (word n : Nat) (hw : word < 2 ^ n) (b : Bool) :
    word ||| ((if b then 1 else 0) <<< n) = word + (if b then 2 ^ n else 0) := by
  cases b
  · simp
  · simp only [↓reduceIte, Nat.shiftLeft_eq, one_mul]
    symm
    apply Nat.sum_of_and_eq_zero_is_or
    apply Nat.eq_of_testBit_eq
    intro k
    by_cases hk : k = n
    · subst k
      simp [Nat.testBit_lt_two_pow hw]
    · simp [Ne.symm hk]

/-- Entry $j$ of the transpose is the transposed element `column`: bit $b$ of its word is bit
$j$ of the word of partial $s_b$. -/
theorem transpose_eq (slices : Vector F128 128) (j : Fin 128) :
    (transpose slices)[j] = column slices j.val := by
  let bit := fun b : Fin 128 => slices[b.val].toBitVec.getLsbD j.val
  let step := fun (word : Nat) (b : Fin 128) =>
    word ||| (slices[b.val].toBitVec.toNat >>> j.val % 2) <<< b.val
  let term := fun b : Fin 128 => if bit b then 2 ^ b.val else 0
  have invariant := foldl_invariant step 0
    (fun n w => w < 2 ^ n ∧ w = ∑ b : Fin 128, if b.val < n then term b else 0)
    (by simp) (by
      intro i w hw
      have digit : slices[i.val].toBitVec.toNat >>> j.val % 2 = if bit i then 1 else 0 := by
        simp only [bit, BitVec.getLsbD, Nat.shiftRight_eq_div_pow,
          Nat.testBit_eq_decide_div_mod_eq, decide_eq_true_eq]
        split <;> omega
      unfold step
      rw [digit, append_bit _ _ hw.1]
      constructor
      · rw [pow_succ]
        split <;> omega
      · rw [hw.2]
        change _ + term i = _
        have single : (∑ b : Fin 128, if b = i then term b else 0) = term i := by simp
        rw [← single, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun b _ => ?_
        by_cases h : b = i
        · subst b
          simp
        · have hne := mt Fin.ext h
          simp [h, show b.val < i.val + 1 ↔ b.val < i.val by omega])
  simp only [transpose, Fin.getElem_fin, Vector.getElem_ofFn, Vector.getElem_map, column]
  exact congrArg ofRaw (by simpa only [Fin.isLt, ↓reduceIte, step, term, bit] using invariant.2)

/-- The Horner evaluation of the bridge claim equals $\sum_{j < 128} \alpha^j t_j$ for all
partials and every challenge $\alpha$. -/
theorem tau_eq (slices : Vector F128 128) (α : F128) : tau slices α = tauSpec slices α := by
  let step := fun (v : F128) (i : Fin 127) => v * α + (transpose slices)[126 - i.val]
  let total := fun n => ∑ j ∈ Finset.range (n + 1), α ^ j * column slices (127 - n + j)
  have start : (transpose slices)[127] = total 0 := by
    simpa [total] using transpose_eq slices ⟨127, by decide⟩
  have loop := foldl_invariant step (transpose slices)[127] (fun n v => v = total n) start (by
    intro i v hv
    rw [hv]
    unfold step total
    rw [Finset.sum_range_succ' _ (i.val + 1), Finset.sum_mul,
      show (transpose slices)[126 - i.val] = column slices (126 - i.val) from
        transpose_eq slices ⟨126 - i.val, by omega⟩]
    simp only [pow_zero, one_mul, add_zero, show 127 - (i.val + 1) = 126 - i.val by omega]
    apply congrArg (· + column slices (126 - i.val))
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [show 126 - i.val + (j + 1) = 127 - i.val + j by omega, pow_succ, mul_right_comm])
  simpa only [tau, step, total, tauSpec, Nat.sub_self, zero_add] using loop

/-- CompPoly's quotient interpretation preserves concrete field operations. -/
private noncomputable def quotientMap : F128 →+* BF128Ghash.PolyQuot where
  toFun := BF128Ghash.toQuot
  map_one' := BF128Ghash.toQuot_one
  map_zero' := BF128Ghash.toQuot_zero
  map_add' := BF128Ghash.toQuot_add
  map_mul' := BF128Ghash.toQuot_mul

/-- The raw generator represents the indeterminate in the GHASH quotient. -/
private theorem quotient_generator :
    quotientMap (ofRaw 2) = AdjoinRoot.mk BF128Ghash.ghashPoly Polynomial.X := by
  change AdjoinRoot.mk _ (BinaryField.toPoly (1 <<< 1 : BitVec 128)) = _
  rw [BinaryField.toPoly_one_shiftLeft 1 (by decide), pow_one]

/-- At the field generator $x$, the map $\varphi$ returns its argument. The word of $v$ holds
the coefficients of $v$ in the basis of powers of $x$. -/
theorem phi_generator (v : F128) : phi (ofRaw 2) v = v := by
  apply (show Function.Injective quotientMap from BF128Ghash.toQuot_injective)
  unfold phi
  rw [← Fin.sum_univ_eq_sum_range, map_sum]
  change _ = AdjoinRoot.mk _ (BinaryField.toPoly v.toBitVec)
  rw [BinaryField.toPoly, map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [apply_ite quotientMap, map_pow, quotient_generator, map_zero,
    apply_ite (AdjoinRoot.mk _), map_pow, map_zero]
  rfl

/-- At the conjugate $\theta_i$, the map $\varphi$ is the Frobenius power $v \mapsto v^{2^i}$.
The coefficients of $\varphi$ are bits, which Frobenius fixes. -/
theorem phi_conjugate (i : Nat) (v : F128) : phi (conjugate i) v = v ^ 2 ^ i := by
  have h := congrArg (iterateFrobenius F128 2 i) (phi_generator v)
  simp only [phi, map_sum, apply_ite (iterateFrobenius F128 2 i), map_pow, map_zero,
    iterateFrobenius_def] at h
  exact h

/-- Splitting the cube at its top bit adds one factor to the product of conjugate weights. -/
private theorem cube_sum (r q : Array F128) (i n : Nat) :
    (∑ z ∈ Finset.range (2 ^ n), Exec.eqPrefix q n z * Exec.eqPrefix r n z ^ 2 ^ i) =
      ∏ l ∈ Finset.range n, (1 + q[l]! + r[l]! ^ 2 ^ i) := by
  induction n with
  | zero => simp [Exec.eqPrefix]
  | succ n ih =>
    rw [pow_succ, mul_two, Finset.sum_range_add, Finset.prod_range_succ, ← ih,
      Finset.sum_mul, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun z hz => ?_
    have bound := Finset.mem_range.mp hz
    rw [Exec.eqPrefix_low _ _ _ bound, Exec.eqPrefix_low _ _ _ bound,
      Nat.add_comm (2 ^ n) z, Exec.eqPrefix_high _ _ _ bound, Exec.eqPrefix_high _ _ _ bound,
      mul_pow, mul_pow, add_pow_char_pow _ _ 2 i, one_pow]
    have cancel (a b : F128) : (1 + a) * (1 + b) + a * b = 1 + a + b := by
      rw [mul_add, mul_one, add_mul, one_mul, add_assoc (1 + a), add_assoc b, CharTwo.add_self_eq_zero, add_zero]
    rw [← cancel q[n]! (r[n]! ^ 2 ^ i)]
    ring

/-- At the conjugate $\theta_i$, the bridge formula is the product of $1 + q_l + r_l^{2^i}$ over
the coordinate pairs. The sum over the Boolean cube splits into one factor per coordinate. The
proof needs the two points to have the same length. -/
theorem bridgeSpec_conjugate (tablePoint finalPoint : Array F128) (i : Nat)
    (hSize : tablePoint.size = finalPoint.size) :
    bridgeSpec tablePoint finalPoint (conjugate i) =
      ((tablePoint.toList.zip finalPoint.toList).map fun (r, q) => 1 + q + r ^ 2 ^ i).prod := by
  unfold bridgeSpec
  simp_rw [phi_conjugate]
  rw [cube_sum, ← Fin.prod_univ_eq_prod_range, ← List.prod_ofFn]
  congr 1
  apply List.ext_getElem
  · simp [hSize]
  intro l hl hr
  have hq : l < finalPoint.size := by simpa using hl
  have ht : l < tablePoint.size := hSize.symm ▸ hq
  simp [List.getElem_zip, getElem!_pos tablePoint l ht]

/-- The first 128 powers of Frobenius give distinct exponents modulo the generator order. -/
private theorem conjugate_inj : Set.InjOn conjugate (Finset.range 128) := by
  have order : orderOf (ofRaw 2) = 2 ^ 128 - 1 := Piop.Integer.ghash_order
  have finite := orderOf_pos_iff.mp (show 0 < orderOf (ofRaw 2) by rw [order]; decide)
  have bound (i : Nat) (hi : i ∈ Finset.range 128) : 2 ^ i < orderOf (ofRaw 2) := by
    rw [order]
    exact lt_of_le_of_lt (Nat.pow_le_pow_right (by decide : 0 < 2)
      (show i ≤ 127 from Nat.le_of_lt_succ (Finset.mem_range.mp hi))) (by decide)
  intro i hi j hj he
  have same := finite.pow_eq_pow_iff_modEq.mp he
  exact Nat.pow_right_injective (by decide : 2 ≤ 2)
    (same.eq_of_lt_of_lt (bound i hi) (bound j hj))

/-- The concrete generator satisfies the defining GHASH relation. -/
private theorem generator_root :
    ofRaw 2 ^ 128 + ofRaw 2 ^ 7 + ofRaw 2 ^ 2 + ofRaw 2 + 1 = 0 := by
  apply (show Function.Injective quotientMap from BF128Ghash.toQuot_injective)
  simp only [map_add, map_pow, quotient_generator, map_one, map_zero]
  exact BF128Ghash.root_satisfies_poly

open Polynomial in
/-- The monic modulus and the nodal polynomial agree at the 128 distinct conjugates. -/
private theorem modulus_eq_nodal :
    (X ^ 128 + (X ^ 7 + X ^ 2 + X + 1) : F128[X]) =
      Lagrange.nodal (Finset.range 128) conjugate := by
  have low : (X ^ 7 + X ^ 2 + X + 1 : F128[X]).degree < (X ^ 128 : F128[X]).degree := by
    refine lt_of_le_of_lt (degree_add_le _ _) (max_lt ?_ ?_)
    · refine lt_of_le_of_lt (degree_add_le _ _) (max_lt ?_ ?_)
      · refine lt_of_le_of_lt (degree_add_le _ _) (max_lt ?_ ?_) <;> norm_num
      · simp
    · simp
  apply eq_of_degree_le_of_eval_index_eq _ conjugate_inj
  · simp [degree_add_eq_left_of_degree_lt low]
  · simp [degree_add_eq_left_of_degree_lt low]
  · rw [leadingCoeff_add_of_degree_lt' low, monic_X_pow, Lagrange.nodal_monic]
  · intro i hi
    rw [Lagrange.eval_nodal_at_node hi]
    have root := congrArg (iterateFrobenius F128 2 i) generator_root
    simp only [map_add, map_pow, map_one, map_zero, iterateFrobenius_def] at root
    simpa only [eval_add, eval_pow, eval_X, eval_one, conjugate, add_assoc] using root

open Polynomial in
/-- The derivative of the modulus at the root $\theta_i$ is the product of the differences to
the other 127 roots. The modulus is the product of $X + \theta_k$ over the 128 conjugates. -/
theorem derivativeAt_eq_prod (i : Nat) (hi : i < 128) :
    derivativeAt i = ∏ k ∈ (Finset.range 128).erase i, (conjugate i + conjugate k) := by
  have node := Lagrange.eval_nodal_derivative_eval_node_eq (v := conjugate) (Finset.mem_range.mpr hi)
  rw [← modulus_eq_nodal, Lagrange.eval_nodal] at node
  have even : ((128 : Nat) : F128) = 0 := by
    rw [CharP.cast_eq_zero_iff F128 2]; decide
  have two : ((2 : Nat) : F128) = 0 := CharP.cast_eq_zero F128 2
  have odd : ((7 : Nat) : F128) = 1 := by
    rw [show (7 : Nat) = 6 + 1 from rfl, Nat.cast_add, Nat.cast_one,
      (CharP.cast_eq_zero_iff F128 2 6).mpr (by decide), zero_add]
  simpa only [map_add, derivative_X_pow, derivative_X, derivative_one, even, odd, two,
    map_zero, map_one, zero_mul, one_mul, zero_add, add_zero, eval_add, eval_pow, eval_X,
    eval_one, CharTwo.sub_eq_add, derivativeAt] using node

/-- Squaring advances one step in the Frobenius orbit. -/
private theorem conjugate_succ (i : Nat) : conjugate (i + 1) = conjugate i * conjugate i := by
  rw [conjugate, conjugate, pow_succ, pow_mul, pow_two]

/-- Squaring advances the derivative value to the next conjugate. -/
private theorem derivative_succ (i : Nat) :
    derivativeAt (i + 1) = derivativeAt i * derivativeAt i := by
  rw [derivativeAt, derivativeAt, conjugate_succ, mul_pow, ← pow_two (_ + 1),
    add_pow_char _ _ 2, one_pow, pow_two]

/-- The derivative of the modulus has norm one: the product of its values at the 128 roots is
1. -/
theorem prod_derivativeAt : ∏ k ∈ Finset.range 128, derivativeAt k = 1 := by
  let d := ∏ k ∈ Finset.range 128, derivativeAt k
  have nz : d ≠ 0 := by
    refine Finset.prod_ne_zero_iff.mpr fun i hi => ?_
    rw [derivativeAt_eq_prod i (Finset.mem_range.mp hi)]
    refine Finset.prod_ne_zero_iff.mpr fun j hj => ?_
    obtain ⟨hne, hm⟩ := Finset.mem_erase.mp hj
    rw [← CharTwo.sub_eq_add]
    exact sub_ne_zero.mpr (fun h => hne (conjugate_inj hm hi h.symm))
  have cycle : conjugate 128 = conjugate 0 := by
    apply (show Function.Injective quotientMap from BF128Ghash.toQuot_injective)
    rw [conjugate, conjugate, pow_zero, pow_one, map_pow]
    exact BF128Ghash.toQuot_pow_card _
  have fixed : d * d = d := by
    unfold d
    rw [← Finset.prod_mul_distrib]
    simp_rw [← derivative_succ]
    have shift := Finset.prod_range_succ' derivativeAt 128
    rw [Finset.prod_range_succ, show derivativeAt 128 = derivativeAt 0 by
      rw [derivativeAt, derivativeAt, cycle]] at shift
    have first : derivativeAt 0 ≠ 0 :=
      (Finset.prod_ne_zero_iff.mp nz) 0 (by simp)
    exact mul_right_cancel₀ first shift.symm
  exact mul_left_cancel₀ nz (fixed.trans (mul_one d).symm)

/-- The product in the kernel evaluates a Lagrange basis polynomial even at a node. -/
private theorem eval_basis (α : F128) {i : Nat} (hi : i ∈ Finset.range 128) :
    (Lagrange.basis (Finset.range 128) conjugate i).eval α =
      ∏ k ∈ (Finset.range 128).erase i, lagrangeFactor α k := by
  have inv : (derivativeAt i)⁻¹ = ∏ k ∈ (Finset.range 128).erase i, derivativeAt k :=
    inv_eq_of_mul_eq_one_right ((Finset.mul_prod_erase _ _ hi).trans prod_derivativeAt)
  rw [derivativeAt_eq_prod i (Finset.mem_range.mp hi)] at inv
  rw [Lagrange.basis_eq_prod_sub_inv_mul_nodal_div hi, ← Lagrange.nodal_erase_eq_nodal_div hi,
    Lagrange.nodalWeight_eq_eval_nodal_erase_inv, Polynomial.eval_mul, Polynomial.eval_C,
    Lagrange.eval_nodal, Lagrange.eval_nodal]
  simp only [CharTwo.sub_eq_add, inv, lagrangeFactor, Finset.prod_mul_distrib]
  exact mul_comm _ _

open Polynomial in
/-- Lagrange interpolation over the conjugates. A polynomial of degree below 128 takes at
$\alpha$ the value $\sum_i P(\theta_i) \prod_{k \ne i} e_k$. This holds for every $\alpha$,
including the conjugates themselves. -/
theorem interpolate_conjugates (coefficients : Nat → F128) (α : F128) :
    ∑ h ∈ Finset.range 128, coefficients h * α ^ h =
      ∑ i ∈ Finset.range 128,
        (∑ h ∈ Finset.range 128, coefficients h * conjugate i ^ h) *
          ∏ k ∈ (Finset.range 128).erase i, lagrangeFactor α k := by
  have monomial (h : Nat) (hh : h ∈ Finset.range 128) :
      α ^ h = ∑ i ∈ Finset.range 128, conjugate i ^ h *
        ∏ k ∈ (Finset.range 128).erase i, lagrangeFactor α k := by
    have interp := Lagrange.eq_interpolate (f := (X : F128[X]) ^ h) conjugate_inj
      (by simpa using Finset.mem_range.mp hh)
    have atAlpha := congrArg (eval α) interp
    simp only [Lagrange.interpolate_apply, eval_finsetSum, eval_mul, eval_C, eval_pow,
      eval_X] at atAlpha
    refine atAlpha.trans (Finset.sum_congr rfl fun i hi => ?_)
    rw [eval_basis α hi]
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_comm (s := Finset.range 128) (t := Finset.range 128)]
  refine Finset.sum_congr rfl fun h hh => ?_
  rw [monomial h hh, Finset.mul_sum]
  simp only [mul_assoc]

/-- One absorbed pair $(r, q)$ multiplies the shared factor times component $i$ by
$1 + q + r^{2^i}$. This covers both branches of `BridgeWeight.absorb`. -/
theorem BridgeWeight.absorb_component (weight : BridgeWeight) (r q : F128) (i : Fin 128) :
    (weight.absorb r q).shared * (weight.absorb r q).components[i] =
      weight.shared * weight.components[i] * (1 + q + r ^ 2 ^ i.val) := by
  unfold absorb
  dsimp only
  split
  next h =>
    simp only [Bool.or_eq_true, beq_iff_eq] at h
    rcases h with rfl | rfl
    · rw [zero_pow (by positivity : 2 ^ i.val ≠ 0)]
      exact mul_right_comm _ _ _
    · rw [one_pow]
      exact mul_right_comm _ _ _
  next =>
    let step := fun (s : Vector F128 128 × F128) (j : Fin 128) =>
      let (cs, x) := s
      (cs.set j (cs[j] * (1 + q + x)), x * x)
    have loop := foldl_invariant step (weight.components, r)
      (fun n s => s.2 = r ^ 2 ^ n ∧ s.1[i] =
        if i.val < n then weight.components[i] * (1 + q + r ^ 2 ^ i.val) else weight.components[i])
      (by simp) (by
        intro j s hs
        obtain ⟨cs, x⟩ := s
        change x = r ^ 2 ^ j.val ∧ _ at hs
        constructor
        · change x * x = _
          rw [hs.1, pow_succ, pow_mul, pow_two]
        · simp only [step, Fin.getElem_fin, Vector.getElem_set]
          by_cases he : j = i
          · subst j
            have unchanged : cs[i] = weight.components[i] := by simpa using hs.2
            simp only [Fin.getElem_fin] at unchanged
            simp [hs.1, unchanged]
          · have hne : j.val ≠ i.val := mt Fin.ext he
            simpa only [hne, ↓reduceIte, show i.val < j.val + 1 ↔ i.val < j.val by omega,
              Fin.getElem_fin] using hs.2)
    have component := loop.2
    rw [ite_eq_left i.isLt] at component
    dsimp only
    rw [mul_assoc weight.shared]
    exact congrArg (weight.shared * ·) component

/-- After all pairs, the shared factor times component $i$ is the product of
$1 + q_l + r_l^{2^i}$ over the pairs. Like the kernel, the product stops at the end of the
shorter point. -/
theorem BridgeWeight.absorbAll_component (tablePoint finalPoint : Array F128) (i : Fin 128) :
    (BridgeWeight.absorbAll tablePoint finalPoint).shared *
        (BridgeWeight.absorbAll tablePoint finalPoint).components[i] =
      ((tablePoint.toList.zip finalPoint.toList).map fun (r, q) => 1 + q + r ^ 2 ^ i.val).prod := by
  have loop (pairs : List (F128 × F128)) (w : BridgeWeight) :
      let out := pairs.foldl (fun v (r, q) => v.absorb r q) w
      out.shared * out.components[i] = w.shared * w.components[i] *
        (pairs.map fun (r, q) => 1 + q + r ^ 2 ^ i.val).prod := by
    induction pairs generalizing w with
    | nil => simp
    | cons p ps ih =>
      obtain ⟨r, q⟩ := p
      simp only [List.foldl_cons, List.map_cons, List.prod_cons]
      rw [ih, absorb_component, mul_assoc]
  unfold absorbAll
  rw [← Array.foldl_toList, Array.toList_zip]
  simpa only [init, Fin.getElem_fin, Vector.getElem_replicate, one_mul] using
    loop (tablePoint.toList.zip finalPoint.toList) init

/-- The raw word after successive squarings, using CompPoly's carry-less reduction. -/
private def squareWord : Nat → Nat
  | 0 => 2
  | n + 1 => BF128Ghash.Fast.ghashReduceNat
      (BinaryField.carryLessMulNat (squareWord n) (squareWord n) 128)

/-- The coordinate recurrence gives the raw word of each conjugate. -/
private theorem conjugate_word (n : Nat) : (conjugate n).toBitVec.toNat = squareWord n := by
  induction n with
  | zero => rw [conjugate, pow_zero, pow_one]; rfl
  | succ n ih =>
    rw [conjugate_succ, BF128Ghash.toBitVec_mul, BF128Ghash.toNat_reduce_clMul,
      BinaryField.toNat_clMul, ih, squareWord]

/-- Masking the odd coefficients of the reduced modulus yields the initial derivative. -/
private theorem initial_derivative :
    ofRaw ((Fin.foldl 7 (fun v _ => v * v) (ofRaw 2)).toBitVec.toNat >>> 1 &&& evenBits) =
      derivativeAt 0 := by
  have low := foldl_invariant (n := 7) (fun (v : F128) _ => v * v) (ofRaw 2)
    (fun n v => v = conjugate n) (by rw [conjugate, pow_zero, pow_one])
    (fun i v hv => by rw [hv, conjugate_succ])
  have sixth : conjugate 0 ^ 6 = conjugate 2 * conjugate 1 := by
    rw [conjugate, pow_zero, pow_one, conjugate, conjugate, ← pow_add]
    rfl
  rw [low, conjugate_word, derivativeAt, sixth]
  apply BF128Ghash.toBitVec_injective
  apply BitVec.eq_of_toNat_eq
  simp only [ofRaw, BF128Ghash.toBitVec_ofBitVec, BitVec.toNat_ofNat,
    BF128Ghash.toBitVec_add, BitVec.toNat_xor, BF128Ghash.toBitVec_mul,
    BF128Ghash.toNat_reduce_clMul, BinaryField.toNat_clMul, conjugate_word]
  decide +kernel

/-- Each new node multiplies all old terms and contributes the old prefix product. -/
private theorem omitted_product_step {R : Type} [CommSemiring R] (v e : Nat → R) (n : Nat) :
    (∑ i ∈ Finset.range (n + 1), v i * ∏ k ∈ (Finset.range (n + 1)).erase i, e k) =
      (∑ i ∈ Finset.range n, v i * ∏ k ∈ (Finset.range n).erase i, e k) * e n +
        v n * ∏ k ∈ Finset.range n, e k := by
  rw [Finset.sum_range_succ, Finset.range_add_one, Finset.erase_insert Finset.notMem_range_self,
    Finset.sum_mul]
  apply congrArg (· + v n * ∏ k ∈ Finset.range n, e k)
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [Finset.erase_insert_of_ne (Finset.mem_range.mp hi).ne',
    Finset.prod_insert (by simp), mul_comm (e n), mul_assoc]

/-- `BridgeWeight.finish` returns the shared factor times $\sum_i P_i \prod_{k \ne i} e_k$, with
the stored component $i$ as $P_i$. The Horner loop computes the sum without the shared factor.
`finish` multiplies by the shared factor afterward. -/
theorem BridgeWeight.finish_eq (weight : BridgeWeight) (α : F128) :
    weight.finish α =
      weight.shared * ∑ i : Fin 128,
        weight.components[i] * ∏ k ∈ (Finset.range 128).erase i.val, lagrangeFactor α k := by
  let v := fun n : Nat => weight.components.toArray.getD n 0
  have read (i : Fin 128) : v i.val = weight.components[i] := by
    simp [v, Array.getD_eq_getD_getElem?, i.isLt]
  let e := lagrangeFactor α
  let step := fun (s : F128 × F128 × F128 × F128) (i : Fin 128) =>
    let (x, d, p, t) := s
    let f := (α + x) * d
    (x * x, d * d, p * f, t * f + weight.components[i] * p)
  let state := fun n => (conjugate n, derivativeAt n, ∏ k ∈ Finset.range n, e k,
    ∑ i ∈ Finset.range n, v i * ∏ k ∈ (Finset.range n).erase i, e k)
  have loop := foldl_invariant step (ofRaw 2, derivativeAt 0, 1, 0)
    (fun n s => s = state n) (by simp [state, conjugate]) (by
      intro i s hs
      rw [hs]
      simp only [state, step, conjugate_succ, derivative_succ, Finset.prod_range_succ,
        omitted_product_step, read]
      rfl)
  dsimp only [finish]
  rw [initial_derivative, loop]
  dsimp only [state]
  rw [← Fin.sum_univ_eq_sum_range]
  simp only [read, e]

/-- The Boolean sum collects into a polynomial with one coefficient per raw bit. -/
private theorem bridge_expansion (r q : Array F128) :
    ∃ c : Nat → F128, ∀ α, bridgeSpec r q α = ∑ h ∈ Finset.range 128, c h * α ^ h := by
  refine ⟨fun h => ∑ z ∈ Finset.range (2 ^ q.size),
    if (Exec.eqPrefix r q.size z).toBitVec.getLsbD h then Exec.eqPrefix q q.size z else 0, ?_⟩
  intro α
  simp only [bridgeSpec, phi, Finset.mul_sum, Finset.sum_mul, mul_ite, ite_mul, zero_mul, mul_zero]
  rw [Finset.sum_comm]

/-- The bridge weight kernel computes the bridge formula
$\sum_z \mathrm{eq}(q, z)\, \varphi_\alpha(\mathrm{eq}(r, z))$ when the table point and the final
point have the same length. It holds for every $\alpha$, including the conjugates. -/
theorem bridgeWeight_eq (tablePoint finalPoint : Array F128) (α : F128)
    (hSize : tablePoint.size = finalPoint.size) :
    bridgeWeight tablePoint finalPoint α = bridgeSpec tablePoint finalPoint α := by
  obtain ⟨c, expansion⟩ := bridge_expansion tablePoint finalPoint
  rw [bridgeWeight, BridgeWeight.finish_eq, Finset.mul_sum, expansion, interpolate_conjugates,
    ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← mul_assoc, BridgeWeight.absorbAll_component, ← expansion, bridgeSpec_conjugate _ _ _ hSize]

end BinaryJoltQed.Verifier.Whir
