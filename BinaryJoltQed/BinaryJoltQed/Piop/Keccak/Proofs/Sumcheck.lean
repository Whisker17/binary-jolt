import BinaryJoltQed.Piop.Keccak.Defs.Rounds
import Mathlib.Algebra.CharP.Two
import Mathlib.Algebra.Polynomial.Eval.Degree
import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Data.Nat.Bits
import Mathlib.Tactic.LinearCombination

/-!
# Single rounds of the Keccak layer sum-check

Splitting off the low bit gives the endpoint check. The equality factor in a pack round
is used only at the endpoints, leaving a quadratic. A position round also varies the
position weights, giving a cubic.
-/

namespace BinaryJoltQed.Piop.Keccak

open Polynomial
open scoped ENNReal

variable {F : Type} [Field F] {n : ℕ}

/-- An event supported on the roots of a nonzero polynomial costs at most its degree
divided by the size of the challenge set. -/
theorem uniformProb_roots_le [DecidableEq F] (space : Finset F) (event : F → Prop)
    (p : Polynomial F) {d : ℕ} (hnz : p ≠ 0) (hdeg : p.natDegree ≤ d)
    (hroot : ∀ x, event x → p.eval x = 0) :
    uniformProb space event ≤ (d : ℝ≥0∞) / (space.card : ℝ≥0∞) := by
  classical
  have subset : space.filter event ⊆ p.roots.toFinset := by
    intro x hx
    exact Multiset.mem_toFinset.mpr ((mem_roots hnz).mpr (hroot x (Finset.mem_filter.mp hx).2))
  have bound := (Finset.card_le_card subset).trans
    ((Multiset.toFinset_card_le _).trans ((card_roots' p).trans hdeg))
  exact ENNReal.div_le_div_right (Nat.cast_le.mpr bound) _

/-- A function represented by a polynomial of degree at most `d`. -/
private def Fits (d : ℕ) (f : F → F) : Prop :=
  ∃ p : Polynomial F, p.natDegree ≤ d ∧ ∀ x, f x = p.eval x

variable {d e : ℕ} {f g : F → F}

/-- A constant fits any degree bound. -/
private theorem Fits.const (c : F) : Fits d (fun _ => c) :=
  ⟨C c, by simp, fun _ => (eval_C).symm⟩

/-- The drawn coordinate has degree one. -/
private theorem Fits.draw : Fits 1 (fun x : F => x) :=
  ⟨X, by simp, fun _ => (eval_X).symm⟩

/-- The complementary coordinate has degree one. -/
private theorem Fits.complement : Fits 1 (fun x : F => 1 - x) :=
  ⟨1 - X, (natDegree_sub_le _ _).trans (by simp), fun _ => by simp⟩

/-- Addition preserves a common degree bound. -/
private theorem Fits.add (hf : Fits d f) (hg : Fits d g) : Fits d (fun x => f x + g x) := by
  obtain ⟨p, hp, ep⟩ := hf
  obtain ⟨q, hq, eq⟩ := hg
  exact ⟨p + q, natDegree_add_le_of_degree_le hp hq, fun x => by simp only [ep, eq, eval_add]⟩

/-- Degrees add under multiplication. -/
private theorem Fits.mul (hf : Fits d f) (hg : Fits e g) : Fits (d + e) (fun x => f x * g x) := by
  obtain ⟨p, hp, ep⟩ := hf
  obtain ⟨q, hq, eq⟩ := hg
  exact ⟨p * q, natDegree_mul_le_of_le hp hq, fun x => by simp only [ep, eq, eval_mul]⟩

/-- Summing over unbound indices preserves a uniform degree bound. -/
private theorem Fits.sum {ι : Type} [Fintype ι] {term : F → ι → F}
    (h : ∀ i, Fits d (fun x => term x i)) : Fits d (fun x => ∑ i, term x i) := by
  unfold Fits at h
  choose p hp ep using h
  refine ⟨∑ i, p i, natDegree_sum_le_of_forall_le _ _ (fun i _ => hp i), ?_⟩
  intro x
  simp only [ep, eval_finsetSum]

/-- Updating the last drawn coordinate is affine in the equality polynomial. -/
private theorem fits_eqAt (k : Fin n) (r : Fin n → F) (b : ℕ) :
    Fits 1 (fun x => eqAt (Function.update r k x) b) := by
  let factor (i : Fin n) (y : F) := if b.testBit i.val then y else 1 - y
  have extract (x : F) : eqAt (Function.update r k x) b =
      factor k x * ∏ i ∈ Finset.univ.erase k, factor i (r i) := by
    unfold eqAt
    rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ k), Function.update_self]
    congr 1
    apply Finset.prod_congr rfl
    intro i hi
    rw [Function.update_of_ne (Finset.mem_erase.mp hi).1]
  simp_rw [extract]
  have affine : Fits 1 (factor k) := by
    unfold factor
    cases b.testBit k.val
    · exact Fits.complement
    · exact Fits.draw
  exact affine.mul (Fits.const (d := 0) _)

/-- In a mixed point, the value of an updated coordinate can be installed last. -/
private theorem mixPoint_update (k : Fin n) (r : Fin n → F) (b : ℕ) (x : F) :
    mixPoint (k.val + 1) (Function.update r k x) b =
      Function.update (mixPoint (k.val + 1) r b) k x := by
  funext i
  by_cases hi : i = k
  · subst i
    simp [mixPoint]
  · simp [mixPoint, Function.update_of_ne hi]

/-- Split a sum over all suffixes into even and odd indices. -/
private theorem split_suffix (k : Fin n) (term : ℕ → F) :
    ∑ b : Fin (2 ^ (n - k.val)), term b.val =
      (∑ b : Fin (2 ^ (n - (k.val + 1))), term (Nat.bit false b.val)) +
      ∑ b : Fin (2 ^ (n - (k.val + 1))), term (Nat.bit true b.val) := by
  have split (m : ℕ) : ∑ b ∈ Finset.range (2 * m), term b =
      (∑ b ∈ Finset.range m, term (Nat.bit false b)) +
      ∑ b ∈ Finset.range m, term (Nat.bit true b) := by
    induction m with
    | zero => simp
    | succ m ih =>
      rw [Nat.mul_succ, Finset.sum_range_succ, Finset.sum_range_succ, ih,
        Finset.sum_range_succ, Finset.sum_range_succ, Nat.bit_false, Nat.bit_true]
      ac_rfl
  rw [Fin.sum_univ_eq_sum_range term, Fin.sum_univ_eq_sum_range (fun b => term (Nat.bit false b)),
    Fin.sum_univ_eq_sum_range (fun b => term (Nat.bit true b))]
  rw [show n - k.val = n - (k.val + 1) + 1 by omega, pow_succ']
  exact split _

/-- The low bit of a suffix becomes the next fixed coordinate. -/
private theorem mixPoint_bit (k : Fin n) (r : Fin n → F) (b : ℕ) (bit : Bool) :
    mixPoint k.val r (Nat.bit bit b) =
      mixPoint (k.val + 1) (Function.update r k (if bit then 1 else 0)) b := by
  funext i
  rcases lt_trichotomy i.val k.val with hi | hi | hi
  · simp [mixPoint, hi, show i.val < k.val + 1 by omega,
      Function.update_of_ne (show i ≠ k by omega)]
  · obtain rfl := Fin.ext hi
    simp [mixPoint]
  · simp [mixPoint, show ¬i.val < k.val by omega, show ¬i.val < k.val + 1 by omega,
      show i.val - k.val = (i.val - (k.val + 1)).succ by omega, Nat.testBit_bit_succ]

/-- Pull out just the equality factor belonging to the low bit of a suffix. -/
private theorem eqFrom_bit (k : Fin n) (r : Fin n → F) (b : ℕ) (bit : Bool) :
    eqFrom k.val r (Nat.bit bit b) =
      (if bit then r k else 1 - r k) * eqFrom (k.val + 1) r b := by
  unfold eqFrom
  rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ k),
    ← Finset.mul_prod_erase Finset.univ (fun i : Fin n =>
      if i.val < k.val + 1 then (1 : F) else
        if b.testBit (i.val - (k.val + 1)) then r i else 1 - r i) (Finset.mem_univ k)]
  simp only [lt_self_iff_false, ↓reduceIte, Nat.sub_self, Nat.testBit_bit_zero,
    Nat.lt_succ_self, one_mul]
  congr 1
  apply Finset.prod_congr rfl
  intro i hi
  have ne := (Finset.mem_erase.mp hi).1
  by_cases h : i.val < k.val
  · simp [h, show i.val < k.val + 1 by omega]
  · simp [h, show ¬i.val < k.val + 1 by omega,
      show i.val - k.val = (i.val - (k.val + 1)).succ by omega, Nat.testBit_bit_succ]

variable {shape : Shape} (frame : LayerFrame shape F)

/-- The residual evaluated after binding a pack or segment coordinate. -/
private def packValue (k : ℕ) (r : Fin shape.yVars → F) : F :=
  ∑ b : Fin (2 ^ (shape.yVars - k)), eqFrom k frame.point b.val *
    ∑ j : Fin (2 ^ localVars), frame.poly (mixPoint k r b.val) (boolPoint j.val)

/-- The residual evaluated after binding a local coordinate. -/
private def positionValue (r : Fin shape.yVars → F) (k : ℕ) (p : Fin localVars → F) : F :=
  ∑ b : Fin (2 ^ (localVars - k)), frame.poly r (mixPoint k p b.val)

/-- The endpoint condition for a factored pack round. -/
private theorem pack_endpoints (k : Fin shape.yVars) (r : Fin shape.yVars → F) :
    packValue frame k.val r =
      (1 - frame.point k) * packValue frame (k.val + 1) (Function.update r k 0) +
        frame.point k * packValue frame (k.val + 1) (Function.update r k 1) := by
  unfold packValue
  rw [split_suffix k (fun b => eqFrom k.val frame.point b *
    ∑ j : Fin (2 ^ localVars), frame.poly (mixPoint k.val r b) (boolPoint j.val))]
  simp only [eqFrom_bit, mixPoint_bit, Bool.false_eq_true, ↓reduceIte, mul_assoc,
    Finset.mul_sum]

/-- The endpoint condition for an ordinary position round. -/
private theorem position_endpoints (r : Fin shape.yVars → F) (k : Fin localVars)
    (p : Fin localVars → F) :
    positionValue frame r k.val p =
      positionValue frame r (k.val + 1) (Function.update p k 0) +
        positionValue frame r (k.val + 1) (Function.update p k 1) := by
  unfold positionValue
  rw [split_suffix k (fun b => frame.poly r (mixPoint k.val p b))]
  simp only [mixPoint_bit, Bool.false_eq_true, ↓reduceIte]

/-- The packed chi expression multiplies at most two affine functions. -/
private theorem fits_chi (κ : F) {a b c : F → F}
    (ha : Fits 1 a) (hb : Fits 1 b) (hc : Fits 1 c) :
    Fits 2 (fun x => κ * a x + (κ + b x) * c x) :=
  ((Fits.const (d := 1) κ).mul ha).add (((Fits.const κ).add hb).mul hc)

/-- After factoring out the current equality coordinate, each term of chi contains
at most two factors that vary with the draw. -/
private theorem fits_pack (k : Fin shape.yVars) (r : Fin shape.yVars → F) :
    Fits 2 (fun x => packValue frame (k.val + 1) (Function.update r k x)) := by
  unfold packValue
  apply Fits.sum
  intro b
  refine (Fits.const (d := 0) (eqFrom (k.val + 1) frame.point b.val)).mul (e := 2) ?_
  apply Fits.sum
  intro j
  simp_rw [mixPoint_update]
  have affine (s : ℕ) : Fits 1 (fun x => frame.linearAt s
      (Function.update (mixPoint (k.val + 1) r b.val) k x) (boolPoint j.val)) := by
    unfold LayerFrame.linearAt
    apply Fits.sum
    intro i
    apply Fits.sum
    intro l
    exact ((fits_eqAt k _ _).mul (Fits.const (d := 0) _)).mul (Fits.const (d := 0) _)
  exact (Fits.const (d := 0) _).mul (fits_chi _ (affine 0) (affine 1) (affine 2))

/-- Position rounds include the varying multilinear extension of the weights. -/
private theorem fits_position (r : Fin shape.yVars → F) (k : Fin localVars)
    (p : Fin localVars → F) :
    Fits 3 (fun x => positionValue frame r (k.val + 1) (Function.update p k x)) := by
  unfold positionValue
  apply Fits.sum
  intro b
  simp_rw [mixPoint_update]
  let loc (x : F) := Function.update (mixPoint (k.val + 1) p b.val) k x
  have weights : Fits 1 (fun x => weightsAt frame.weights (loc x)) := by
    unfold weightsAt loc
    apply Fits.sum
    intro i
    exact (fits_eqAt k _ _).mul (Fits.const (d := 0) _)
  have affine (s : ℕ) : Fits 1 (fun x => frame.linearAt s r (loc x)) := by
    unfold LayerFrame.linearAt loc
    apply Fits.sum
    intro i
    apply Fits.sum
    intro j
    exact ((Fits.const (d := 0) _).mul (fits_eqAt k _ _)).mul (Fits.const (d := 0) _)
  exact weights.mul (fits_chi _ (affine 0) (affine 1) (affine 2))

variable [CharP F 2]

/-- The honest prover sends the two nonconstant coefficients of the residual quadratic. -/
theorem pack_step (k : Fin shape.yVars) (r : Fin shape.yVars → F) (value : F)
    (h : frame.PackHolds k.val r value) :
    ∃ c : Fin 2 → F, ∀ x, frame.PackHolds (k.val + 1) (Function.update r k x)
      (eqRound (frame.point k) c x value) := by
  obtain ⟨p, deg, ev⟩ := fits_pack frame k r
  have formula (x : F) : packValue frame (k.val + 1) (Function.update r k x) =
      p.coeff 0 + p.coeff 1 * x + p.coeff 2 * x ^ 2 := by
    simpa [Finset.sum_range_succ] using
      (ev x).trans (eval_eq_sum_range' (Nat.lt_succ_of_le deg) x)
  refine ⟨![p.coeff 1, p.coeff 2], ?_⟩
  intro x
  change value = packValue frame k.val r at h
  change eqRound _ _ _ _ = packValue frame _ _
  rw [h, pack_endpoints, formula, formula, formula]
  simp only [eqRound, Matrix.cons_val_zero, Matrix.cons_val_one]
  linear_combination frame.point k * (p.coeff 1 + p.coeff 2) * CharTwo.two_eq_zero (R := F)

/-- The honest prover sends the constant, quadratic and cubic coefficients. -/
theorem position_step (r : Fin shape.yVars → F) (k : Fin localVars)
    (p : Fin localVars → F) (value : F) (h : frame.PositionHolds r k.val p value) :
    ∃ c : Fin 3 → F, ∀ x, frame.PositionHolds r (k.val + 1) (Function.update p k x)
      (cubicRound c x value) := by
  obtain ⟨q, deg, ev⟩ := fits_position frame r k p
  have formula (x : F) : positionValue frame r (k.val + 1) (Function.update p k x) =
      q.coeff 0 + q.coeff 1 * x + q.coeff 2 * x ^ 2 + q.coeff 3 * x ^ 3 := by
    simpa [Finset.sum_range_succ] using
      (ev x).trans (eval_eq_sum_range' (Nat.lt_succ_of_le deg) x)
  refine ⟨![q.coeff 0, q.coeff 2, q.coeff 3], ?_⟩
  intro x
  change value = positionValue frame r k.val p at h
  change cubicRound _ _ _ = positionValue frame _ _ _
  rw [h, position_endpoints, formula, formula, formula]
  simp only [cubicRound, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
    Matrix.tail_cons, Matrix.head_cons]
  linear_combination (q.coeff 0 + q.coeff 2 + q.coeff 3) * x * CharTwo.two_eq_zero (R := F)

variable [Fintype F] [DecidableEq F]

omit [CharP F 2] in
/-- Two degree-bounded functions differing at an endpoint can agree only at roots
of a nonzero difference polynomial. -/
private theorem Fits.collision (hf : Fits d f) (hg : Fits d g) (hd : d ≤ 3)
    (hne : f 0 = g 0 → f 1 = g 1 → False) :
    uniformProb (Finset.univ : Finset F) (fun x => f x = g x) ≤ 3 / (Fintype.card F : ℝ≥0∞) := by
  obtain ⟨p, hp, ep⟩ := hf
  obtain ⟨q, hq, eq⟩ := hg
  have nz : p - q ≠ 0 := by
    intro hz
    apply hne <;> rw [ep, eq, sub_eq_zero.mp hz]
  have deg := (natDegree_sub_le p q).trans ((max_le hp hq).trans hd)
  have root (x : F) (h : f x = g x) : (p - q).eval x = 0 := by
    rw [eval_sub, ← ep, ← eq, h, sub_self]
  simpa using uniformProb_roots_le Finset.univ (fun x => f x = g x) (p - q) nz deg root

/-- A pack round with a false value forces a quadratic collision. The ledger charges three. -/
theorem pack_error (k : Fin shape.yVars) (r : Fin shape.yVars → F) (value : F)
    (h : ¬ frame.PackHolds k.val r value) :
    ∀ coefficients : Fin 2 → F, uniformProb (Finset.univ : Finset F)
        (fun x => frame.PackHolds (k.val + 1) (Function.update r k x)
          (eqRound (frame.point k) coefficients x value)) ≤
      3 / (Fintype.card F : ℝ≥0∞) := by
  intro c
  have deg : Fits 2 (fun x => eqRound (frame.point k) c x value) := by
    unfold eqRound
    exact (((Fits.const (c 0)).add ((Fits.const (d := 0) (c 1)).mul Fits.draw)).mul
      Fits.draw).add (Fits.const _)
  refine deg.collision (fits_pack frame k r) (by decide) ?_
  intro h0 h1
  apply h
  change value = packValue frame k.val r
  rw [pack_endpoints, packValue, packValue, ← h0, ← h1]
  unfold eqRound
  linear_combination -frame.point k * (c 0 + c 1) * CharTwo.two_eq_zero (R := F)

/-- A position round with a false value forces a cubic collision. -/
theorem position_error (r : Fin shape.yVars → F) (k : Fin localVars)
    (p : Fin localVars → F) (value : F) (h : ¬ frame.PositionHolds r k.val p value) :
    ∀ coefficients : Fin 3 → F, uniformProb (Finset.univ : Finset F)
        (fun x => frame.PositionHolds r (k.val + 1) (Function.update p k x)
          (cubicRound coefficients x value)) ≤
      3 / (Fintype.card F : ℝ≥0∞) := by
  intro c
  have deg : Fits 3 (fun x => cubicRound c x value) := by
    unfold cubicRound
    exact (((((Fits.const (c 1)).add ((Fits.const (d := 0) (c 2)).mul Fits.draw)).mul
      Fits.draw).add (Fits.const _)).mul Fits.draw).add (Fits.const _)
  refine deg.collision (fits_position frame r k p) le_rfl ?_
  intro h0 h1
  apply h
  change value = positionValue frame r k.val p
  rw [position_endpoints, positionValue, positionValue, ← h0, ← h1]
  unfold cubicRound
  linear_combination -(c 0 + c 1 + c 2) * CharTwo.two_eq_zero (R := F)

end BinaryJoltQed.Piop.Keccak
