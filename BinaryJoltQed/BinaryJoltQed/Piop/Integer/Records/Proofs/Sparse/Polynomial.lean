import ArkLib.ToMathlib.MvPolynomial.UnivariateSpecialization
import ArkLib.Data.MvPolynomial.Degrees
import BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse.Cube

/-!
# Polynomial witnesses with coordinatewise degree bounds

Polynomial witnesses for weights, table evaluations and comparison indicators bound the degree
in each coordinate separately.
-/

noncomputable section
namespace BinaryJoltQed.Piop.Integer.Records.SparseProof

open MvPolynomial

variable {n : ℕ}

/-- A polynomial representing a function with a separate degree budget for each coordinate. -/
def Bounded (d : Fin n → ℕ) (f : (Fin n → SparseField) → SparseField) : Prop :=
  ∃ p : MvPolynomial (Fin n) SparseField, (∀ j, p.degreeOf j ≤ d j) ∧ ∀ x, eval x p = f x

/-- Multivariate witnesses specialize to the member's required univariate witnesses. -/
theorem specialize {member : HostedMemberData} (h : Bounded member.degrees member.summand) :
    DegreesBounded member := by
  obtain ⟨p, degree, value⟩ := h
  intro x j
  exact ⟨p.univariateSpecialization j x, (natDegree_univariateSpecialization_le p j x).trans
    (degree j), fun t => by rw [eval_univariateSpecialization, value]⟩

variable {d e : Fin n → ℕ} {f g : (Fin n → SparseField) → SparseField}

/-- Bounds may be enlarged pointwise. -/
theorem Bounded.mono (hf : Bounded d f) (h : ∀ j, d j ≤ e j) : Bounded e f := by
  obtain ⟨p, hp, eq⟩ := hf
  exact ⟨p, fun j => (hp j).trans (h j), eq⟩

/-- A constant consumes no degree. -/
theorem Bounded.const (a : SparseField) : Bounded d (fun _ => a) :=
  ⟨C a, by simp, fun _ => eval_C a⟩

/-- Adding two polynomials preserves their common degree budget. -/
theorem Bounded.add (hf : Bounded d f) (hg : Bounded d g) : Bounded d (fun x => f x + g x) := by
  obtain ⟨p, hp, ep⟩ := hf
  obtain ⟨q, hq, eq⟩ := hg
  exact ⟨p + q, fun j => (degreeOf_add_le j p q).trans (max_le (hp j) (hq j)), by simp [ep, eq]⟩

/-- Multiplication adds budgets coordinate by coordinate. -/
theorem Bounded.mul (hf : Bounded d f) (hg : Bounded e g) :
    Bounded (fun j => d j + e j) (fun x => f x * g x) := by
  obtain ⟨p, hp, ep⟩ := hf
  obtain ⟨q, hq, eq⟩ := hg
  exact ⟨p * q, fun j => (degreeOf_mul_le j p q).trans (Nat.add_le_add (hp j) (hq j)),
    by simp [ep, eq]⟩

/-- A scalar multiplier preserves each coordinate bound. -/
theorem Bounded.scale (hf : Bounded d f) (a : SparseField) : Bounded d (fun x => a * f x) := by
  simpa only [Nat.zero_add] using (Bounded.const (d := fun _ => 0) a).mul hf

/-- Sums of polynomials with a common bound preserve it. -/
theorem Bounded.sum {ι : Type} [Fintype ι] {F : (Fin n → SparseField) → ι → SparseField}
    (h : ∀ i, Bounded d (fun x => F x i)) : Bounded d (fun x => ∑ i, F x i) := by
  choose p hp eq using h
  exact ⟨∑ i, p i, fun j => degreeOf_sum_le' (fun i => hp i j), by simp [eq]⟩

/-- A multilinear factor on a contiguous range of coordinates. -/
def window (a l : ℕ) (j : Fin n) : ℕ := if a ≤ j.val ∧ j.val < a + l then 1 else 0

/-- A coordinate in a slice uses one degree only at its own index. -/
private theorem coordinate (a l : ℕ) (k : Fin l) :
    Bounded (n := n) (fun j => if j.val = a + k.val then 1 else 0)
      (fun x => subPoint x a l k) := by
  by_cases h : a + k.val < n
  · exact ⟨X ⟨_, h⟩, by simp [degreeOf_X, Fin.ext_iff], by simp [subPoint, h]⟩
  · simpa [subPoint, h] using (Bounded.const (n := n)
      (d := fun j => if j.val = a + k.val then 1 else 0) 0)

/-- Products of affine factors on distinct coordinates are multilinear on the slice. -/
private theorem slice_product (a l : ℕ) {F : (Fin n → SparseField) → Fin l → SparseField}
    (h : ∀ k, Bounded (fun j => if j.val = a + k.val then 1 else 0) (fun x => F x k)) :
    Bounded (window a l) (fun x => ∏ k, F x k) := by
  choose p hp eq using h
  refine ⟨∏ k, p k, fun j => (degreeOf_prod_le j _ _).trans ?_, by simp [eq]⟩
  refine (Finset.sum_le_sum (fun k _ => hp k j)).trans ?_
  by_cases inside : a ≤ j.val ∧ j.val < a + l
  · let k : Fin l := ⟨j.val - a, by omega⟩
    rw [Finset.sum_eq_single_of_mem k (Finset.mem_univ _)]
    · simp [window, inside]; split <;> omega
    · intro i _ ne
      exact ite_eq_right (by intro eq; apply ne; apply Fin.ext; dsimp [k]; omega)
  · simp [show ∀ k : Fin l, j.val ≠ a + k.val by intro k; omega, window, inside]

/-- The cube weight is multilinear on its own coordinates. -/
private theorem weight (a l i : ℕ) :
    Bounded (n := n) (window a l) (fun x => cubeWeight (subPoint x a l) i) := by
  apply slice_product a l
  intro k
  by_cases h : i.testBit k
  · simpa only [ite_eq_left h] using coordinate (n := n) a l k
  · simp only [ite_eq_right h, CharTwo.sub_eq_add]
    exact (Bounded.const 1).add (coordinate a l k)

/-- Equality with a fixed challenge is affine in each selected coordinate. -/
theorem equality (a l : ℕ) (tau : Fin l → SparseField) :
    Bounded (n := n) (window a l) (fun x => pointEq tau (subPoint x a l)) := by
  apply slice_product a l
  intro k
  simp only [CharTwo.sub_eq_add]
  have v := coordinate (n := n) a l k
  exact (v.scale _).add (((Bounded.const 1).add v).scale _)

/-- Equality against zero is the weight of index zero. -/
theorem equality_zero (a l : ℕ) :
    Bounded (n := n) (window a l) (fun x => pointEq (subPoint x a l) 0) := by
  simpa [pointEq, cubeWeight] using weight (n := n) a l 0

/-- A two-axis table uses one degree from each axis. -/
theorem joint (a l b m : ℕ) (table : ℕ → ℕ → SparseField) :
    Bounded (n := n) (fun j => window a l j + window b m j)
      (fun x => jointAt (subPoint x a l) (subPoint x b m) table) := by
  apply Bounded.sum
  intro i
  apply Bounded.sum
  intro k
  exact ((weight a l i).mul (weight b m k)).mul (Bounded.const (d := fun _ => 0) _)

/-- A full multilinear table uses at most one degree in each coordinate. -/
theorem table_bound (t : ℕ → SparseField) :
    Bounded (n := n) (fun _ => 1) (fun x => multilinearAt x fun i => t i) := by
  have full (x : Fin n → SparseField) : subPoint x 0 n = x := by funext j; simp [subPoint]
  apply Bounded.sum
  intro i
  have hw := (weight (n := n) 0 n i).mono (e := fun _ => 1) (by simp [window])
  simp only [full] at hw
  exact hw.mul (Bounded.const (d := fun _ => 0) _)

/-- Composing two in-bounds slices adds their starting offsets. -/
theorem slice_slice (x : Fin n → SparseField) (a l b m : ℕ) (h : b + m ≤ l) :
    subPoint (subPoint x a l) b m = subPoint x (a + b) m := by
  funext j
  simp only [subPoint, dite_eq_left (show b + j.val < l by omega), Nat.add_assoc]

/-- After processing a prefix, only the high bit and position coordinates have been used. -/
def used (k : ℕ) (j : Fin n) : ℕ :=
  if (k ≤ j.val ∧ j.val < 6) ∨ (6 + k ≤ j.val ∧ j.val < 12) then 1 else 0

/-- One comparison update adds two fresh variables to the processed prefix. -/
private theorem indicator_step (k : Fin 6)
    (acc : (Fin n → SparseField) → SparseField × SparseField)
    (h : Bounded (used (k.val + 1)) (fun x => (acc x).1) ∧
         Bounded (used (k.val + 1)) (fun x => (acc x).2)) :
    let step := fun x =>
      let b := subPoint x 0 6 k
      let p := subPoint x 6 6 k
      ((acc x).1 + (acc x).2 * (1 + b) * p, (acc x).2 * (1 + b + p))
    Bounded (used k.val) (fun x => (step x).1) ∧ Bounded (used k.val) (fun x => (step x).2) := by
  have b := (Bounded.const 1).add (coordinate (n := n) 0 6 k)
  have p := coordinate (n := n) 6 6 k
  let budget := fun j : Fin n => if j.val = k.val ∨ j.val = 6 + k.val then 1 else 0
  have shared := (b.mono (e := budget) (by intro j; unfold budget; split_ifs <;> omega)).add
    (p.mono (by intro j; unfold budget; split_ifs <;> omega))
  refine ⟨(h.1.mono ?_).add (((h.2.mul b).mul p).mono ?_), (h.2.mul shared).mono ?_⟩ <;>
    intro j <;> simp only [used, budget] <;> split_ifs <;> omega

/-- Each of the two comparison indicators is multilinear on the first twelve variables. -/
theorem indicators_bound :
    let indicators := fun x : Fin n → SparseField =>
      comparisonIndicators (subPoint x 0 6) (subPoint x 6 6)
    Bounded (used 0) (fun x => (indicators x).1) ∧ Bounded (used 0) (fun x => (indicators x).2) := by
  let step := fun (a : (Fin n → SparseField) → SparseField × SparseField) (j : Fin 6) x =>
    ((a x).1 + (a x).2 * (1 + subPoint x 0 6 j) * subPoint x 6 6 j,
      (a x).2 * (1 + subPoint x 0 6 j + subPoint x 6 6 j))
  let init : (Fin n → SparseField) → SparseField × SparseField := fun _ => (0, 1)
  have first := indicator_step 5 init ⟨Bounded.const 0, Bounded.const 1⟩
  have second := indicator_step 4 (step init 5) first
  have third := indicator_step 3 (step (step init 5) 4) second
  have fourth := indicator_step 2 (step (step (step init 5) 4) 3) third
  have fifth := indicator_step 1 (step (step (step (step init 5) 4) 3) 2) fourth
  exact indicator_step 0 (step (step (step (step (step init 5) 4) 3) 2) 1) fifth

end BinaryJoltQed.Piop.Integer.Records.SparseProof
