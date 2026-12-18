import VCVio.OracleComp.Constructions.SampleableType.SchwartzZippel
import BinaryJoltQed.Piop.Integer.Records.Statements

/-!
# Combining polynomial checks on a single uniform vector

If one equation is false, the probability that all checks pass on a shared uniform vector is at
most that equation's total degree divided by the field size.
-/

noncomputable section
namespace BinaryJoltQed.Piop.Integer.Records.DrawProof

open MvPolynomial

variable {n d e : ℕ}

/-- A field expression on the challenges represented by a polynomial of bounded total degree. -/
def Low (d : ℕ) (f : (Fin n → SparseField) → SparseField) : Prop :=
  ∃ p : MvPolynomial (Fin n) SparseField, p.totalDegree ≤ d ∧ ∀ x, eval x p = f x

variable {f g : (Fin n → SparseField) → SparseField}

/-- A degree certificate also works at a larger budget. -/
theorem Low.mono (hf : Low d f) (le : d ≤ e) : Low e f := by
  obtain ⟨p, hp, eq⟩ := hf
  exact ⟨p, hp.trans le, eq⟩

/-- A constant uses no degree. -/
theorem Low.const (c : SparseField) : Low d (fun _ : Fin n → SparseField => c) :=
  ⟨C c, by simp, fun _ => eval_C c⟩

/-- Coordinate reads, including the default outside the vector, are affine. -/
theorem Low.draw (i : ℕ) : Low 1 (fun x : Fin n → SparseField => drawAt x i) := by
  by_cases h : i < n
  · exact ⟨X ⟨i, h⟩, by simp, by simp [drawAt, h]⟩
  · simpa [drawAt, h] using (Low.const (n := n) (d := 1) 0)

/-- Addition preserves a common bound. -/
theorem Low.add (hf : Low d f) (hg : Low d g) : Low d (fun x => f x + g x) := by
  obtain ⟨p, hp, ep⟩ := hf
  obtain ⟨q, hq, eq⟩ := hg
  exact ⟨p + q, (totalDegree_add _ _).trans (max_le hp hq), by simp [ep, eq]⟩

/-- Subtraction preserves a common bound. -/
theorem Low.sub (hf : Low d f) (hg : Low d g) : Low d (fun x => f x - g x) := by
  obtain ⟨p, hp, ep⟩ := hf
  obtain ⟨q, hq, eq⟩ := hg
  exact ⟨p - q, (totalDegree_sub _ _).trans (max_le hp hq), by simp [ep, eq]⟩

/-- Degree budgets add under multiplication. -/
theorem Low.mul (hf : Low d f) (hg : Low e g) : Low (d + e) (fun x => f x * g x) := by
  obtain ⟨p, hp, ep⟩ := hf
  obtain ⟨q, hq, eq⟩ := hg
  exact ⟨p * q, (totalDegree_mul _ _).trans (Nat.add_le_add hp hq), by simp [ep, eq]⟩

/-- Multiplication by a fixed scalar uses no extra degree. -/
theorem Low.scale (hf : Low d f) (c : SparseField) : Low d (fun x => f x * c) :=
  hf.mul (Low.const (d := 0) c)

/-- Sums of checks preserve a common bound. -/
theorem Low.sum {ι : Type} (s : Finset ι) {F : (Fin n → SparseField) → ι → SparseField}
    (h : ∀ i, Low d (fun x => F x i)) : Low d (fun x => ∑ i ∈ s, F x i) := by
  choose p hp eq using h
  exact ⟨∑ i ∈ s, p i, totalDegree_finsetSum_le (fun i _ => hp i), by simp [eq]⟩

/-- A product of affine factors costs one degree per coordinate. -/
theorem Low.product {F : (Fin n → SparseField) → Fin d → SparseField}
    (h : ∀ i, Low 1 (fun x => F x i)) : Low d (fun x => ∏ i, F x i) := by
  choose p hp eq using h
  refine ⟨∏ i, p i, (totalDegree_finsetProd _ _).trans ?_, by simp [eq]⟩
  simpa using Finset.sum_le_sum (s := Finset.univ) (fun i _ => hp i)

/-- True inputs always pass. A false input fixes one nonzero polynomial before any draw. -/
def Test (d : ℕ) (P : Prop) (Q : (Fin n → SparseField) → Prop) : Prop :=
  (P → ∀ x, Q x) ∧ (¬ P → ∃ p : MvPolynomial (Fin n) SparseField,
    p ≠ 0 ∧ p.totalDegree ≤ d ∧ ∀ x, Q x → eval x p = 0)

variable {P R : Prop} {Q S : (Fin n → SparseField) → Prop}

/-- An equality valid on all challenges characterizes a true input. -/
theorem Test.eq (hf : Low d f) (hg : Low d g) (out : ∀ x, Q x ↔ f x = g x)
    (correct : P ↔ ∀ x, Q x) : Test d P Q := by
  refine ⟨correct.mp, fun bad => ?_⟩
  obtain ⟨p, hp, eq⟩ := hf.sub hg
  refine ⟨p, ?_, hp, fun x h => (eq x).trans (sub_eq_zero.mpr ((out x).mp h))⟩
  rintro rfl
  apply bad
  apply correct.mpr
  intro x
  apply (out x).mpr
  exact sub_eq_zero.mp ((eq x).symm.trans (map_zero _))

/-- An unchanged obligation has zero error. -/
theorem Test.fixed (P : Prop) : Test (n := n) d P (fun _ => P) :=
  ⟨fun h _ => h, fun h => ⟨1, one_ne_zero, by simp, fun _ hp => (h hp).elim⟩⟩

/-- A conjunction needs only the polynomial of a single false conjunct. -/
theorem Test.and (a : Test d P Q) (b : Test d R S) :
    Test d (P ∧ R) (fun x => Q x ∧ S x) := by
  refine ⟨fun h x => ⟨a.1 h.1 x, b.1 h.2 x⟩, fun h => ?_⟩
  rcases not_and_or.mp h with h | h
  · obtain ⟨p, ne, deg, z⟩ := a.2 h
    exact ⟨p, ne, deg, fun x hx => z x hx.1⟩
  · obtain ⟨p, ne, deg, z⟩ := b.2 h
    exact ⟨p, ne, deg, fun x hx => z x hx.2⟩

/-- For a family of checks one failed index suffices. -/
theorem Test.all {ι : Sort*} {A : ι → Prop} {B : (Fin n → SparseField) → ι → Prop}
    (h : ∀ i, Test d (A i) (fun x => B x i)) :
    Test d (∀ i, A i) (fun x => ∀ i, B x i) := by
  refine ⟨fun a x i => (h i).1 (a i) x, fun bad => ?_⟩
  obtain ⟨i, hi⟩ := not_forall.mp bad
  obtain ⟨p, ne, deg, z⟩ := (h i).2 hi
  exact ⟨p, ne, deg, fun x hx => z x (hx i)⟩

/-- Equivalent input and output languages give the same check. -/
theorem Test.congr (a : Test d P Q) (pre : R ↔ P) (post : ∀ x, S x ↔ Q x) :
    Test d R S := by
  rwa [propext pre, funext (fun x => propext (post x))]

open Interactive Interaction PFunctor FreeM OracleComp
open scoped ENNReal

variable {Stage : Type} {bundle : OracleBundle} {L : Set (Stage × bundle.Data)}
  {K : Set (SparseOutput Stage n × bundle.Data)}

/-- The joint run of an optional challenge has no failures and preserves the oracles. -/
theorem complete (valid : ∀ s o, (s, o) ∈ L → ∀ x, (updateOutput s n x, o) ∈ K) :
    Choreo.PerfectlyComplete (sparseDraw Stage bundle n)
      {a | a.1 ∈ L} {b | b.1 ∈ K} := by
  rintro ⟨s, o⟩ ⟨⟩ h obs run
  cases n with
  | zero =>
    simp only [sparseDraw, Choreo.jointRun, Choreo.jointRunAux] at run
    erw [mem_support_pure_iff] at run
    subst obs
    exact ⟨rfl, valid s o h Fin.elim0⟩
  | succ n =>
    simp only [sparseDraw, Choreo.jointRun, Choreo.jointRunAux] at run
    erw [mem_support_bind_iff] at run
    obtain ⟨x, _, run⟩ := run
    erw [mem_support_bind_iff] at run
    obtain ⟨res, hres, run⟩ := run
    erw [Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at hres
    subst res
    erw [mem_support_pure_iff] at run
    subst obs
    exact ⟨rfl, valid s o h x⟩

/-- A uniform challenge charges the total degree once. With no coordinates the polynomial
is a nonzero constant, so acceptance is impossible on a false input. -/
theorem sound (check : ∀ s o, Test d ((s, o) ∈ L) (fun x => (updateOutput s n x, o) ∈ K)) :
    (Choreo.oracleVerifier (sparseDraw Stage bundle n)).rbrSoundnessUsing L K
      ⟨Choreo.uniformDraw (sparseDrawProtocolSpec n)⟩ (fun _ => (d : ℝ≥0∞) / 2 ^ 128) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨s, o⟩ bad => ?_
  let p := ((check s o).2 bad).choose
  have ne : p ≠ 0 := ((check s o).2 bad).choose_spec.1
  have deg : p.totalDegree ≤ d := ((check s o).2 bad).choose_spec.2.1
  have zero := ((check s o).2 bad).choose_spec.2.2
  cases n with
  | zero =>
    refine .done fun _ accept => ne ?_
    erw [Choreo.oracleVerifier_validAcceptance_iff (sparseDraw Stage bundle 0)] at accept
    have h : eval Fin.elim0 p = 0 := zero Fin.elim0 accept.2
    rw [p.eq_C_of_isEmpty, eval_C] at h
    rw [p.eq_C_of_isEmpty, h, map_zero]
  | succ n =>
    refine .oracleChallenge (fun x => eval x p = 0) (fun _ => ?_)
      fun x => .done fun good accept => good (zero x ?_)
    · have bound := prEvent_eval_eq_zero_univ_le_div p ne deg
      have card : Fintype.card SparseField = 2 ^ 128 := field_card_eq_two_pow_128
      rw [card, Nat.cast_pow, Nat.cast_ofNat] at bound
      exact bound
    · erw [Choreo.oracleVerifier_validAcceptance_iff (sparseDraw Stage bundle (n + 1))] at accept
      exact accept.2

end BinaryJoltQed.Piop.Integer.Records.DrawProof
