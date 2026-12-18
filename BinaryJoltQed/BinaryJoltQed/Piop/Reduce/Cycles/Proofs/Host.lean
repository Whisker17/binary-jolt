import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Degree
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Evaluation

/-!
# Native and deferred terms of the cycle host

The native terms agree with their summands on the true columns, and only the family member can
defer its terminal check.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Cycles

open Interactive Hosted MvPolynomial
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Reduce.Cycles (degree)
open Integer.Bridge (boundedPolynomial)

variable {admitted : Admitted} {O : OracleBundle} {view : TableView admitted O}
  {shape : BatchShape admitted}

/-- The host's Boolean grid agrees with the low-first indexing of the cycle extension. -/
private theorem eval_vertex {n : ℕ} (v : Fin n → Fin 2) (f : Fin (2 ^ n) → F128) :
    eval ((![0, 1] : Fin 2 → F128) ∘ v) (cycleMle f) = f (finFunctionFinEquiv v) := by
  have h : (![0, 1] : Fin 2 → F128) ∘ v = (v : Fin n → F128) := by
    funext i
    change (![0, 1] : Fin 2 → F128) (v i) = ((v i : Fin 2) : F128)
    generalize v i = b
    fin_cases b <;> simp
  rw [h]
  exact MLE_eval_zeroOne v (f ∘ finFunctionFinEquiv)

/-- Summing the term polynomial over the host cube gives the sum over cycle indices. -/
theorem cube_terms {width : ℕ} (rows : Fin (2 ^ admitted.logT) → Fin width → F128)
    (terms : List (FactorTerm admitted width)) :
    cubeSum (termsPolynomial rows terms) = termsSum rows terms := by
  rw [cubeSum, termsSum, ← finFunctionFinEquiv.sum_comp]
  refine Finset.sum_congr rfl fun v _ => ?_
  have hv := eval_vertex v
  simp only [Function.comp_def] at hv ⊢
  simp only [termsPolynomial, map_list_sum, List.map_map, Function.comp_def,
    FactorTerm.polynomial, map_mul, eval_C, map_list_prod, hv]

/-- The joint family sums the individual tensor claims with their sampled coefficients. -/
theorem cube_family {n : ℕ} (claims : Fin n → TensorClaim view) (γ : Fin n → F128)
    (data : O.Data) : cubeSum (familyPolynomial view claims γ data) =
      ∑ i, γ i * ∑ j, ∑ z, (claims i).weight j z * view.cells data j z := by
  simp only [cubeSum, familyPolynomial, map_sum, map_mul, eval_C, eval_vertex]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.mul_sum, ← finFunctionFinEquiv.sum_comp
    (fun j => ∑ z, (claims i).weight j z * view.cells data j z)]

/-- Evaluation over all committed columns gives the continuation value. -/
theorem eval_family {n : ℕ} (claims : Fin n → TensorClaim view) (γ : Fin n → F128)
    (data : O.Data) (point : Fin admitted.logT → F128) :
    eval point (familyPolynomial view claims γ data) =
      familyGrowthValue view claims γ point data := by
  simp only [familyPolynomial, map_sum, map_mul, eval_C, eval_cycleMle, familyGrowthValue,
    committedValuesAt]

/-- Without growth the trace column inclusion enumerates every committed column. -/
private theorem checked_terminal {n : ℕ} (claims : Fin n → TensorClaim view)
    (γ : Fin n → F128) (data : O.Data) (point : Fin admitted.logT → F128)
    (hg : view.grows = false) :
    familyTerm view claims γ point (columnValuesAt view point data) =
      familyGrowthValue view claims γ point data := by
  have hs : view.logTraceSheets = view.logCommittedSheets :=
    le_antisymm view.trace_le (by simpa [TableView.grows] using hg)
  have hw : view.traceColumns = 256 * 2 ^ view.logCommittedSheets := by
    rw [TableView.traceColumns, hs]
  refine Finset.sum_congr rfl fun i _ => congrArg (γ i * ·) ?_
  exact (finCongr hw).sum_comp (fun z => Protocol.EvalContext.mleAt point
    (fun j => (claims i).weight j z) * committedValuesAt view point data z)

/-- Bounding a family summand by any degree at least two leaves it unchanged. -/
theorem bounded_family {n : ℕ} (claims : Fin n → TensorClaim view)
    (γ : Fin n → F128) (data : O.Data) {D : ℕ} (hD : 2 ≤ D) :
    boundedPolynomial D (familyPolynomial view claims γ data) =
      familyPolynomial view claims γ data :=
  ite_eq_left fun round => (family_degree view claims γ data round).trans hD

/-- The first four native claims use the unmodified term polynomials. -/
theorem native_summand (input : ConfiguredInput view shape) (c : MemberCoefficients shape)
    (data : (HostOracle view (familySize shape)).Data) (i : Fin 4) :
    (nativePart view shape input c).summand (Fin.castAdd (checkedCount view shape) i) data =
      termsPolynomial (view.traceRow data.1) (nativeTerms input c i) := by
  simp only [nativePart, Fin.addCases_left, boundedPolynomial]
  exact ite_eq_left (native_degree input c data.1 i)

/-- The fifth native claim, when present, uses the same polynomial as the deferred family. -/
theorem checked_summand (input : ConfiguredInput view shape) (c : MemberCoefficients shape)
    (data : (HostOracle view (familySize shape)).Data) (i : Fin (checkedCount view shape)) :
    (nativePart view shape input c).summand (Fin.natAdd 4 i) data =
      familyPolynomial view input.family c.2.2.2.2 data.1 := by
  simp only [nativePart, Fin.addCases_right]
  exact bounded_family _ _ _ (le_trans (by decide : 2 ≤ 3) (le_max_left _ _))

/-- The native terminals evaluate the summands on the true columns. -/
private theorem native_agree (input : ConfiguredInput view shape) (c : MemberCoefficients shape) :
    NativeTermsAgree (nativePart view shape input c) := by
  intro data point claim
  change Fin (4 + checkedCount view shape) at claim
  induction claim using Fin.addCases with
  | left i =>
    rw [native_summand]
    simp only [nativePart, Fin.addCases_left]
    exact (eval_termsPolynomial view data.1 point _).symm
  | right i =>
    have hg : view.grows = false := by
      by_contra! hn
      have hi := i.isLt
      simp [checkedCount, familyChecked, hn] at hi
    rw [checked_summand]
    simp only [nativePart, Fin.addCases_right]
    exact (checked_terminal _ _ _ _ hg).trans (eval_family _ _ _ _).symm

/-- Only the family can be hosted, and its terminal always defers. -/
theorem host_premises (input : ConfiguredInput view shape) (c : MemberCoefficients shape) :
    PositiveDegrees (nativeShape view shape) (familyShapes view shape) ∧
      deferralCount (familyShapes view shape) ≤ 1 ∧
      TermsAgree (nativePart view shape input c) (familyMembers view shape) := by
  refine ⟨⟨(nativeShape view shape).degrees_pos, fun m _ => m.degrees_pos⟩,
    ?_, native_agree input c, ?_⟩
  · unfold familyShapes
    split <;> simp [deferralCount, familyShape]
  · intro member hm
    have hmem := List.get_mem (familyShapes view shape) member
    have hf : ∀ m ∈ familyShapes view shape, m.defers = true := by
      unfold familyShapes
      split <;> simp [familyShape]
    rw [hf _ hmem] at hm
    contradiction

end BinaryJoltQed.Piop.Reduce.Cycles
