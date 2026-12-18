import BinaryJoltQed.Piop.Reduce.Cycles.Statements

/-!
# Degrees of the cycle summands

Each family term has degree at most two in each cycle variable, and all four native members
satisfy the common round bound.
-/

namespace BinaryJoltQed.Piop.Reduce.Cycles

open Interactive MvPolynomial
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Reduce.Cycles (degree)

variable {admitted : Admitted} {O : OracleBundle} {width : ℕ}

/-- Each factor contributes at most one to the degree in a cycle variable. -/
private theorem factors_degree (rows : Fin (2 ^ admitted.logT) → Fin width → F128)
    (round : Fin admitted.logT) (factors : List (CycleFactor admitted width)) :
    degreeOf round (factors.map fun f => cycleMle (f.table rows)).prod ≤ factors.length := by
  induction factors with
  | nil => simp
  | cons f fs ih =>
    rw [List.map_cons, List.prod_cons, List.length_cons, Nat.add_comm]
    exact (degreeOf_mul_le _ _ _).trans (Nat.add_le_add (MLE_degreeOf _ _) ih)

/-- A uniform bound on the number of factors bounds the degree of the sum. -/
private theorem terms_degree (rows : Fin (2 ^ admitted.logT) → Fin width → F128)
    (round : Fin admitted.logT) (terms : List (FactorTerm admitted width)) (D : ℕ)
    (h : ∀ term ∈ terms, term.2.length ≤ D) :
    degreeOf round (termsPolynomial rows terms) ≤ D := by
  unfold termsPolynomial
  induction terms with
  | nil => simp
  | cons term terms ih =>
    rw [List.map_cons, List.sum_cons]
    refine (degreeOf_add_le _ _ _).trans (max_le ?_ (ih fun t ht => h t (List.mem_cons_of_mem _ ht)))
    unfold FactorTerm.polynomial
    refine (degreeOf_mul_le _ _ _).trans ?_
    rw [degreeOf_C, zero_add]
    exact (factors_degree rows round _).trans (h term List.mem_cons_self)

/-- The address terms use one cycle weight and one factor per chunk. -/
private theorem native_length {view : TableView admitted O} {shape : BatchShape admitted}
    (input : ConfiguredInput view shape) (coefficients : MemberCoefficients shape)
    (member : Fin 4) (term : FactorTerm admitted view.traceColumns)
    (h : term ∈ nativeTerms input coefficients member) : term.2.length ≤ degree admitted := by
  have hThree : 3 ≤ degree admitted := le_max_left _ _
  have hTwo : 2 ≤ degree admitted := le_trans (by decide : 2 ≤ 3) hThree
  fin_cases member
  · change term ∈ bytecodeReadCycleTerms input.base at h
    simp only [bytecodeReadCycleTerms, List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with rfl | rfl | rfl | rfl | rfl <;>
      simp only [List.length_cons, bytecodeChunkFactors, List.length_map, List.length_finRange] <;>
      rw [Nat.add_comm] <;> exact le_trans (le_max_left _ _) (le_max_right _ _)
  · change term ∈ ramRaProductTerms input.base coefficients.2.2.1 at h
    simp only [ramRaProductTerms, List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with rfl | rfl <;>
      simp only [List.length_cons, ramChunkFactors, List.length_map, List.length_finRange] <;>
      rw [Nat.add_comm] <;> exact le_trans (le_max_right _ _) (le_max_right _ _)
  · change term ∈ bitsReductionTerms input.base coefficients.1 ++
      addedClaimTerms input.base input.added coefficients.2.1 at h
    rcases List.mem_append.mp h with hb | ha
    · obtain ⟨y, _, hy⟩ := List.mem_flatMap.mp hb
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hy
      rcases hy with rfl | rfl <;> exact hTwo
    · obtain ⟨i, _, hi⟩ := List.mem_flatMap.mp ha
      obtain ⟨y, _, rfl⟩ := List.mem_map.mp hi
      exact hTwo
  · change term ∈ chunkMirrorTerms shape.mirror input.base coefficients.2.2.2.1 at h
    obtain ⟨k, _, rfl⟩ := List.mem_map.mp h
    exact hThree

/-- Each tensor term multiplies two multilinear extensions. -/
theorem family_degree (view : TableView admitted O) {count : ℕ}
    (claims : Fin count → TensorClaim view) (γ : Fin count → F128) (data : O.Data)
    (round : Fin admitted.logT) : degreeOf round (familyPolynomial view claims γ data) ≤ 2 := by
  refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun i _ => ?_)
  refine (degreeOf_mul_le _ _ _).trans ?_
  rw [degreeOf_C, zero_add]
  refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun z _ => ?_)
  exact (degreeOf_mul_le _ _ _).trans (Nat.add_le_add (MLE_degreeOf _ _) (MLE_degreeOf _ _))

/-- The four native members satisfy the common round bound. -/
theorem native_degree {view : TableView admitted O} {shape : BatchShape admitted}
    (input : ConfiguredInput view shape) (coefficients : MemberCoefficients shape)
    (data : O.Data) (member : Fin 4) (round : Fin admitted.logT) :
    degreeOf round (termsPolynomial (view.traceRow data) (nativeTerms input coefficients member)) ≤
      degree admitted :=
  terms_degree _ _ _ _ (native_length input coefficients member)

end BinaryJoltQed.Piop.Reduce.Cycles
