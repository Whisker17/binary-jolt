import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Composition
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.HostOutput
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Linear

/-!
# The member challenge of the final cycle reduction

The coefficient draw preserves every true input and maps a false input to true member claims
with probability at most $2^{-128}$.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Cycles

open scoped ENNReal
open Interactive Hosted OracleComp
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

variable {admitted : Admitted} {O : OracleBundle} {view : TableView admitted O}
  {shape : BatchShape admitted}

/-- The input claims after sampling the member coefficients and attaching the family context. -/
def afterDraw (view : TableView admitted O) (shape : BatchShape admitted)
    (c : MemberCoefficients shape) : Set (ConfiguredInput view shape × O.Data) :=
  {x | (hostClaims view shape x.1 c, x.2, x.1.family, c.2.2.2.2) ∈
    hostInputLanguage (nativePart view shape x.1 c) (familyMembers view shape)}

variable (input : ConfiguredInput view shape) (data : O.Data)

/-- The tensor discrepancy is a linear functional on the whole challenge space. -/
private def tensorResidual : MemberCoefficients shape →ₗ[F128] F128 where
  toFun c := ∑ i, c.2.2.2.2 i *
    ((∑ j, ∑ z, (input.family i).weight j z * view.cells data j z) - (input.family i).value)
  map_add' x y := by simp only [Prod.snd_add, Pi.add_apply, add_mul, Finset.sum_add_distrib]
  map_smul' a x := by
    simp only [Prod.smul_snd, Pi.smul_apply, smul_eq_mul, mul_assoc, Finset.mul_sum, RingHom.id_apply]

/-- The host checks the same tensor discrepancy in both placements of the joint family. -/
private theorem tensor_iff (c : MemberCoefficients shape) :
    familyInput input.family c.2.2.2.2 =
      cubeSum (familyPolynomial view input.family c.2.2.2.2 data) ↔
    tensorResidual input data c = 0 := by
  rw [cube_family, eq_comm, ← sub_eq_zero, familyInput]
  simp only [tensorResidual, LinearMap.coe_mk, AddHom.coe_mk, mul_sub, Finset.sum_sub_distrib]

/-- The optional family occurs exactly once when live, and has zero discrepancy when absent. -/
private theorem placements (c : MemberCoefficients shape) :
    ((∀ _ : Fin (checkedCount view shape), tensorResidual input data c = 0) ∧
      (familyDeferred view shape = true → tensorResidual input data c = 0)) ↔
    tensorResidual input data c = 0 := by
  refine ⟨fun h => ?_, fun h => ⟨fun _ => h, fun _ => h⟩⟩
  by_cases live : shape.familyCount.isSome = true
  · cases hg : view.grows with
    | false => exact h.1 ⟨0, by simp [checkedCount, familyChecked, live, hg]⟩
    | true => exact h.2 (by simp [familyDeferred, live, hg])
  · have hn : familySize shape = 0 := by
      unfold familySize
      cases he : shape.familyCount <;> simp_all
    have : IsEmpty (Fin (familySize shape)) := by rw [hn]; infer_instance
    simp [tensorResidual]

/-- Split the checked tensor, when present, from the four native identities. -/
private theorem native_input_iff (c : MemberCoefficients shape) :
    (∀ i, Fin.append (nativeInputs input c)
      (fun _ : Fin (checkedCount view shape) => familyInput input.family c.2.2.2.2) i =
      cubeSum ((nativePart view shape input c).summand i (data, input.family, c.2.2.2.2))) ↔
    (∀ i, nativeResidual input data c i = 0) ∧
      ∀ _ : Fin (checkedCount view shape), tensorResidual input data c = 0 := by
  let d : (HostOracle view (familySize shape)).Data := (data, input.family, c.2.2.2.2)
  let native := nativePart view shape input c
  let claims := Fin.append (nativeInputs input c)
    (fun _ : Fin (checkedCount view shape) => familyInput input.family c.2.2.2.2)
  have left (i : Fin 4) : claims (Fin.castAdd _ i) =
      cubeSum (native.summand (Fin.castAdd _ i) d) ↔ nativeResidual input data c i = 0 := by
    unfold claims native
    erw [Fin.append_left, native_summand, cube_terms]
    exact eq_comm.trans sub_eq_zero.symm
  have right (i : Fin (checkedCount view shape)) : claims (Fin.natAdd 4 i) =
      cubeSum (native.summand (Fin.natAdd 4 i) d) ↔ tensorResidual input data c = 0 := by
    unfold claims native
    rw [Fin.append_right, checked_summand]
    exact tensor_iff input data c
  change (∀ i, claims i = cubeSum (native.summand i d)) ↔ _
  exact ⟨fun h => ⟨fun i => (left i).mp (h _), fun i => (right i).mp (h _)⟩,
    fun h => Fin.addCases (fun i => (left i).mpr (h.1 i)) (fun i => (right i).mpr (h.2 i))⟩

/-- The host language is exactly the simultaneous vanishing of the sampled discrepancies. -/
theorem afterDraw_iff (c : MemberCoefficients shape) :
    (input, data) ∈ afterDraw view shape c ↔
      (∀ i, nativeResidual input data c i = 0) ∧ tensorResidual input data c = 0 := by
  let d : (HostOracle view (familySize shape)).Data := (data, input.family, c.2.2.2.2)
  let native := nativePart view shape input c
  let claims := Fin.append (nativeInputs input c)
    (fun _ : Fin (checkedCount view shape) => familyInput input.family c.2.2.2.2)
  let hosted := fun _ : Fin (familyShapes view shape).length => familyInput input.family c.2.2.2.2
  change ((∀ i, Fin.append claims hosted (Fin.castAdd _ i) = cubeSum (native.summand i d)) ∧
    ∀ i, Fin.append claims hosted (Fin.natAdd _ i) =
      cubeSum (((familyMembers view shape) i).summand d)) ↔ _
  simp only [Fin.append_left, Fin.append_right]
  have hfamily := (deferred_input_iff input c data).trans
    (imp_congr_right fun _ => tensor_iff input data c)
  exact (and_congr (native_input_iff input data c) hfamily).trans
    (and_assoc.trans (and_congr_right fun _ => placements input data c))

/-- True input claims remain true for every coefficient vector. -/
theorem afterDraw_of_input (h : InputClaimsHold view shape input data) (c : MemberCoefficients shape) :
    (input, data) ∈ afterDraw view shape c := by
  obtain ⟨hn, ht⟩ := (inputClaimsHold_iff_residual input data).mp h
  refine (afterDraw_iff input data c).mpr ⟨hn c, ?_⟩
  simp [tensorResidual, ht]

/-- A false member claim forces a nonzero linear functional to vanish, or fails unconditionally. -/
theorem draw_bound (x : ConfiguredInput view shape × O.Data) (hx : x ∉ inputLanguage view shape) :
    Pr{let c ← $ᵗ (MemberCoefficients shape)}[x ∈ afterDraw view shape c] ≤
      (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  obtain ⟨record, d⟩ := x
  change ¬InputClaimsHold view shape record d at hx
  rw [inputClaimsHold_iff_residual] at hx
  by_cases hn : ∀ c i, nativeResidual record d c i = 0
  · obtain ⟨i, hi⟩ := not_forall.mp (fun ht => hx ⟨hn, ht⟩)
    have hne : ∃ c, tensorResidual record d c ≠ 0 := by
      refine ⟨(0, 0, 0, 0, Pi.single i 1), ?_⟩
      simpa [tensorResidual, Pi.single_apply, sub_eq_zero] using hi
    exact le_trans (prEvent_mono _ _ _ (fun c hc => ((afterDraw_iff record d c).mp hc).2))
      (linear_zero_bound _ hne)
  · push Not at hn
    obtain ⟨c, i, hi⟩ := hn
    by_cases hz : i = 0
    · subst i
      refine le_of_eq_of_le (prEvent_eq_zero_of_forall_not _ _ ?_) zero_le
      intro a ha
      rw [nativeResidual_zero] at hi
      exact hi ((nativeResidual_zero record d a).symm.trans (((afterDraw_iff record d a).mp ha).1 0))
    · let l : MemberCoefficients shape →ₗ[F128] F128 :=
        { toFun := fun a => nativeResidual record d a i
          map_add' := nativeResidual_add record d i hz
          map_smul' := nativeResidual_smul record d i hz }
      exact le_trans (prEvent_mono _ _ _ (fun a ha => ((afterDraw_iff record d a).mp ha).1 i))
        (linear_zero_bound l ⟨c, hi⟩)

end BinaryJoltQed.Piop.Reduce.Cycles
