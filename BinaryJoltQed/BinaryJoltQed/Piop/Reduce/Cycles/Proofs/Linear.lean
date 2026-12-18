import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Addresses
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Columns
import Mathlib.LinearAlgebra.Pi

/-!
# Linearity of the native claims in the member coefficients

The native claims hold for every coefficient vector exactly when they hold on each coordinate
separately.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Cycles

open Interactive
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open private bits_sum from BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Columns

/-- A function preserving scalar multiples plus a second vector is linear. -/
private def coefficientMap {n : ℕ} (f : (Fin n → F128) → F128)
    (h : ∀ (a : F128) (x y : Fin n → F128), f (a • x + y) = a * f x + f y) :
    (Fin n → F128) →ₗ[F128] F128 := by
  have hadd (x y) : f (x + y) = f x + f y := by simpa using h 1 x y
  have hzero : f 0 = 0 := by
    apply add_left_cancel (a := f 0)
    simpa only [zero_add, add_zero] using (hadd 0 0).symm
  exact { toFun := f, map_add' := hadd, map_smul' := fun a x => by
            simpa [hzero] using h a x 0 }

/-- A linear claim vanishes everywhere if it vanishes on the coordinate vectors. -/
private theorem zero_of_coordinates {n : ℕ} (f : (Fin n → F128) →ₗ[F128] F128)
    (h : ∀ i, f (Pi.single i 1) = 0) (x : Fin n → F128) : f x = 0 := by
  rw [LinearMap.pi_apply_eq_sum_univ]
  refine Finset.sum_eq_zero fun i _ => ?_
  have he : (fun j => if i = j then (1 : F128) else 0) = Pi.single i 1 := by
    funext j
    simp [Pi.single_apply, eq_comm]
  rw [he, h, smul_zero]

variable {admitted : Admitted} {O : OracleBundle} {view : TableView admitted O}
    {shape : BatchShape admitted} (input : ConfiguredInput view shape) (data : O.Data)

/-- The two RAM address errors enter the batch with independent weights. -/
private def ramResidual : (Fin 2 → F128) →ₗ[F128] F128 :=
  coefficientMap (fun γ => termsSum (view.traceRow data) (ramRaProductTerms input.base γ) -
    (γ 0 * input.base.claims.ramRaRead + γ 1 * input.base.claims.ramRaVal)) (by
      intro a x y
      simp only [ram_sum, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      ring)

/-- The five column functionals, including the omitted-digit corrections, are linear in δ. -/
private def bitsResidual : (Fin 5 → F128) →ₗ[F128] F128 :=
  coefficientMap (fun δ => termsSum (view.traceRow data) (bitsReductionTerms input.base δ) -
    bitsReductionInput input.base δ) (by
      intro a x y
      have hw : 256 ≤ view.traceColumns := Nat.le_mul_of_pos_right _ (Nat.two_pow_pos _)
      simp only [bits_sum hw input.base (view.traceRow data), bitsReductionInput,
        Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      ring)

/-- Each additional column functional contributes one coefficient to the bits member. -/
private def addedResidual : (Fin shape.addedCount → F128) →ₗ[F128] F128 :=
  coefficientMap (fun κ => termsSum (view.traceRow data) (addedClaimTerms input.base input.added κ) -
    ∑ i, κ i * (input.added i).value) (by
      intro a x y
      simp only [termsSum, addedClaimTerms, List.map_flatMap, sum_flatMap_fin, List.map_map,
        ← Fin.sum_univ_def, Function.comp_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul,
        add_mul, mul_assoc, Finset.sum_add_distrib, ← Finset.mul_sum]
      ring)

/-- The mirror member is linear in its vector of chunk weights. -/
private def mirrorResidual : (Fin shape.mirror.chunks.card → F128) →ₗ[F128] F128 :=
  coefficientMap (fun μ => termsSum (view.traceRow data)
      (chunkMirrorTerms shape.mirror input.base μ) -
    ∑ k, μ k * Protocol.mirrorTarget (digitPoint input.base (mirrorIndex shape.mirror k))) (by
      intro a x y
      simp only [termsSum, chunkMirrorTerms, List.map_map, ← Fin.sum_univ_def,
        Function.comp_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul, add_mul, mul_assoc,
        Finset.sum_add_distrib, ← Finset.mul_sum]
      ring)

/-- The discrepancy between a native member's true sum and its input claim. -/
def nativeResidual (c : MemberCoefficients shape) (i : Fin 4) : F128 :=
  termsSum (view.traceRow data) (nativeTerms input c i) - nativeInputs input c i

/-- The bytecode discrepancy is independent of the challenge. -/
theorem nativeResidual_zero (c : MemberCoefficients shape) :
    nativeResidual input data c 0 = nativeResidual input data 0 0 := by
  have h (coeff : MemberCoefficients shape) :
      nativeResidual input data coeff 0 =
        termsSum (view.traceRow data) (bytecodeReadCycleTerms input.base) -
          input.base.claims.addressClaim := rfl
  exact (h c).trans (h 0).symm

/-- The RAM member combines its two address claims. -/
private theorem nativeResidual_ram (c : MemberCoefficients shape) :
    nativeResidual input data c 1 = ramResidual input data c.2.2.1 := rfl

/-- Appending the added columns adds their discrepancy to the bits discrepancy. -/
private theorem nativeResidual_bits (c : MemberCoefficients shape) :
    nativeResidual input data c 2 =
      bitsResidual input data c.1 + addedResidual input data c.2.1 := by
  change termsSum (view.traceRow data)
      (bitsReductionTerms input.base c.1 ++ addedClaimTerms input.base input.added c.2.1) -
    (bitsReductionInput input.base c.1 + ∑ i, c.2.1 i * (input.added i).value) = _
  simp only [termsSum, List.map_append, List.sum_append, Finset.sum_add_distrib]
  rw [add_sub_add_comm]
  rfl

/-- The mirror member combines the chunk claims. -/
private theorem nativeResidual_mirror (c : MemberCoefficients shape) :
    nativeResidual input data c 3 = mirrorResidual input data c.2.2.2.1 := rfl

/-- Every challenged native discrepancy preserves addition of coefficient vectors. -/
theorem nativeResidual_add (i : Fin 4) (hi : i ≠ 0) (c d : MemberCoefficients shape) :
    nativeResidual input data (c + d) i = nativeResidual input data c i +
      nativeResidual input data d i := by
  have h : i = 1 ∨ i = 2 ∨ i = 3 := by omega
  rcases h with rfl | rfl | rfl
  · simp only [nativeResidual_ram, Prod.fst_add, Prod.snd_add, map_add]
  · simp only [nativeResidual_bits, Prod.fst_add, Prod.snd_add, map_add]
    exact add_add_add_comm _ _ _ _
  · simp only [nativeResidual_mirror, Prod.fst_add, Prod.snd_add, map_add]

/-- Every challenged native discrepancy preserves scaling of coefficient vectors. -/
theorem nativeResidual_smul (i : Fin 4) (hi : i ≠ 0) (a : F128) (c : MemberCoefficients shape) :
    nativeResidual input data (a • c) i = a * nativeResidual input data c i := by
  have h : i = 1 ∨ i = 2 ∨ i = 3 := by omega
  rcases h with rfl | rfl | rfl
  · simp only [nativeResidual_ram, Prod.smul_fst, Prod.smul_snd, map_smul, smul_eq_mul]
  · simp only [nativeResidual_bits, Prod.smul_fst, Prod.smul_snd, map_smul, smul_eq_mul, mul_add]
  · simp only [nativeResidual_mirror, Prod.smul_fst, Prod.smul_snd, map_smul, smul_eq_mul]

/-- Testing each coordinate separately is equivalent to testing all weighted native claims. -/
theorem inputClaimsHold_iff_residual :
    InputClaimsHold view shape input data ↔
      (∀ c i, nativeResidual input data c i = 0) ∧
      (∀ i, ∑ j, ∑ z, (input.family i).weight j z * view.cells data j z =
        (input.family i).value) := by
  have hram : (∀ k, ramResidual input data (Pi.single k 1) = 0) ↔
      termsSum (view.traceRow data) (ramRaProductTerms input.base (Pi.single 0 1)) =
        input.base.claims.ramRaRead ∧
      termsSum (view.traceRow data) (ramRaProductTerms input.base (Pi.single 1 1)) =
        input.base.claims.ramRaVal := by
    rw [Fin.forall_fin_two]
    simp [ramResidual, coefficientMap, sub_eq_zero]
  have hadd (i : Fin shape.addedCount) :
      addedResidual input data (Pi.single i 1) = 0 ↔
      termsSum (view.traceRow data) (addedClaimTerms input.base input.added (Pi.single i 1)) =
        (input.added i).value := by
    simp [addedResidual, coefficientMap, Pi.single_apply, sub_eq_zero]
  have hm (k : Fin shape.mirror.chunks.card) :
      mirrorResidual input data (Pi.single k 1) = 0 ↔
      termsSum (view.traceRow data) (chunkMirrorTerms shape.mirror input.base (Pi.single k 1)) =
        Protocol.mirrorTarget (digitPoint input.base (mirrorIndex shape.mirror k)) := by
    simp [mirrorResidual, coefficientMap, Pi.single_apply, sub_eq_zero]
  constructor
  · rintro ⟨hbc, hr, hv, hb, ha, hf, hmirror⟩
    refine ⟨fun c i => ?_, hf⟩
    have hi : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 := by omega
    rcases hi with rfl | rfl | rfl | rfl
    · exact sub_eq_zero.mpr hbc
    · exact zero_of_coordinates _ (hram.mpr ⟨hr, hv⟩) _
    · rw [nativeResidual_bits, zero_of_coordinates (bitsResidual input data)
        (fun k => sub_eq_zero.mpr (hb k)), zero_of_coordinates (addedResidual input data)
        (fun k => (hadd k).mpr (ha k)), add_zero]
    · exact zero_of_coordinates _ (fun k => (hm k).mpr (hmirror k)) _
  · rintro ⟨h, hf⟩
    obtain ⟨hr, hv⟩ := hram.mp (fun k => h (0, 0, Pi.single k 1, 0, 0) 1)
    refine ⟨sub_eq_zero.mp (h 0 0), hr, hv, ?_, ?_, hf, ?_⟩
    · intro k
      have hb := h (Pi.single k 1, 0, 0, 0, 0) 2
      rw [nativeResidual_bits, map_zero, add_zero] at hb
      exact sub_eq_zero.mp hb
    · intro k
      have ha := h (0, Pi.single k 1, 0, 0, 0) 2
      rw [nativeResidual_bits, map_zero, zero_add] at ha
      exact (hadd k).mp ha
    · exact fun k => (hm k).mp (h (0, 0, 0, Pi.single k 1, 0) 3)

end BinaryJoltQed.Piop.Reduce.Cycles
