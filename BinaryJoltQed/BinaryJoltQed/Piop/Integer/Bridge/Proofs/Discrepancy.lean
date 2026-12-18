import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Certificate
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Record

/-!
# Discrepancies in the joint record and read challenge

The two folded claims use the same challenge vector. Varying its blocks independently recovers
the individual record claims and residuals.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge.DiscrepancyProofs

open Interactive Hosted MvPolynomial Verifier.Transcript
open private direct_read liveMask_vertex from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Record

variable {O : OracleBundle} (v : BridgeView O) (c : PointerCertificateView v)
  (w : Fin v.sourceCount → Fin (2 ^ v.logRecords) → Fin (2 ^ wordBits) → F128)
  (b : Fin wordBits → F128) (p : Fin v.logT → F128) (data : O.Data)
  (d : Fin (pointerDrawCount v c) → F128)

/-- Off the certified language, retain the residual term of each record. -/
private lemma vertex (i : Fin (2 ^ v.logRecords)) :
    eval (bitVertex i) (recordSummand v c w b p d data) =
      (recordWeightTable w b (gatherCoefficients d) i +
        coverageCoefficient d * (if i.val < v.live then 1 else 0)) * digitProduct c data p i +
      cubeWeight (certificatePoint d) i * pointerResidual c data p (mirrorCoefficients d) i := by
  simp only [recordSummand, pointerResidual, PointerCertificateView.residual, map_add, map_mul,
    map_prod, map_one, map_sum, aeval_X, aeval_C, algebraMap_eq, eval_C, eval_X, Option.elim,
    eval_tableExtension_vertex, liveMask_vertex _ v.live_le, digitProduct,
    direct_read v c p data (mirrorCoefficients d)]

/-- The actual record sums of the pushed weights. -/
private def pushed (s : Fin v.sourceCount) : F128 :=
  ∑ i, weightAtBit (w s) b i * digitProduct c data p i

/-- Coverage counts only the live records. -/
private def count : F128 :=
  ∑ i : Fin (2 ^ v.logRecords), if i.val < v.live then digitProduct c data p i else 0

/-- Exchange the record and source sums and interpolate the residuals at the drawn point. -/
private lemma total :
    cubeSum (recordSummand v c w b p d data) =
      recordInputClaim d (pushed v c w b p data) (count v c p data) +
      multilinearAt (certificatePoint d) (pointerResidual c data p (mirrorCoefficients d)) := by
  rw [cubeSum_eq_sum, recordInputClaim]
  simp only [vertex, recordWeightTable, add_mul, Finset.sum_add_distrib, Finset.sum_mul, pushed,
    count, Finset.mul_sum, mul_assoc, multilinearAt]
  rw [Finset.sum_comm]
  simp only [ite_mul, one_mul, zero_mul, mul_ite, mul_zero]

/-- A linear combination in a block of the shared challenge. -/
private def linear {n k : ℕ} (f : Fin k → Fin n) (a : Fin k → F128) :=
  ∑ i, X (f i) * C (a i)

/-- A linear combination has degree at most one even for an empty block. -/
private lemma linear_le {n k : ℕ} (f : Fin k → Fin n) (a : Fin k → F128) :
    (linear f a).totalDegree ≤ 1 := by
  refine totalDegree_finsetSum_le fun i _ => (totalDegree_mul _ _).trans ?_
  simp

/-- Each factor of a cube weight costs at most one degree. -/
private lemma weight_le (n i : ℕ) : (cubeWeightPolynomial n i).totalDegree ≤ n := by
  refine (totalDegree_finsetProd _ _).trans ?_
  apply le_trans _ (show (∑ _ : Fin n, 1 : ℕ) ≤ n by simp)
  refine Finset.sum_le_sum fun j _ => ?_
  split
  · simp
  · exact (totalDegree_sub _ _).trans (by simp)

/-- Each of the four blocks of the pointer draw can be set independently. -/
private lemma split_draw (g : Fin v.sourceCount → F128) (β : F128)
    (τ : Fin v.logRecords → F128) (m : Fin c.mirrorCount → F128) :
    ∃ x : Fin (pointerDrawCount v c) → F128, gatherCoefficients x = g ∧
      coverageCoefficient x = β ∧ certificatePoint x = τ ∧ mirrorCoefficients x = m := by
  refine ⟨Fin.append g (Fin.append (fun _ : Fin 1 => β) (Fin.append τ m)), ?_⟩
  simp [funext_iff, gatherCoefficients, coverageCoefficient, certificatePoint, mirrorCoefficients]

/-- Vanishing on all challenge vectors forces each record claim and each residual. -/
private lemma recover {a : Fin v.sourceCount → F128} {y : F128}
    (h : ∀ d : Fin (pointerDrawCount v c) → F128,
      recordInputClaim d a y =
        multilinearAt (certificatePoint d) (pointerResidual c data p (mirrorCoefficients d))) :
    (∀ s, a s = 0) ∧ y = 0 ∧ PointerCertified c data p := by
  have all (g : Fin v.sourceCount → F128) (β : F128) (i : Fin (2 ^ v.logRecords)) (m) :
      (∑ s, g s * a s) + β * y = pointerResidual c data p m i := by
    obtain ⟨x, hg, hb, ht, hm⟩ := split_draw v c g β (bitVertex i) m
    simpa only [recordInputClaim, hg, hb, ht, hm, ← eval_tableExtension,
      eval_tableExtension_vertex] using h x
  have cert : PointerCertified c data p := fun m i => by simpa using (all 0 0 i m).symm
  let i : Fin (2 ^ v.logRecords) := ⟨0, Nat.two_pow_pos _⟩
  refine ⟨fun s => ?_, ?_, cert⟩
  · simpa [ite_mul, cert 0 i] using all (fun j => if j = s then 1 else 0) 0 i 0
  · simpa [cert 0 i] using all 0 1 i 0

/-- Express the errors in the two folded claims on the same challenge space. -/
theorem preparation_discrepancy_bound : PreparationDiscrepancyBound := by
  intro O v c w b p n reads input data y hcheck hbad
  let a := input.pushed - pushed v c w b p data
  let z := y - count v c p data
  let e := input.reads - fun j => readValue v data b p (reads j)
  choose coeff hc using fun i =>
    ((CertificateProofs.pointer_residual_degrees v c data).2 i).2 p
  let N := pointerDrawCount v c + n
  let g : Fin v.sourceCount → Fin N := fun s => Fin.castAdd n (Fin.castAdd _ s)
  let t : Fin N := Fin.castAdd n (Fin.natAdd v.sourceCount (Fin.castAdd _ 0))
  let f : Fin v.logRecords → Fin N := fun j =>
    Fin.castAdd n (Fin.natAdd v.sourceCount (Fin.natAdd 1 (Fin.castAdd _ j)))
  let m : Fin c.mirrorCount → Fin N := fun j =>
    Fin.castAdd n (Fin.natAdd v.sourceCount (Fin.natAdd 1 (Fin.natAdd _ j)))
  let R := linear g a + X t * C z - ∑ i : Fin (2 ^ v.logRecords),
    rename f (cubeWeightPolynomial v.logRecords i) * linear m (coeff i)
  let S := linear (Fin.natAdd (pointerDrawCount v c)) e
  have hr (x : Fin N → F128) :
      let d := x ∘ Fin.castAdd n
      eval x R = recordInputClaim d a z -
        multilinearAt (certificatePoint d) (pointerResidual c data p (mirrorCoefficients d)) := by
    dsimp only
    simp only [R, linear, map_sub, map_add, map_sum, map_mul, eval_X, eval_C, eval_rename,
      eval_cubeWeightPolynomial, recordInputClaim, multilinearAt, hc]
    simp only [mul_comm (coeff _ _)]
    rfl
  have hs (x : Fin N → F128) :
      eval x S = ∑ j, x (Fin.natAdd (pointerDrawCount v c) j) * e j := by
    simp [S, linear]
  refine ⟨R, S, ?_, linear_le _ _, ?_, ?_⟩
  · refine (totalDegree_sub _ _).trans (max_le ?_ ?_)
    · refine (totalDegree_add _ _).trans (max_le ((linear_le _ _).trans (by omega))
        ((totalDegree_mul _ _).trans ?_))
      simp
    · exact totalDegree_finsetSum_le fun i _ => (totalDegree_mul _ _).trans
        (Nat.add_le_add ((totalDegree_rename_le _ _).trans (weight_le _ _)) (linear_le _ _))
  · by_contra! h
    have zero (d : Fin (pointerDrawCount v c) → F128) :
        recordInputClaim d a z =
          multilinearAt (certificatePoint d) (pointerResidual c data p (mirrorCoefficients d)) := by
      have he := hr (Fin.append d (0 : Fin n → F128))
      rw [h.1, map_zero, show Fin.append d (0 : Fin n → F128) ∘ Fin.castAdd n = d by
        ext; simp] at he
      exact sub_eq_zero.mp he.symm
    obtain ⟨ha, hz, cert⟩ := recover v c p data zero
    apply hbad
    refine ⟨fun s => sub_eq_zero.mp (ha s), ?_, fun j => ?_, cert⟩
    · rw [sub_eq_zero.mp hz] at hcheck
      exact hcheck
    · have he := hs (Fin.append (0 : Fin (pointerDrawCount v c) → F128)
        (fun i => if i = j then 1 else 0))
      rw [h.2, map_zero] at he
      exact sub_eq_zero.mp (show e j = 0 by simpa [ite_mul] using he.symm)
  · intro x
    dsimp only
    rw [hr, hs, total]
    constructor
    · simp only [recordInputClaim, a, z, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib]
      abel
    · simp only [e, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib, columnValue, Function.comp_apply]

end BinaryJoltQed.Piop.Integer.Bridge.DiscrepancyProofs
