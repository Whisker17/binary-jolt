import BinaryJoltQed.Piop.Hosted.Statements

/-!
# Degree and recovery of the scheduled messages

The verifier recovers the omitted linear coefficient and decodes each message within the degree
bound for its round.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Hosted

open Sumcheck Verifier.Transcript
open Sumcheck.Impl.Representation (Message)

/-- With a positive bound, the omitted index is the linear coefficient. -/
private lemma linearIndex {bound : ℕ} (h : 1 ≤ bound) :
    (1 : Fin (bound + 1)).val = 1 :=
  Nat.mod_eq_of_lt (show 1 < bound + 1 by omega)

/-- Skipping the linear coefficient leaves the constant term first. -/
private lemma skipLinear {bound : ℕ} (h : 1 ≤ bound) (i : Fin bound) :
    ((1 : Fin (bound + 1)).succAbove i).val = if i.val = 0 then 0 else i.val + 1 := by
  have hOne := linearIndex h
  split
  · rw [Fin.succAbove_of_castSucc_lt _ _ (by
      simp only [Fin.lt_def, Fin.val_castSucc, hOne]; omega)]
    exact ‹i.val = 0›
  · rw [Fin.succAbove_of_le_castSucc _ _ (by
      simp only [Fin.le_def, Fin.val_castSucc, hOne]; omega)]
    rfl

/-- Zero padding an honest scheduled message gives the full omitted-coefficient message. -/
private lemma paddedEncode {bound d : ℕ} (hd : 1 ≤ d) (hb : d ≤ bound)
    (g : Message F128 bound) (hg : g.val.degree ≤ (d : WithBot ℕ)) :
    (fun i : Fin bound => if hi : i.val < d then (scheduledCodec bound d).encode g ⟨i, hi⟩
      else 0) = (Codec.omitCoeff (1 : Fin (bound + 1))).encode g := by
  funext i
  rw [Codec.omitCoeff_encode, skipLinear (hd.trans hb)]
  split
  · rfl
  · rw [ite_eq_right (by omega)]
    exact (Message.coeff_eq_zero_of_lt (⟨g.val, hg⟩ : Message F128 d) (by omega)).symm

/-- Every scheduled message decodes within the round degree, even for a false claim. -/
theorem decodedDegree (bound d : ℕ) (hd : 1 ≤ d) (hb : d ≤ bound)
    (claim : F128) (msg : Fin d → F128) :
    ((scheduledCodec bound d).decode (Rule.grid (![0, 1] : Fin 2 → F128)) claim msg).val.degree ≤
      (d : WithBot ℕ) := by
  rw [CompPoly.CPolynomial.degree_le_iff_coeff_zero]
  intro k hk
  have hdk : d < k := by exact_mod_cast hk
  by_cases h : bound < k
  · exact Message.coeff_eq_zero_of_lt _ h
  let i : Fin bound := ⟨k - 1, by omega⟩
  have hi : d ≤ i.val := by dsimp [i]; omega
  have he : ((1 : Fin (bound + 1)).succAbove i).val = k := by
    rw [skipLinear (hd.trans hb), ite_eq_right (by omega)]
    dsimp [i]
    omega
  rw [← he]
  unfold scheduledCodec
  dsimp only
  rw [Codec.omitCoeff_decode_coeff_succAbove, dite_eq_right (not_lt.mpr hi)]

/-- ArkLib's Boolean rule recovers the missing coefficient after zero padding. -/
theorem codecRecovers : ScheduledCodecRecovers := by
  constructor
  · intro bound d hd hb g hg
    have hj : (1 : Fin (bound + 1)) ≠ 0 := by
      apply Fin.val_ne_zero_iff.mp
      rw [linearIndex (hd.trans hb)]
      decide
    have hLaw := (Codec.omitCoeff_lawful_iff (1 : Fin (bound + 1))
      (Rule.grid (![0, 1] : Fin 2 → F128))).mpr (Rule.coeffWeight_boolean_of_ne_zero hj)
    exact (congrArg ((Codec.omitCoeff (1 : Fin (bound + 1))).decode
      (Rule.grid (![0, 1] : Fin 2 → F128)) ((Rule.grid ![0, 1]).apply g))
      (paddedEncode hd hb g hg)).trans (hLaw g)
  · intro source target g hg
    exact Message.val_ofFn_coeff g.val hg

end BinaryJoltQed.Piop.Hosted
