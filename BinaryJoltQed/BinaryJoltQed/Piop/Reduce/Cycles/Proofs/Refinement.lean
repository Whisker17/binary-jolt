import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Addresses
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Columns

/-!
# Proofs of agreement with the executable verifier and of the interface

## Main definitions

None.

## Main statements

* `reduceCycles_refines`: proof of `ReduceCyclesRefines`.
* `reduceCycles_decision_agreement`: proof of `ReduceCyclesDecisionAgreement`.
* `reduceCycles_base_hosts_no_members`: proof of `ReduceCyclesBaseHostsNoMembers`.
* `reduceCycles_update_keeps`: proof of `ReduceCyclesUpdateKeeps`.
* `reduceCycles_input_claims_iff`: proof of `ReduceCyclesInputClaimsIff`.
-/

namespace BinaryJoltQed.Piop.Reduce.Cycles

open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Stages
open BinaryJoltQed.Verifier.Stages.Reduce.Cycles

/-- Absorbing claims or columns consumes no replay challenge. -/
private theorem absorb_replay (xs challenges : List F128) :
    (absorbValues (ε := StageError) xs).runReplay challenges = .ok ((), challenges) := by
  induction xs with
  | nil => rfl
  | cons _ _ ih => exact ih

/-- Every accepting replay of the executable verifier passes every check of the RV64I
`reduceCycles` with the same outputs. -/
theorem reduceCycles_refines : ReduceCyclesRefines := by
  intro adm i m challenges d o B unused hrun
  obtain ⟨⟨_, _, hrounds⟩, rfl⟩ := run_replay hrun
  obtain ⟨hchecks, hout⟩ := protocol_evaluation i m d B
  exact ⟨hchecks.mpr (rounds_claimChain hrounds), congrArg Prod.fst hout, congrArg Prod.snd hout⟩

/-- Once the executable verifier has drawn its challenges, it accepts exactly when the RV64I
`reduceCycles` does, and otherwise rejects at the final check. -/
theorem reduceCycles_decision_agreement : ReduceCyclesDecisionAgreement := by
  intro adm i m B d finalClaim challenges afterCoeffs afterBatch unused hcoeff hbatch hrounds
  have hchecks := (protocol_evaluation i m d B).1
  have hfinal : claims i m d (Fin.last _) = finalClaim := rounds_claimChain hrounds
  rw [hfinal] at hchecks
  dsimp only
  simp only [List.all_eq_true, hchecks]
  unfold run sumcheck
  simp only [FS.runReplay_bind, hcoeff, absorb_replay, hbatch, hrounds, pure, FS.runReplay]
  split
  · rw [FS.runReplay_bind, absorb_replay]
    rfl
  · rfl

/-- The RV64I batch has four native claims and no hosted member. -/
theorem reduceCycles_base_hosts_no_members : ReduceCyclesBaseHostsNoMembers :=
  fun _ => ⟨rfl, rfl⟩

/-- The update keeps the record and the output. -/
theorem reduceCycles_update_keeps : ReduceCyclesUpdateKeeps :=
  fun _ _ => ⟨rfl, rfl⟩

/-- All mirror factors read only sheet zero, even when the table has additional sheets. -/
private theorem mirror_sheet {adm : Admitted} {w : ℕ} (M : MirrorSet adm.widths)
    (i : StageInput adm) (rows : Fin (2 ^ adm.logT) → Fin w → F128) (μ : Fin M.chunks.card → F128) :
    termsSum rows (chunkMirrorTerms M i μ) =
      termsSum (fun j => sheetZero (rows j)) (chunkMirrorTerms M i μ) := by
  simp only [termsSum, chunkMirrorTerms, List.map_map, Function.comp_def, List.map_cons,
    List.map_nil, CycleFactor.table, sheet_self]

/-- The input claims of a projected record are the canonical openings, the added and tensor
claims, and the evaluated mirror residuals. -/
theorem reduceCycles_input_claims_iff : ReduceCyclesInputClaimsIff := by
  intro adm O R view shape upstream r data
  let i := (projectInput upstream r).base
  let rows := view.traceRow data
  have hw : 256 ≤ view.traceColumns := by
    unfold TableView.traceColumns
    exact Nat.le_mul_of_pos_right _ (Nat.two_pow_pos _)
  have hmirror (k : Fin shape.mirror.chunks.card) :=
    mirrorClaim_iff_residualEval adm shape.mirror i (fun j => sheetZero (rows j)) k
  dsimp only [InputClaimsHold, CanonicalClaimsHold]
  have hcolumns := bits_claims hw i rows
  dsimp only at hcolumns
  rw [bytecode_sum, ram_sum, ram_sum, hcolumns]
  simp only [Pi.single_eq_same, Pi.single_eq_of_ne (by decide : (0 : Fin 2) ≠ 1),
    Pi.single_eq_of_ne (by decide : (1 : Fin 2) ≠ 0), one_mul, zero_mul, zero_add, add_zero,
    added_sum]
  constructor
  · rintro ⟨hbc, hr, hv, hbits, hadded, hfamily, hm⟩
    exact ⟨⟨hbc.symm, hr.symm, hv.symm, hbits⟩, fun k => (hadded k).symm,
      fun k => (hfamily k).symm, fun k => (hmirror k).mp
        ((mirror_sheet shape.mirror i rows _).symm.trans (hm k))⟩
  · rintro ⟨⟨hbc, hr, hv, hbits⟩, hadded, hfamily, hm⟩
    exact ⟨hbc.symm, hr.symm, hv.symm, hbits, fun k => (hadded k).symm,
      fun k => (hfamily k).symm, fun k =>
        (mirror_sheet shape.mirror i rows _).trans ((hmirror k).mpr (hm k))⟩

end BinaryJoltQed.Piop.Reduce.Cycles
