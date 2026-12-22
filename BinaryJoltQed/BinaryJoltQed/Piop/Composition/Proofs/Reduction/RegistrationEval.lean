import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CrossingRegistration

/-!
# Verifier evaluation of crossing registration

The sources compute honest messages. On a complete transcript the verifier uses
the supplied messages, including any message that cuts the interaction short.
The two reservations therefore pass the same checked selections to a common tail.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction Verifier Verifier.Transcript
open Spec.Epoch1 (PlacedHeader)
open Straddle (Family ValueFields)

variable {bundle out : OracleBundle} {Result : Type} {tail : OracleProtocolSpec}
    {frame : PlacedHeader} {family : Family}

private theorem after_eval_congr (stop : Script bundle out Result OracleProtocolSpec.done)
    (left right : Sample frame family → Script bundle out Result tail)
    (same : ∀ sample data tr, (left sample).eval data tr = (right sample).eval data tr)
    (x : Point frame family) (msg : Message family)
    (answer : Option (ValueFields F128)) (checked : decode family msg = answer)
    (data : bundle.Data) (tr : OracleTranscript (afterSpec tail answer)) :
    (afterMessage stop left x msg answer checked).eval data tr =
      (afterMessage stop right x msg answer checked).eval data tr := by
  cases answer with
  | none => rfl
  | some sent =>
    obtain ⟨coefficients, rest⟩ := tr
    exact (accept stop left x msg sent checked coefficients data rest).trans
      ((same ⟨x, msg, sent, checked, coefficients⟩ data rest).trans
        (accept stop right x msg sent checked coefficients data rest).symm)

private theorem cast_eval_congr {p q : OracleProtocolSpec} (same : p = q)
    (left right : Script bundle out Result q)
    (agree : ∀ data tr, left.eval data tr = right.eval data tr) :
    let move := congrArg (Script bundle out Result) same
    ∀ data tr, (move.mpr left).eval data tr = (move.mpr right).eval data tr := by
  subst q
  exact agree

variable {admitted : Admitted} {view : Reduce.Cycles.TableView admitted bundle}
    (placed : Placement view) (s t : Sources bundle)

/-- Occupancy selects a common transcript type. A missing family passes no sample,
and a rejected message reaches the common stop before any coefficient draw. -/
private theorem reserved_eval_congr (family : Family)
    (stop : Script bundle out Result OracleProtocolSpec.done)
    (left right : Selection placed.frame family → Script bundle out Result tail)
    (same : ∀ selection data tr, (left selection).eval data tr = (right selection).eval data tr) :
    ∀ data tr, (reserved placed s family stop left).eval data tr =
      (reserved placed t family stop right).eval data tr := by
  simp only [reserved]
  split <;> rename_i occupied
  · refine cast_eval_congr (p := reservedSpec placed.frame family tail)
      (q := oneSpec placed.frame family tail)
      (by unfold reservedSpec; exact ite_eq_left occupied)
      (one placed s family stop fun sample => left ⟨some sample, occupied.symm⟩)
      (one placed t family stop fun sample => right ⟨some sample, occupied.symm⟩) ?_
    intro data tr
    obtain ⟨x, msg, rest⟩ := tr
    rw [one_eval, one_eval]
    exact after_eval_congr stop (fun sample => left ⟨some sample, occupied.symm⟩)
      (fun sample => right ⟨some sample, occupied.symm⟩)
      (fun sample => same ⟨some sample, occupied.symm⟩)
      x msg (decode family msg) rfl data rest
  · let missing : Selection placed.frame family := ⟨none, (Bool.eq_false_iff.mpr occupied).symm⟩
    exact cast_eval_congr (p := reservedSpec placed.frame family tail)
      (q := tail) (by unfold reservedSpec; exact ite_eq_right occupied)
      (left missing) (right missing) (same missing)

/-- With the placement and continuations fixed, changing the witness sources
preserves the ordered checks, result and output data on every complete transcript.
The continuation may itself fail.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
theorem both_eval_sources (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Selections placed.frame → Script bundle out Result tail)
    (data : bundle.Data) (tr : OracleTranscript (bothSpec placed.frame tail)) :
    (both placed s stop next).eval data tr = (both placed t stop next).eval data tr := by
  unfold both
  refine reserved_eval_congr placed s t .load stop
    (fun load => reserved placed s .store stop fun store => next ⟨load, store⟩)
    (fun load => reserved placed t .store stop fun store => next ⟨load, store⟩) ?_ data tr
  intro load
  exact reserved_eval_congr placed s t .store stop
    (fun store => next ⟨load, store⟩) (fun store => next ⟨load, store⟩) (fun _ _ _ => rfl)

/-- Stopping at the registration boundary exposes only the checked selections.
With identity oracle maps the same selection also chooses the same downstream
verifier, including its query computation and output map. -/
private theorem public_selection (next : Selections placed.frame → Script bundle out Result tail)
    (data : bundle.Data) (tr : OracleTranscript (bothSpec placed.frame OracleProtocolSpec.done)) :
    let stop : Script bundle bundle (Option (Selections placed.frame)) OracleProtocolSpec.done :=
      Choreo.done none (OracleMap.id bundle)
    let keep : Selections placed.frame →
        Script bundle bundle (Option (Selections placed.frame)) OracleProtocolSpec.done :=
      fun xs => Choreo.done (some xs) (OracleMap.id bundle)
    let run := fun src => (both placed src stop keep).eval data tr
    let resume := fun xs => Choreo.oracleVerifier (fun _ : Unit => next xs)
    run s = run t ∧ (run s).2.1.map resume = (run t).2.1.map resume := by
  intro stop keep run resume
  have same : run s = run t := both_eval_sources placed s t stop keep data tr
  exact ⟨same, by rw [same]⟩

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
