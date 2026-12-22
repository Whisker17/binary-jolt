import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RouteCycles
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.UnreservedVerifier

/-!
# Public verification with crossing pointers from the witness

With no integer reservation, the public verifier has fixed crossing pointers.
At any transcript its checks and output agree with those of the reader routed
by the first sheet message. Only this latter route gets live agreement.

For the honest interaction the prover can choose that route from its input
before sending the sheets. The attachment and bind support rules identify
the sent witness and the supported local play, including its verdict. The
verifier comparison changes neither the prover nor the transcript.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.PublicTransfer

open Interactive Interaction OracleComp PFunctor Verifier.Transcript
open Spec.Epoch1 (Shape Instance)
open Commitment (Bundle reader)
open CrossingRegistration
open UnreservedVerifier (defaultRun zeroRoute spec)

variable {s : Shape} (off : s.placement.integer = none) (i : Instance s)
    (d : OracleBundle.empty.Data) (tr : OracleTranscript (spec s))

/-- Transport every ordered check and the final pair, even on rejection.
The same first message supplies the route for all selections.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
theorem eval_at :
    (defaultRun off i).eval d tr =
        (UnreservedVerifier.run off (RunSlots.routeAt i tr.1) i).eval d tr ∧
      ∀ xs : Selections i.frame,
        CrossingWeight.Route
          (ResumeCycles.plan off i (RunSlots.routeAt i tr.1) xs).source tr.1 := by
  obtain ⟨same, routes⟩ :=
    RouteCycles.run_at off i zeroRoute (d, tr.1) (WireShape.pull i tr.2)
  exact ⟨(UnreservedVerifier.run_eval off zeroRoute i d tr).trans
    (same.trans (UnreservedVerifier.run_eval off (RunSlots.routeAt i tr.1) i d tr).symm), routes⟩

/-- Retain the slot casts, projections and resumed evaluations at each fixed
selection, independently of whether the transcript reaches slots. -/
theorem selection_agreement (xs : Selections i.frame) :
    CrossingWeight.Route (ResumeCycles.plan off i (RunSlots.routeAt i tr.1) xs).source tr.1 ∧
      RouteCycles.Agreement off i zeroRoute (RunSlots.routeAt i tr.1) xs :=
  RouteCycles.at_sheets off i zeroRoute xs tr.1

/-- The output predicate observes the very same returned datum. -/
theorem validAcceptance_iff (P : Set (Unit × OracleBundle.empty.Data)) :
    (Choreo.oracleVerifier (defaultRun off)).validAcceptance (i, d) tr P ↔
      (Choreo.oracleVerifier (UnreservedVerifier.run off (RunSlots.routeAt i tr.1))).validAcceptance
        (i, d) tr P := by
  refine (Choreo.oracleVerifier_validAcceptance_iff (defaultRun off) i d tr P).trans ?_
  refine Iff.trans ?_ (Choreo.oracleVerifier_validAcceptance_iff
    (UnreservedVerifier.run off (RunSlots.routeAt i tr.1)) i d tr P).symm
  exact iff_of_eq (congrArg (fun r : RunSlots.Outcome =>
    (∀ c ∈ r.1, c.holds = true) ∧ r.2 ∈ P) (eval_at off i d tr).1)

/-- On acceptance, keep the actual host return, selected slot result and
unread continuation at the specialized route. The selection in `Continued`
is existential and need not be unique. -/
theorem continued_iff :
    let ρ := RunSlots.routeAt i tr.1
    (Choreo.oracleVerifier (defaultRun off)).validAcceptance (i, d) tr Set.univ ↔
      (OuterBind.frontChecks i).all Choreo.VerifierCheck.holds = true ∧
      (UnreservedVerifier.host i d tr).1.all Choreo.VerifierCheck.holds = true ∧
      UnreservedVerifier.Continued off ρ i (UnreservedVerifier.input i d tr) tr.1
        (UnreservedVerifier.exchange off ρ i d tr) :=
  (validAcceptance_iff off i d tr Set.univ).trans
    (UnreservedVerifier.acceptance_iff off (RunSlots.routeAt i tr.1) i d tr)

/-- One encoding supplies both readers and the cycle at every rank,
including padding. The two readers see the same list of records. -/
theorem committed_routes (committed : Commitment.Committed i (d, tr.1)) :
    ∃ rs : List Rv64i.StraddleRecord,
      Commitment.LiveReads (IndexedOuter.placement i) (reader i).program (d, tr.1) rs ∧
      Commitment.LiveReads (ResumeCycles.placement i) (reader i).program tr.1 rs ∧
      ∀ f g, RunSlots.routeAt i tr.1 f g = (i.frame.honestRow f rs g).cycle :=
  RunSlots.committed_routes i (d, tr.1) committed

section Support

variable (w : s.Sheets)

/-- The honest reduction chooses pointers from its input before the first
send. The public comparison below uses this same interaction throughout.
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::Run::cycles` -/
abbrev honestRun :=
  (Choreo.oracleReduction (UnreservedVerifier.run off (RunSlots.routeAt i w))).runOutcome i d w

/- Apply the first oracle's support guarantee with the singleton input
relation. The claim rule identifies its output sheets with its message. -/
private theorem attachment :
    ∀ mid ∈ support ((Choreo.attachWitness (In := .empty)
      (SheetExtraction.sheetInterface s) i).jointRunAux w d true),
      mid.1.1 = w ∧ mid.2.1.1 = (i, d, w) ∧ mid.2.2 = some mid.2.1.1 := by
  have sends : Choreo.PerfectlyComplete (Choreo.attachWitness (StmtIn := Instance s)
      (In := .empty) (SheetExtraction.sheetInterface s))
      {x | x.2 = w} {y | y.1.2.2 = w} :=
    Choreo.attachWitness_perfectlyComplete
      (rel := fun _ bits => bits = w) (L := {y | y.2.2 = w}) (fun _ _ _ input => input)
  intro mid hm
  obtain ⟨ok, kept⟩ := sends (i, d) w rfl mid hm
  have claim : mid.2.1.1 = (i, d, mid.1.1) :=
    Choreo.jointRunAux_claim_eq_evalClaim
      (Choreo.attachWitness (In := .empty) (SheetExtraction.sheetInterface s) i) w d true mid hm
  have sent : mid.1.1 = w :=
    (congrArg (fun x : Instance s × (Bundle s).Data => x.2.2) claim).symm.trans kept
  exact ⟨sent, claim.trans (congrArg (fun bits => (i, d, bits)) sent), ok⟩

private theorem pull_support {p q : OracleProtocolSpec} (eq : p = q)
    (body : Script (Bundle s) .empty Unit q) (data : (Bundle s).Data) :
    ∀ obs ∈ support ((GroupedSlots.align eq body).jointRunAux () data true),
      ⟨GroupedSlots.pull eq obs.1, obs.2⟩ ∈ support (body.jointRunAux () data true) := by
  cases eq
  exact fun _ h => h

/-- Peel the deterministic sheet send and the public wire cast from a
supported play. The local run retains the whole outcome after the transcript,
including a possible rejection. -/
theorem supported_tail :
    ∀ obs ∈ support (honestRun off i d w),
      obs.1.1 = w ∧
      ⟨WireShape.pull i obs.1.2, obs.2⟩ ∈ support
        ((RunSlots.run off i (RunSlots.routeAt i w)).jointRunAux () (d, w) true) := by
  intro obs h
  rw [honestRun, Choreo.oracleReduction_runOutcome_eq_jointRun] at h
  let ρ := RunSlots.routeAt i w
  obtain ⟨mid, hm, last, hl, eq⟩ :=
    (Choreo.mem_support_jointRunAux_bindPath_iff (p₂ := fun _ => WireShape.spec s)
      (Choreo.attachWitness (In := .empty) (SheetExtraction.sheetInterface s) i)
      (fun _ => UnreservedVerifier.remaining off ρ) w d true obs).mp h
  obtain ⟨sent, claim, ok⟩ := attachment i d w mid hm
  have unit : mid.2.1.2 = () := Subsingleton.elim _ _
  rw [ok, Option.isSome_some, claim, unit] at hl
  rw [eq]
  exact ⟨sent, pull_support (WireShape.spec_eq i) (RunSlots.run off i ρ) (d, w) last hl⟩

/-- On a supported play the route chosen before the send is exactly the
specialization at the received sheets. No comparison of prover strategies
is needed to transfer verification of this transcript. -/
theorem on_play :
    ∀ obs ∈ support (honestRun off i d w),
      obs.1.1 = w ∧
      (defaultRun off i).eval d obs.1 =
        (UnreservedVerifier.run off (RunSlots.routeAt i w) i).eval d obs.1 ∧
      (∀ xs : Selections i.frame,
        CrossingWeight.Route (ResumeCycles.plan off i (RunSlots.routeAt i w) xs).source w ∧
        RouteCycles.Agreement off i zeroRoute (RunSlots.routeAt i w) xs) ∧
      ∀ P : Set (Unit × OracleBundle.empty.Data),
        (Choreo.oracleVerifier (defaultRun off)).validAcceptance (i, d) obs.1 P ↔
          (Choreo.oracleVerifier
            (UnreservedVerifier.run off (RunSlots.routeAt i w))).validAcceptance
            (i, d) obs.1 P := by
  intro obs h
  have sent := (supported_tail off i d w obs h).1
  have same := (eval_at off i d obs.1).1
  rw [sent] at same
  refine ⟨sent, same, fun xs => RouteCycles.at_sheets off i zeroRoute xs w, ?_⟩
  intro P
  have transfer := validAcceptance_iff off i d obs.1 P
  rw [sent] at transfer
  exact transfer

/-- The actual first message carries the commitment of the input witness.
The prover route therefore reads the same record cycles as the original
and extended bundles, including at inactive ranks. -/
theorem committed_play (committed : Commitment.Committed i (d, w)) :
    ∀ obs ∈ support (honestRun off i d w),
      Commitment.Committed i (d, obs.1.1) ∧
      ∃ rs : List Rv64i.StraddleRecord,
        Commitment.LiveReads (IndexedOuter.placement i) (reader i).program (d, obs.1.1) rs ∧
        Commitment.LiveReads (ResumeCycles.placement i) (reader i).program obs.1.1 rs ∧
        ∀ f g, RunSlots.routeAt i w f g = (i.frame.honestRow f rs g).cycle := by
  intro obs h
  rw [(supported_tail off i d w obs h).1]
  exact ⟨committed, RunSlots.committed_routes i (d, w) committed⟩

/- Unpack the strategy interaction only at its terminal judgement. In
particular the failed branch still has a reported output but no verdict. -/
private theorem verdict {A B : OracleBundle} {X W : Type} {p : OracleProtocolSpec}
    (body : Choreo .oracle (.base A) B W Unit X p) (x : W) (data : A.Data)
    (o : Outcome oracleRoles p (fun _ => (X × B.Data) × Unit) (X × B.Data))
    (possible : o ∈ support (body.jointRunAux x data true)) :
    (∀ c ∈ (body.eval data o.1).1, c.holds = true) ↔ o.2.2 = some o.2.1.1 := by
  have reported : o.2.1.1 = (body.eval data o.1).2 :=
    Choreo.jointRunAux_claim_eq_evalClaim body x data true o possible
  rw [← Choreo.run_toProverStrategy_eq_jointRunAux] at possible
  simp only [mem_support_bind_iff, mem_support_pure_iff] at possible
  obtain ⟨⟨t, out, _⟩, _, rfl⟩ := possible
  dsimp only at reported ⊢
  split
  · rename_i passed
    refine iff_of_true (List.all_eq_true.mp (Bool.and_eq_true_iff.mp passed).2) ?_
    rewrite [reported]
    rfl
  · rename_i rejected
    refine iff_of_false ?_ (by intro eq; cases eq)
    exact fun checks => rejected (Bool.and_eq_true_iff.mpr ⟨rfl, List.all_eq_true.mpr checks⟩)

/-- Public acceptance on a supported witness-indexed play is precisely
the actual verifier verdict matching the prover's claim and that claim
satisfying the requested postcondition. The verdict is left open. -/
theorem acceptance_on_play (P : Set (Unit × OracleBundle.empty.Data)) :
    ∀ obs ∈ support (honestRun off i d w),
      (Choreo.oracleVerifier (defaultRun off)).validAcceptance (i, d) obs.1 P ↔
        obs.2.2 = some obs.2.1.1 ∧ obs.2.1.1 ∈ P := by
  intro obs h
  let script := UnreservedVerifier.run off (RunSlots.routeAt i w)
  have possible : obs ∈ support ((script i).jointRunAux w d true) := by
    rw [honestRun, Choreo.oracleReduction_runOutcome_eq_jointRun] at h
    exact h
  have reported : obs.2.1.1 = ((script i).eval d obs.1).2 :=
    Choreo.jointRunAux_claim_eq_evalClaim (script i) w d true obs possible
  refine ((on_play off i d w obs h).2.2.2 P).trans ?_
  refine (Choreo.oracleVerifier_validAcceptance_iff script i d obs.1 P).trans ?_
  exact and_congr (verdict (script i) w d obs possible)
    (iff_of_eq (congrArg (fun y => y ∈ P) reported.symm))

end Support

end BinaryJoltQed.Piop.Composition.Epoch1.PublicTransfer
