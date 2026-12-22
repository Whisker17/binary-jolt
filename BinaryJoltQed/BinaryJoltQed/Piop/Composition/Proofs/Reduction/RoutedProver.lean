import BinaryJoltQed.Piop.Composition.Proofs.Reduction.DecisionTransfer

/-!
# Witness-routed prover for the fixed public verifier

The prover reads the crossing cycles from the sheets it will send. The verifier
is the public projection of the fixed script. Only the prover is specialized,
so completeness here concerns a different pair from the bundled default run.

The comparison takes place before interpreting any query. The outstanding
local obligation concerns supported outcomes after the sheet message.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.RoutedProver

open Interactive Interaction OracleComp PFunctor Verifier.Transcript
open scoped ENNReal
open Spec.Epoch1 (Shape Instance CapacityPolicy)
open CrossingRegistration
open UnreservedVerifier (spec defaultRun zeroRoute)
open PublicTransfer (honestRun)

variable {s : Shape} (off : s.placement.integer = none)

/-- Choose the route once, before the first send, from the supplied witness.
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::Run::cycles` -/
def prover : OracleProver (spec s) (Instance s) .empty s.Sheets Unit .empty Unit :=
  fun i d w => Choreo.oracleProver (UnreservedVerifier.run off (RunSlots.routeAt i w)) i d w

/-- The verifier has no access to the prover's choice of pointers.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def reduction : OracleReduction (spec s) (Instance s) .empty s.Sheets Unit .empty Unit where
  prover := prover off
  verifier := Choreo.oracleVerifier (defaultRun off)

theorem verifier_eq :
    (reduction off).verifier = Choreo.oracleVerifier (defaultRun off) := rfl

/- Both runs bind the same prover interaction. Only the terminal decision
depends on the verifier, including its output oracle data on success. -/
private theorem run_congr {p : OracleProtocolSpec} {A B : OracleBundle} {X W Y Z : Type}
    (r t : OracleReduction p X A W Y B Z) (x : X) (data : A.Data) (wit : W)
    (strategy : r.prover x data wit = t.prover x data wit)
    (decision : ∀ tr, r.verifier.decisionOn (x, data) tr = t.verifier.decisionOn (x, data) tr) :
    r.runOutcome x data wit = t.runOutcome x data wit := by
  unfold OracleReduction.runOutcome
  rw [strategy, OracleVerifier.run_eq, OracleVerifier.run_eq]
  refine bind_congr fun ⟨tr, out, _⟩ => ?_
  dsimp only
  have same := decision tr
  simp only [OracleVerifier.decisionOn] at same
  rw [same]

variable (i : Instance s) (d : OracleBundle.empty.Data) (w : s.Sheets)

/-- The prover route stays fixed even on transcripts whose first message
differs from the input. Both readers evaluate the sheets in the transcript. -/
theorem decision_eq (tr : OracleTranscript (spec s)) :
    (Choreo.oracleVerifier (defaultRun off)).decisionOn (i, d) tr =
      (Choreo.oracleVerifier (UnreservedVerifier.run off (RunSlots.routeAt i w))).decisionOn
        (i, d) tr := by
  let ρ := RunSlots.routeAt i w
  have same : (defaultRun off i).eval d tr = (UnreservedVerifier.run off ρ i).eval d tr :=
    (UnreservedVerifier.run_eval off zeroRoute i d tr).trans
      ((RouteCycles.run_eq off i zeroRoute ρ (d, tr.1) (WireShape.pull i tr.2)).trans
        (UnreservedVerifier.run_eval off ρ i d tr).symm)
  refine (Choreo.oracleVerifier_decisionOn_eq (defaultRun off) i d tr).trans ?_
  refine Eq.trans ?_ (Choreo.oracleVerifier_decisionOn_eq
    (UnreservedVerifier.run off ρ) i d tr).symm
  exact congrArg (fun r : RunSlots.Outcome =>
    if r.1.all Choreo.VerifierCheck.holds then some (r.2.1, r.2.2) else none) same

/-- Equality of the query programs, retaining the transcript, reported claim,
output witness and optional verdict. No support or success premise is needed. -/
theorem runOutcome_eq :
    (reduction off).runOutcome i d w = honestRun off i d w :=
  run_congr (reduction off)
    (Choreo.oracleReduction (UnreservedVerifier.run off (RunSlots.routeAt i w)))
    i d w rfl (decision_eq off i d w)

variable (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (spec s)))

/-- Interpret the common interaction once with any stateful challenge oracle. -/
theorem experiment_eq :
    oracle.experiment ((reduction off).runOutcome i d w) =
      oracle.experiment (honestRun off i d w) := by
  rw [runOutcome_eq off i d w]

/-- The actual experiment sends the supplied sheets and retains the local
outcome through the wire cast. Public acceptance tests this same claim. -/
theorem supported_play :
    ∀ obs ∈ support (oracle.experiment ((reduction off).runOutcome i d w)),
      obs.1.1 = w ∧
      ⟨WireShape.pull i obs.1.2, obs.2⟩ ∈ support
        ((RunSlots.run off i (RunSlots.routeAt i w)).jointRunAux () (d, w) true) ∧
      ∀ P : Set (Unit × OracleBundle.empty.Data),
        (reduction off).verifier.validAcceptance (i, d) obs.1 P ↔
          obs.2.2 = some obs.2.1.1 ∧ obs.2.1.1 ∈ P := by
  intro obs h
  rw [experiment_eq off i d w oracle] at h
  have possible := StatefulOracle.support_experiment_subset _ _ h
  obtain ⟨sent, tail⟩ := PublicTransfer.supported_tail off i d w obs possible
  exact ⟨sent, tail, fun P => PublicTransfer.acceptance_on_play off i d w P obs possible⟩

/-- The remaining local theorem at the original sheets and their decoded cycles. -/
def LocalSuccess : Prop :=
  ∀ o ∈ support ((RunSlots.run off i (RunSlots.routeAt i w)).jointRunAux () (d, w) true),
    o.2.2 = some o.2.1.1

/-- Local success supplies the public verdict and characterizes acceptance
for every output predicate, without imposing any condition on the draws. -/
theorem accepted_play (success : LocalSuccess off i d w) :
    ∀ obs ∈ support (oracle.experiment ((reduction off).runOutcome i d w)),
      obs.2.2 = some obs.2.1.1 ∧
      ∀ P : Set (Unit × OracleBundle.empty.Data),
        (reduction off).verifier.validAcceptance (i, d) obs.1 P ↔ obs.2.1.1 ∈ P := by
  intro obs h
  obtain ⟨_, tail, accepts⟩ := supported_play off i d w oracle obs h
  have verdict : obs.2.2 = some obs.2.1.1 := success _ tail
  exact ⟨verdict, fun P => (accepts P).trans (and_iff_right verdict)⟩

/-- It suffices to prove the local obligation on the inputs of interest.
The honest output judgement includes equality with the reported claim. -/
theorem complete_of_local (L : Set ((Instance s × OracleBundle.empty.Data) × s.Sheets))
    (success : ∀ x e bits, ((x, e), bits) ∈ L → LocalSuccess off x e bits) :
    (reduction off).completeness oracle L Set.univ 0 := by
  let : MeasurableSpace (Outcome oracleRoles (spec s)
    (fun _ => OracleVerifier.Output Unit .empty × Unit) (OracleVerifier.Output Unit .empty)) := ⊤
  rintro ⟨x, e⟩ bits input
  change 1 - 0 ≤ 𝒟[oracle.experiment ((reduction off).runOutcome x e bits)] _
  rw [← prEvent_eq_evalDist_of_discrete, prEvent_eq_one_of_forall_mem_support]
  · simp
  · intro obs h
    have verdict := (accepted_play off x e bits oracle (success x e bits input) obs h).1
    exact OutputJudgement.ofPair_honest_iff.mpr ⟨_, verdict, rfl, Set.mem_univ _⟩

variable (success : ∀ (x : Instance s) (e : OracleBundle.empty.Data) (bits : s.Sheets),
  Commitment.Committed x (e, bits) → LocalSuccess off x e bits)

include success in
/-- Zero error on all committed inputs, including occupied crossing families. -/
theorem committed_complete :
    (reduction off).completeness oracle
      {x | Commitment.Committed x.1.1 (x.1.2, x.2)} Set.univ 0 :=
  complete_of_local off oracle _ success

include success in
/-- Use the supplied policy witness, including its matching declaration. -/
theorem policy_complete (policy : CapacityPolicy) :
    (reduction off).completeness oracle {x | Policy.Input policy x.1.1 x.2} Set.univ 0 := by
  refine complete_of_local off oracle _ ?_
  intro x e bits input
  exact success x e bits (Policy.Input.commitment input e)

include success in
/-- The ladder language uses the same prover and original sheets. -/
theorem ladder_complete :
    (reduction off).completeness oracle
      {x | Nonempty (HonestProverInput x.1.1 x.2)} Set.univ 0 := by
  simpa only [Policy.input_ladder] using policy_complete off oracle success .ladder

end BinaryJoltQed.Piop.Composition.Epoch1.RoutedProver
