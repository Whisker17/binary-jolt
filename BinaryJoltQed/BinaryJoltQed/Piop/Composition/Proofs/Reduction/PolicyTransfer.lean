import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.AlignedSupport
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.CycleReturns
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.HostFinish
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.SlotPrefix
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.VerifierAttachment

/-!
# Perfect completeness of the public script without an M reservation

The placement equality identifies the whole branch, including its prover and
uniform draws. Perfect completeness transfers before any stateful challenge
oracle is supplied. The concrete specialization uses zero crossing ranks only
on the inputs of the chosen capacity policy.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.PublicVerifier

open Interactive Interaction OracleComp PFunctor.FreeM
open Spec.Epoch1 (Shape Instance CapacityPolicy)
open Commitment (Bundle Committed)
open CrossingRegistration
open UnreservedVerifier (Route zeroRoute)
open private Branch Branch.wire Branch.draws Branch.scripts branch_off from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.VerifierAttachment

variable {s : Shape} (off : s.placement.integer = none)

include off in
/-- The first oracle message has the same interface on both sides. -/
theorem spec_off : spec s = UnreservedVerifier.spec s :=
  congrArg (SheetExtraction.withSheetsSpec s) (rest_off off)

universe u

private theorem cast_branch {a b : Branch s} (e : a = b) (F : OracleProtocolSpec → Sort u)
    (value : ∀ x : Branch s, F (SheetExtraction.withSheetsSpec s (Branch.wire x))) :
    cast (congrArg F (congrArg (fun x : Branch s =>
      SheetExtraction.withSheetsSpec s (Branch.wire x)) e)) (value a) = value b := by
  cases e
  rfl

/-- The transport keeps the actual samplers after the attachment. -/
theorem uniform_off :
    cast (congrArg Choreo.HasUniformChallenges (spec_off off))
      (inferInstance : Choreo.HasUniformChallenges (spec s)) =
      (inferInstance : Choreo.HasUniformChallenges (UnreservedVerifier.spec s)) :=
  cast_branch (branch_off off) Choreo.HasUniformChallenges
    (fun b => @SheetExtraction.withSheetsUniform s (Branch.wire b) (Branch.draws b))

/-- Transport the bundled script itself, including the honest strategy.
The M pointer is unused on this branch and the crossing policy stays fixed.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/bitz/front.rs::empty_front` -/
theorem run_off_cast (π : ℕ → ℕ) (ρ : Route) :
    cast (congrArg (fun p => Choreo.OracleScript (Instance s) .empty Unit .empty p s.Sheets Unit)
      (spec_off off)) (run (s := s) π ρ) = UnreservedVerifier.run off ρ :=
  cast_branch (branch_off off)
    (fun p => Choreo.OracleScript (Instance s) .empty Unit .empty p s.Sheets Unit)
    (fun b => SheetExtraction.withSheets (Branch.scripts b π ρ))

/-- Neither the honest input relation nor the judgement on the returned pair
changes when the full script is given its public index. -/
theorem run_off_perfectlyComplete_iff (π : ℕ → ℕ) (ρ : Route)
    (L : Set ((Instance s × OracleBundle.empty.Data) × s.Sheets))
    (R : Set ((Unit × OracleBundle.empty.Data) × Unit)) :
    Choreo.PerfectlyComplete (run (s := s) π ρ) L R ↔
      Choreo.PerfectlyComplete (UnreservedVerifier.run off ρ) L R :=
  iff_of_eq (congrArg (fun b : Branch s =>
    Choreo.PerfectlyComplete (SheetExtraction.withSheets (Branch.scripts b π ρ)) L R)
    (branch_off off))

/-- Zero error for the supplied public oracle, with arbitrary crossing route
and the same input and output relations as the unreserved proof. -/
theorem run_off_complete (π : ℕ → ℕ) (ρ : Route)
    {L : Set ((Instance s × OracleBundle.empty.Data) × s.Sheets)}
    {R : Set ((Unit × OracleBundle.empty.Data) × Unit)}
    (prior : Choreo.PerfectlyComplete (UnreservedVerifier.run off ρ) L R)
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (spec s))) :
    (Choreo.oracleReduction (run (s := s) π ρ)).completeness oracle L R 0 :=
  ((run_off_perfectlyComplete_iff off π ρ L R).mpr prior).completeness oracle

/-- The default verifier uses the same fixed crossing route as the prior script. -/
theorem defaultRun_perfectlyComplete (policy : CapacityPolicy)
    (prior : Choreo.PerfectlyComplete (UnreservedVerifier.defaultRun off)
      {x | Policy.Input policy x.1.1 x.2} Set.univ) :
    Choreo.PerfectlyComplete (defaultRun (s := s))
      {x | Policy.Input policy x.1.1 x.2} Set.univ :=
  (run_off_perfectlyComplete_iff off (fun _ => 0) zeroRoute _ _).mpr prior

theorem defaultRun_complete (policy : CapacityPolicy)
    (prior : Choreo.PerfectlyComplete (UnreservedVerifier.defaultRun off)
      {x | Policy.Input policy x.1.1 x.2} Set.univ)
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (spec s))) :
    (Choreo.oracleReduction (defaultRun (s := s))).completeness oracle
      {x | Policy.Input policy x.1.1 x.2} Set.univ 0 :=
  (defaultRun_perfectlyComplete off policy prior).completeness oracle

/-- At the ladder policy the input still includes its original trace exponent check. -/
theorem defaultRun_complete_ladder
    (prior : Choreo.PerfectlyComplete (UnreservedVerifier.defaultRun off)
      {x | Nonempty (HonestProverInput x.1.1 x.2)} Set.univ)
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (spec s))) :
    (Choreo.oracleReduction (defaultRun (s := s))).completeness oracle
      {x | Nonempty (HonestProverInput x.1.1 x.2)} Set.univ 0 :=
  run_off_complete off (fun _ => 0) zeroRoute prior oracle

section NoRanks

set_option maxHeartbeats 800000 in
/-- Follow the supported slot return to its own cycle opening and memory reports.
Zero physical ranks remove the crossing members but retain the native finish.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
private theorem noRanks_verdict (i : Instance s) (ρ : Route) (d : (Bundle s).Data)
    (committed : Committed i d) (absent : ∀ f, i.frame.ranks f = 0) :
    ∀ obs ∈ support ((RunSlots.run off i ρ).jointRunAux () d true),
      obs.2.2 = some obs.2.1.1 := by
  intro obs supported
  obtain ⟨xs, out, ready, tail, ht, _, _, same⟩ :=
    SlotPrefix.noRanks off i ρ d (absent .load) (absent .store) committed obs supported
  have complete : (ResumeCycles.batches off i ρ xs out).CompleteAt d.2 := by
    refine CycleReturns.complete_of_committed off i ρ xs out d absent committed
      ⟨ready.counted, ready.cycle⟩ ?_
    intro plan stmt seen _ y returned _ _
    have actual := CycleReturns.openings plan stmt d.2 seen.1 y returned
    exact HostFinish.complete_empty off i ρ xs y d committed absent actual.2.2.2.1
  rw [same]
  exact complete (ResumeCycles.localTail i).spec (ResumeCycles.follows off i ρ xs out) tail ht

include off

/-- It suffices to have zero physical crossing ranks on the policy's honest inputs.
There is no local success hypothesis, and the crossing route is arbitrary. -/
theorem run_perfectlyComplete_of_no_ranks (π : ℕ → ℕ) (ρ : Route) (policy : CapacityPolicy)
    (empty : ∀ (i : Instance s) (w : s.Sheets), Policy.Input policy i w →
      ∀ f, i.frame.ranks f = 0) :
    Choreo.PerfectlyComplete (run (s := s) π ρ)
      {x | Policy.Input policy x.1.1 x.2} Set.univ := by
  apply (run_off_perfectlyComplete_iff off π ρ _ _).mpr
  refine Choreo.PerfectlyComplete.bind
    (s₁ := Choreo.attachWitness (StmtIn := Instance s) (In := .empty)
      (SheetExtraction.sheetInterface s)) (s₂ := UnreservedVerifier.remaining off ρ)
    (relMid := {x | Policy.Input policy x.1.1 x.1.2.2 ∧ Committed x.1.1 x.1.2})
    (Policy.commitment_complete policy s) ?_
  rintro ⟨i, d⟩ ⟨⟩ valid obs supported
  have mid : Policy.Input policy i d.2 ∧ Committed i d := valid
  have localPlay := (UnreservedVerifier.remaining_support off ρ i d true obs).mp supported
  exact ⟨noRanks_verdict off i ρ d mid.2 (empty i d.2 mid.1) _ localPlay, Set.mem_univ _⟩

/-- The default policies give zero error on shapes with both crossing capacities
zero. Positive capacity with zero live count does not meet this condition. -/
theorem defaultRun_complete_of_no_ranks (policy : CapacityPolicy)
    (empty : ∀ i : Instance s, i.frame.ranks .load = 0 ∧ i.frame.ranks .store = 0)
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (spec s))) :
    (Choreo.oracleReduction (defaultRun (s := s))).completeness oracle
      {x | Policy.Input policy x.1.1 x.2} Set.univ 0 := by
  refine (run_perfectlyComplete_of_no_ranks off (fun _ => 0) zeroRoute policy ?_).completeness oracle
  intro i _ _ f
  cases f with
  | load => exact (empty i).1
  | store => exact (empty i).2

theorem defaultRun_complete_ladder_of_no_ranks
    (empty : ∀ i : Instance s, i.frame.ranks .load = 0 ∧ i.frame.ranks .store = 0)
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (spec s))) :
    (Choreo.oracleReduction (defaultRun (s := s))).completeness oracle
      {x | Nonempty (HonestProverInput x.1.1 x.2)} Set.univ 0 := by
  simpa only [Policy.input_ladder] using defaultRun_complete_of_no_ranks off .ladder empty oracle

end NoRanks

end BinaryJoltQed.Piop.Composition.Epoch1.PublicVerifier
