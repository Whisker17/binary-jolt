import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.IdleMembers
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.IdlePrefix
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.VacantReadInput
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PolicyTransfer

/-!
# Perfect completeness with no live crossings and no integer reservation

The fixed crossing route agrees on both empty live ranges. Capacity still
selects the registrations, member tables and late draws. The supported slot
return supplies the replies and the linked cycle input on the original sheets.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.VacantComplete

open Interactive Interaction OracleComp PFunctor.FreeM
open Spec.Epoch1 (Shape Instance CapacityPolicy)
open Commitment (Bundle Committed)
open CrossingRegistration
open UnreservedVerifier (Route zeroRoute)

variable {s : Shape} (off : s.placement.integer = none)

set_option maxHeartbeats 800000 in
/-- The selected store reply and the configured read come from this play.
The batch proof runs at the schedule of the supported continuation.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports_stream` -/
theorem resumeSuccess (i : Instance s) (route : Route) (d : (Bundle s).Data)
    (idle : ∀ f, (i.frame.census f).live = 0) (committed : Committed i d) :
    SlotPrefix.ResumeSuccess off i route d := by
  intro _ xs out ready tail ht reached
  obtain ⟨_, _, _, _, _, exchange⟩ := reached
  obtain ⟨_, _, _, _, replies, _⟩ := exchange
  have complete : (ResumeCycles.batches off i route xs out).CompleteAt d.2 := by
    refine IdleMembers.batches off i route xs d out committed idle replies
      ⟨ready.counted, ready.cycle⟩ ?_
    intro plan stmt obs _ cycle returned _
    exact (IdleReadInput.of_returned off i route xs out d idle committed
      ready.handoff.returned obs.1 cycle returned).2.2.2
  exact complete (ResumeCycles.localTail i).spec (ResumeCycles.follows off i route xs out) tail ht

/-- The first message and the final verdict belong to the same supported run.
An idle reservation retains its trace and RAM registrations.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
theorem supported (i : Instance s) (route : Route) (d : (Bundle s).Data)
    (idle : ∀ f, (i.frame.census f).live = 0) (committed : Committed i d) :
    ∀ obs ∈ support ((UnreservedVerifier.run off route i).jointRunAux d.2 d.1 true),
      obs.1.1 = d.2 ∧ obs.2.2 = some obs.2.1.1 := by
  intro obs play
  obtain ⟨sent, path⟩ := IdlePrefix.run_prefix off i route d idle committed obs play
  exact ⟨sent, SlotPrefix.finish off i route d (resumeSuccess off i route d idle committed) path⟩

include off

/-- Only policy-valid inputs need empty live ranges. The public script keeps
the same fixed route and the entire honest strategy under transport. -/
theorem run_perfectlyComplete (π : ℕ → ℕ) (route : Route) (policy : CapacityPolicy)
    (idle : ∀ (i : Instance s) (w : s.Sheets), Policy.Input policy i w →
      ∀ f, (i.frame.census f).live = 0) :
    Choreo.PerfectlyComplete (PublicVerifier.run (s := s) π route)
      {x | Policy.Input policy x.1.1 x.2} Set.univ := by
  apply (PublicVerifier.run_off_perfectlyComplete_iff off π route _ _).mpr
  rintro ⟨i, d⟩ w valid obs play
  have input : Policy.Input policy i w := valid
  have committed : Committed i (d, w) := Policy.Input.commitment input d
  exact ⟨(supported off i route (d, w) (idle i w input) committed obs play).2, Set.mem_univ _⟩

variable (idle : ∀ i : Instance s,
    (i.frame.census .load).live = 0 ∧ (i.frame.census .store).live = 0)

include idle

/-- Zero error for any fixed pointers, capacity policy and stateful public
challenge oracle, including shapes that reserve one or both idle tables. -/
theorem run_complete (π : ℕ → ℕ) (route : Route) (policy : CapacityPolicy)
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (PublicVerifier.spec s))) :
    (Choreo.oracleReduction (PublicVerifier.run (s := s) π route)).completeness oracle
      {x | Policy.Input policy x.1.1 x.2} Set.univ 0 := by
  refine (run_perfectlyComplete off π route policy ?_).completeness oracle
  intro i _ _ f
  cases f with
  | load => exact (idle i).1
  | store => exact (idle i).2

/-- The default public script uses its original constant routes. -/
theorem defaultRun_complete (policy : CapacityPolicy)
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (PublicVerifier.spec s))) :
    (Choreo.oracleReduction (PublicVerifier.defaultRun (s := s))).completeness oracle
      {x | Policy.Input policy x.1.1 x.2} Set.univ 0 :=
  run_complete off idle (fun _ => 0) zeroRoute policy oracle

/-- The ladder specialization retains the honest trace exponent check. -/
theorem defaultRun_complete_ladder
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (PublicVerifier.spec s))) :
    (Choreo.oracleReduction (PublicVerifier.defaultRun (s := s))).completeness oracle
      {x | Nonempty (HonestProverInput x.1.1 x.2)} Set.univ 0 := by
  simpa only [Policy.input_ladder] using defaultRun_complete off idle .ladder oracle

end BinaryJoltQed.Piop.Composition.Epoch1.VacantComplete
