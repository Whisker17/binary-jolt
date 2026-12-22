import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.CycleReturns
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.HostFinish
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.SlotPrefix

/-!
# Public completeness without integer or crossing reservations

The physical load and store capacities vanish for every instance of the shape.
The native slots, cycles, memory, joint bytecode host and original opening
still run. An enabled M extension with no reservation retains its front check.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.EmptyComplete

open Interactive Interaction OracleComp PFunctor.FreeM
open Spec.Epoch1 (Shape Instance CapacityPolicy)
open Commitment (Bundle Committed)
open UnreservedVerifier (Route zeroRoute defaultRun spec)

variable {s : Shape} (off : s.placement.integer = none)

set_option maxHeartbeats 800000 in
/-- The checked opening on this cycle return supplies the native cells for
every memory report on the same sheets and at the same point.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
theorem resumeSuccess (i : Instance s) (route : Route) (d : (Bundle s).Data)
    (absent : ∀ f, i.frame.ranks f = 0) (committed : Committed i d) :
    SlotPrefix.ResumeSuccess off i route d := by
  refine SlotPrefix.resume_of_batches off i route d ?_
  intro xs out ready
  refine CycleReturns.complete_of_committed off i route xs out d absent committed
    ⟨ready.counted, ready.cycle⟩ ?_
  intro plan stmt obs _ y returned _ _
  obtain ⟨_, _, _, native, _⟩ := CycleReturns.openings plan stmt d.2 obs.1 y returned
  exact HostFinish.complete_empty off i route xs y d committed absent native

variable (empty : ∀ i : Instance s, i.frame.ranks .load = 0 ∧ i.frame.ranks .store = 0)

include empty

/-- With no live indices, any fixed route works on the original local script. -/
theorem localComplete (route : Route) : UnreservedVerifier.LocalComplete off route := by
  refine SlotPrefix.localComplete off route empty ?_
  intro i d committed
  refine resumeSuccess off i route d ?_ committed
  intro f
  cases f
  · exact (empty i).1
  · exact (empty i).2

/-- The public sheet message and the aligned verifier use the supplied policy. -/
theorem defaultRun_perfectlyComplete (policy : CapacityPolicy) :
    Choreo.PerfectlyComplete (defaultRun off)
      {x | Policy.Input policy x.1.1 x.2} Set.univ :=
  UnreservedVerifier.defaultRun_perfectlyComplete off empty policy
    (localComplete off empty zeroRoute)

/-- Zero completeness error for every stateful challenge oracle on this wire. -/
theorem defaultRun_complete (policy : CapacityPolicy)
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (spec s))) :
    (Choreo.oracleReduction (defaultRun off)).completeness oracle
      {x | Policy.Input policy x.1.1 x.2} Set.univ 0 :=
  (defaultRun_perfectlyComplete off empty policy).completeness oracle

/-- The ladder specialization keeps the original honest prover input. -/
theorem defaultRun_perfectlyComplete_ladder :
    Choreo.PerfectlyComplete (defaultRun off)
      {x | Nonempty (HonestProverInput x.1.1 x.2)} Set.univ := by
  simpa only [Policy.input_ladder] using defaultRun_perfectlyComplete off empty .ladder

theorem defaultRun_complete_ladder
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (spec s))) :
    (Choreo.oracleReduction (defaultRun off)).completeness oracle
      {x | Nonempty (HonestProverInput x.1.1 x.2)} Set.univ 0 :=
  (defaultRun_perfectlyComplete_ladder off empty).completeness oracle

end BinaryJoltQed.Piop.Composition.Epoch1.EmptyComplete
