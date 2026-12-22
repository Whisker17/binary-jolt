import BinaryJoltQed.Piop.Composition.Proofs.Reduction.UnreservedVerifier

/-!
# Honest support on the public epoch-1 wire

Alignment transports the transcript of a joint run and keeps its entire result.
After the sheet commitment, the local obligation concerns the actual instance
and the same fixed route. With neither family reserved, the census bounds
discharge live agreement for every such route.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction OracleComp PFunctor.FreeM
open Spec.Epoch1 (Shape Instance CapacityPolicy)
open Commitment (Bundle Committed)
open CrossingRegistration

variable {s : Shape}

namespace WireShape

variable {B D : OracleBundle} {Y : Type}

private theorem cast_support {r t : OracleProtocolSpec} (eq : r = t)
    (script : Script B D Y t) (d : B.Data) (ok : Bool) :
    ∀ obs, obs ∈ support ((GroupedSlots.align eq script).jointRunAux () d ok) ↔
      ⟨GroupedSlots.pull eq obs.1, obs.2⟩ ∈ support (script.jointRunAux () d ok) := by
  cases eq
  rintro ⟨tr, result⟩
  exact Iff.rfl

/-- Both directions use the same oracle data and incoming flag, even on a stopped play. -/
theorem align_support (i : Instance s) (script : Script B D Y (localWire i))
    (d : B.Data) (ok : Bool) :
    ∀ obs, obs ∈ support ((align i script).jointRunAux () d ok) ↔
      ⟨pull i obs.1, obs.2⟩ ∈ support (script.jointRunAux () d ok) :=
  cast_support (spec_eq i) script d ok

end WireShape

namespace UnreservedVerifier

/-- The instance determines the local script. Only its transcript changes index. -/
theorem remaining_support (off : s.placement.integer = none) (route : Route)
    (i : Instance s) (d : (Bundle s).Data) (ok : Bool) :
    ∀ obs, obs ∈ support ((remaining off route i).jointRunAux () d ok) ↔
      ⟨WireShape.pull i obs.1, obs.2⟩ ∈ support ((RunSlots.run off i route).jointRunAux () d ok) :=
  WireShape.align_support i (RunSlots.run off i route) d ok

/-- The fixed route need only agree with the cycles of the live rows. -/
def Live (i : Instance s) (w : s.Sheets) (route : Route) : Prop :=
  ∀ f, ∀ g < (i.frame.census f).live, route f g = RunSlots.routeAt i w f g

theorem live_of_no_ranks (i : Instance s) (w : s.Sheets) (route : Route)
    (load : i.frame.ranks .load = 0) (store : i.frame.ranks .store = 0) :
    Live i w route := by
  intro f g hg
  have bound := lt_of_lt_of_le hg (i.frame.census_live_le_ranks f)
  have zero : i.frame.ranks f = 0 := by
    cases f
    · exact load
    · exact store
  rw [zero] at bound
  exact (Nat.not_lt_zero g bound).elim

/-- The independent local obligation ranges over all supported outcomes of the
original outer, slot and continuation script on the committed datum. -/
def LocalComplete (off : s.placement.integer = none) (route : Route) : Prop :=
  ∀ (i : Instance s) (d : (Bundle s).Data), Committed i d → Live i d.2 route →
    ∀ obs ∈ support ((RunSlots.run off i route).jointRunAux () d true),
      obs.2.2 = some obs.2.1.1

variable (off : s.placement.integer = none)
    (empty : ∀ i : Instance s, i.frame.ranks .load = 0 ∧ i.frame.ranks .store = 0)

include empty

/-- Commit the supplied sheets before invoking the local support proof. The
route is fixed before the instance, witness and challenges are supplied. -/
theorem run_perfectlyComplete (route : Route) (policy : CapacityPolicy)
    (local_complete : LocalComplete off route) :
    Choreo.PerfectlyComplete (run off route)
      {x | Policy.Input policy x.1.1 x.2} Set.univ := by
  refine Choreo.PerfectlyComplete.bind
    (s₁ := Choreo.attachWitness (StmtIn := Instance s) (In := .empty)
      (SheetExtraction.sheetInterface s)) (s₂ := remaining off route)
    (relMid := {x | Policy.Input policy x.1.1 x.1.2.2 ∧ Committed x.1.1 x.1.2})
    (Policy.commitment_complete policy s) ?_
  rintro ⟨i, d⟩ ⟨⟩ input obs supported
  have mid : Policy.Input policy i d.2 ∧ Committed i d := input
  have live := live_of_no_ranks i d.2 route (empty i).1 (empty i).2
  have child := (remaining_support off route i d true obs).mp supported
  exact ⟨local_complete i d mid.2 live _ child, Set.mem_univ _⟩

/-- Specialization to the bundled prover with its original constant route. -/
theorem defaultRun_perfectlyComplete (policy : CapacityPolicy)
    (local_complete : LocalComplete off zeroRoute) :
    Choreo.PerfectlyComplete (defaultRun off)
      {x | Policy.Input policy x.1.1 x.2} Set.univ :=
  run_perfectlyComplete off empty zeroRoute policy local_complete

/-- The challenge oracle is arbitrary and the sheet message is unchanged. -/
theorem defaultRun_complete (policy : CapacityPolicy)
    (local_complete : LocalComplete off zeroRoute)
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (spec s))) :
    (Choreo.oracleReduction (defaultRun off)).completeness oracle
      {x | Policy.Input policy x.1.1 x.2} Set.univ 0 :=
  (defaultRun_perfectlyComplete off empty policy local_complete).completeness oracle

theorem defaultRun_complete_ladder (local_complete : LocalComplete off zeroRoute)
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (spec s))) :
    (Choreo.oracleReduction (defaultRun off)).completeness oracle
      {x | Nonempty (HonestProverInput x.1.1 x.2)} Set.univ 0 := by
  simpa only [Policy.input_ladder] using defaultRun_complete off empty .ladder local_complete oracle

end UnreservedVerifier

end BinaryJoltQed.Piop.Composition.Epoch1
